# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Bind the fixed YOLOE NV12 inputs and ten native segmentation heads."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from utils.py_utils.platforms import resolve_target
from utils.py_utils.quantization import dequantize_tensor, validate_scale_quantization
from utils.py_utils.runtime_meta import canonicalise_dtype


class BindingError(ValueError):
    """An SDK descriptor or tensor does not match the PF model."""


@dataclass(frozen=True)
class SegmentationContract:
    """Define the head layout and selection rule for one PF family.

    Attributes:
        box_channels: 64 DFL logits or four direct LTRB distances.
        nms: Classwise suppression for DFL or none for PF26.
        allow_packed_nhwc: Whether X5 may describe the canvas in NHWC order.
    """

    box_channels: int
    nms: str
    allow_packed_nhwc: bool
    classes = 4585
    strides = (8, 16, 32)

    @property
    def reg_bins(self):
        """Number of values per side, with direct LTRB using one distance."""
        return self.box_channels // 4

    @property
    def required_roles(self):
        """List the decoder's logical order independently of SDK enumeration."""
        return tuple(f"{kind}_{stride}" for stride in self.strides
                     for kind in ("cls", "box", "mces")) + ("protos",)


@dataclass(frozen=True)
class RuntimeSelection:
    """Identify the model and tensor contract accepted by an injected runner."""

    model_path: str
    target: str
    variant: str
    contract: SegmentationContract
    artifact_id: str | None
    local_float_sha256: str | None
    input_shape: tuple[int, int] = (640, 640)


def _dtype(value):
    # NV12 is a transport tag in X5 SDK metadata. Python sends uint8 bytes.
    name = canonicalise_dtype(value)
    if name == "nv12":
        return np.dtype("uint8")
    if name in ("uint8", "float32", "int8", "int16", "int32"):
        return np.dtype(name)
    if value is None:
        raise BindingError("Missing tensor dtype.")
    try:
        return np.dtype(value)
    except TypeError as error:
        raise BindingError(f"Unsupported tensor dtype {value!r}.") from error


@dataclass(frozen=True)
class RuntimeMetadata:
    """Normalize one SDK model's names, shapes, dtypes and SCALE descriptors."""

    model_name: str
    input_names: tuple[str, ...]
    input_shapes: Mapping
    output_names: tuple[str, ...]
    output_shapes: Mapping
    input_dtypes: Mapping
    output_dtypes: Mapping
    output_quantization: Mapping = field(default_factory=dict)

    def __post_init__(self):
        for prefix in ("input", "output"):
            names = tuple(getattr(self, prefix + "_names"))
            shapes = getattr(self, prefix + "_shapes")
            dtypes = getattr(self, prefix + "_dtypes")
            if (not names or not all(names) or len(names) != len(set(names))
                    or set(names) != set(shapes) or set(names) != set(dtypes)):
                raise BindingError(f"Incomplete {prefix} shape or dtype metadata.")
            object.__setattr__(self, prefix + "_names", names)
            object.__setattr__(self, prefix + "_shapes", {n: tuple(shapes[n]) for n in names})
            object.__setattr__(self, prefix + "_dtypes", {n: _dtype(dtypes[n]) for n in names})

    @classmethod
    def from_runtime(cls, runtime):
        """Read flat or model-keyed metadata without copying native SCALE objects."""
        names = getattr(runtime, "model_names", ())
        if len(names) != 1 or not names[0]:
            raise BindingError("YOLOE requires exactly one model.")
        model = names[0]

        def read(key):
            data = getattr(runtime, key, {})
            return data.get(model, data) if isinstance(data, Mapping) else data

        # SDK releases differ in their spelling of dtype and quantization fields.
        return cls(
            model, read("input_names"), read("input_shapes"),
            read("output_names"), read("output_shapes"),
            read("input_dtypes") or read("input_dtype"),
            read("output_dtypes") or read("output_dtype"),
            read("output_quants") or read("output_quantization")
            or read("output_quant_infos") or read("quant_infos"),
        )


@dataclass(frozen=True)
class InputBinding:
    """Describe the physical input names in Y, UV order or one packed X5 name."""

    model_name: str
    input_names: tuple[str, ...]
    packed: bool

    def build(self, y, uv):
        """Bind contiguous Y and interleaved UV bytes to their SDK input names."""
        if self.packed:
            planes = (np.concatenate((y.ravel(), uv.ravel())),)
        else:
            planes = (y, uv)
        return {self.model_name: dict(zip(self.input_names, planes, strict=True))}


def bind_nv12_inputs(selection, metadata):
    """Validate batch-one 640x640 packed X5 or split S-series NV12 storage."""
    names = metadata.input_names
    shapes = metadata.input_shapes
    if any(dtype != np.uint8 for dtype in metadata.input_dtypes.values()):
        raise BindingError("NV12 inputs must have uint8 dtype.")
    if resolve_target(selection.target) == "x5":
        # The RGB-shaped descriptor represents 614400 bytes of packed NV12.
        allowed = [(1, 3, 640, 640)]
        if selection.contract.allow_packed_nhwc:
            allowed.append((1, 640, 640, 3))
        if len(names) != 1 or shapes[names[0]] not in allowed:
            raise BindingError("Invalid packed X5 NV12 descriptor.")
        return InputBinding(metadata.model_name, names, True)
    for y, uv in (("images_y", "images_uv"), ("y", "uv")):
        if len(names) == 2 and set(names) == {y, uv}:
            if shapes[y] == (1, 640, 640, 1) and shapes[uv] == (1, 320, 320, 2):
                return InputBinding(metadata.model_name, (y, uv), False)
    raise BindingError("Invalid split NV12 Y/UV names or NHWC shapes.")


@dataclass(frozen=True)
class RawOutputs(Mapping):
    """Borrow native arrays until the next call and retain their binding identity."""

    arrays: Mapping
    binding: Any

    def __getitem__(self, role):
        return self.arrays[role]

    def __iter__(self):
        return iter(self.arrays)

    def __len__(self):
        return len(self.arrays)


@dataclass(frozen=True)
class YOLOEOutputBinding:
    """Map ten physical NHWC tensors to decoder roles and their SCALE descriptors."""

    model_name: str
    role_to_name: Mapping
    dtypes: Mapping
    expected_shapes: Mapping
    quants: Mapping

    def read_raw(self, outputs):
        """Return borrowed role-keyed native arrays without transforming values.

        Args:
            outputs: SDK model/output mapping or this binding's RawOutputs.

        Returns:
            RawOutputs: Arrays retaining their physical NHWC shape and dtype.

        Raises:
            BindingError: On foreign bindings, names, shape/dtype or
                nonfinite values.
        """
        if isinstance(outputs, RawOutputs):
            if outputs.binding is not self:
                raise BindingError("Raw outputs belong to a different model binding.")
            values = {self.role_to_name[r]: v for r, v in outputs.items()}
        else:
            values = outputs.get(self.model_name, outputs) if isinstance(outputs, Mapping) else outputs
        if not isinstance(values, Mapping) or set(values) != set(self.role_to_name.values()):
            raise BindingError("YOLOE runtime output names differ from its binding.")
        result = {}
        for role, name in self.role_to_name.items():
            value = np.asarray(values[name])
            if (
                value.shape != self.expected_shapes[role]
                or value.dtype != self.dtypes[name]
                or not np.isfinite(value).all()
            ):
                raise BindingError(f"YOLOE output {name} differs from bound shape/dtype or is nonfinite.")
            result[role] = value
        return RawOutputs(MappingProxyType(result), self)

    def read(self, outputs):
        """Convert integer heads using validated SCALE descriptors.

        Args:
            outputs: SDK outputs or native arrays from this binding's runner.

        Returns:
            dict: Ten semantic NHWC float32 tensors, with logits unchanged in
                meaning and integer heads dequantized by scale/zero-point.

        Raises:
            ValueError: On an invalid native tensor or quantization descriptor.
        """
        # Preserve native logits until the decoder explicitly requests float32.
        raw = self.read_raw(outputs)
        result = {}
        for role, value in raw.items():
            if value.dtype == np.float32:
                result[role] = value
            else:
                info = self.quants[self.role_to_name[role]]
                validate_scale_quantization(info, value.shape)
                result[role] = np.asarray(dequantize_tensor(value, info), dtype=np.float32)
        return result


@dataclass(frozen=True)
class ModelBinding:
    """Associate each physical tensor with its validated model and decoder."""

    selection: RuntimeSelection
    metadata: RuntimeMetadata
    input_adapter: InputBinding
    output_adapter: YOLOEOutputBinding

    @property
    def contract(self):
        return self.selection.contract

    @property
    def output_roles(self):
        return self.output_adapter.role_to_name

    def read_raw_outputs(self, outputs):
        return self.output_adapter.read_raw(outputs)

    def read_outputs(self, outputs):
        return self.output_adapter.read(outputs)


def close_runtime(model, session=None):
    """Release the owner once, falling back to SDK reference lifetime when needed."""
    # RuntimeSession versions without close() delegate lifetime to their SDK model.
    close = getattr(session, "close", None)
    if not callable(close):
        close = getattr(model, "close", None)
    if callable(close):
        close()


class YOLOERunner:
    """Own one SDK model and validate each physical input before inference.

    Attributes:
        binding: Validated input and output descriptors for this runtime.
        input_size: Fixed height and width in pixels.
    """

    def __init__(self, model, binding, metadata, *, session=None):
        """Take ownership of a loaded model and its optional session.

        Args:
            model: SDK runtime or injected host double.
            binding: Validated NV12 and head bindings.
            metadata: Physical names, shapes and dtypes used for validation.
            session: RuntimeSession that created the SDK object.
        """
        self.model = model
        self.session = session
        self.binding = binding
        self.contract = binding.contract
        self.input_adapter = binding.input_adapter
        self.input_names = self.input_adapter.input_names
        self.model_name = metadata.model_name
        self.input_shapes = metadata.input_shapes
        self.input_size = binding.selection.input_shape

    def close(self):
        """Detach SDK references before cleanup so repeated calls are harmless."""
        model, session = self.model, self.session
        self.model = self.session = None
        close_runtime(model, session)

    def prepare_input(self, y, uv):
        return self.input_adapter.build(y, uv)

    def set_scheduling_params(self, **kwargs):
        """Scope each explicit scheduling value to the selected SDK model."""
        values = {key: {self.model_name: value} for key, value in kwargs.items()
                  if value is not None}
        if values:
            method = getattr(self.model, "set_scheduling_params", None)
            if method is None:
                raise RuntimeError("Runtime does not support scheduling parameters.")
            method(**values)

    def __call__(self, tensors):
        if not isinstance(tensors, Mapping) or set(tensors) != {self.model_name}:
            raise ValueError("Expected exactly the bound model input mapping.")
        inputs = tensors[self.model_name]
        if not isinstance(inputs, Mapping) or set(inputs) != set(self.input_names):
            raise ValueError("NV12 input names differ from the binding.")
        for name in self.input_names:
            array = np.asarray(inputs[name])
            shape = (614400,) if self.input_adapter.packed else self.input_shapes[name]
            if (
                array.shape != shape
                or array.dtype != np.uint8
                or not array.flags.c_contiguous
            ):
                raise ValueError(f"{name} requires contiguous uint8 NV12 {shape}.")
        if self.model is None:
            raise RuntimeError("YOLOE runner is closed.")
        try:
            outputs = self.model.run(tensors)
        except Exception as error:
            raise RuntimeError(f"Model execution failed: {error}") from error
        return self.binding.read_raw_outputs(outputs)
