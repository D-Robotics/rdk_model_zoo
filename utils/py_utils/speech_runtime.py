# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Bind a single float feature map and output to the shared board runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.py_utils.assets import Asset
from utils.py_utils.platforms import resolve_target
from utils.py_utils.runtime_meta import MetadataMismatchError, RuntimeMetadata
from utils.py_utils.single_array_runner import SingleArrayRunner


@dataclass(frozen=True)
class _Selection:
    """Local model and concrete hardware selected for execution."""

    target: str
    model_path: Path
    asset: Asset


@dataclass(frozen=True)
class _Binding:
    """Names and physical dimensions validated before the first SDK call."""

    model_name: str
    input_name: str
    output_name: str
    metadata: RuntimeMetadata


def speech_runner(
    model_path: str | Path,
    *,
    target: str,
    sample_id: str,
    input_name: str,
    output_name: str,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    runtime_factory=None,
) -> SingleArrayRunner:
    """Load a manually compiled X5 model with a float32 feature-map interface.

    Args:
        model_path: Local binary prepared by the sample's conversion recipe.
        target: Requested board identity, either auto or x5.
        sample_id: Name of the speech sample for diagnostics.
        input_name: Input name declared by the export recipe.
        output_name: Output name declared by the export recipe.
        input_shape: Logical input shape, including batch size one.
        output_shape: Logical output shape, including batch size one.
        runtime_factory: Optional SDK substitute for host tests.

    Returns:
        Loaded runner producing an owned float32 array for each call.

    Raises:
        ValueError: If the board, model file or tensor contract is incompatible.
    """
    selected = resolve_target(target)
    if selected != "x5":
        raise ValueError(f"{sample_id} requires X5, got {selected}")
    path = Path(model_path).expanduser()
    if path.suffix != ".bin":
        raise ValueError(f"Expected an X5 .bin model, got {path}")
    asset = Asset(selected, sample_id, path.name, "bin", None, None)
    selection = _Selection(selected, path, asset)

    def bind(selection, meta):
        if (meta.input_names != (input_name,)
                or meta.output_names != (output_name,)):
            raise MetadataMismatchError(
                f"{sample_id} expects {input_name!r} and {output_name!r}, "
                f"got {meta.input_names} and {meta.output_names}")
        # F32 tensors already carry real values. Keep any SDK quantization
        # descriptors in the metadata snapshot without applying them again.
        for name, shape, shapes, dtypes in (
            (input_name, input_shape, meta.input_shapes, meta.input_dtypes),
            (output_name, output_shape, meta.output_shapes, meta.output_dtypes),
        ):
            actual = shapes.get(name, ())
            # Mapper can add singleton axes when packing an ONNX tensor for X5.
            if (not name or not actual or actual[0] != 1
                    or tuple(d for d in actual if d != 1)
                    != tuple(d for d in shape if d != 1)
                    or dtypes.get(name) != "float32"):
                raise MetadataMismatchError(
                    f"{selection.model_path}: expected {name} float32 {shape}, "
                    f"got {dtypes.get(name)} {actual}")
        return _Binding(meta.model_name, input_name, output_name, meta)

    runner = SingleArrayRunner(
        selection,
        binding_loader=bind,
        physical_input=lambda binding: (
            binding.metadata.input_shapes[input_name], np.float32),
        task_name=sample_id,
        runtime_factory=runtime_factory,
    )
    runner.load()
    return runner
