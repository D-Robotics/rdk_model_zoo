# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prompt-free YOLOE detection and instance segmentation for RDK boards.

Prepare packed or split NV12, run one SDK forward pass, then restore boxes and
masks using the input image's geometry. The CPU evaluator shares decode_result.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
import cv2
import numpy as np

from utils.py_utils import postprocess as post
from utils.py_utils.assets import sha256_file, verify_asset_file
from utils.py_utils.image import bgr_to_nv12_planes
from utils.py_utils.quantization import dequantize_tensor, validate_scale_quantization
from utils.py_utils.yoloe26_decode import decode_candidates, restore_masks
from utils.py_utils.yoloe26_geometry import PFGeometry, letterbox
from samples.vision.ultralytics_yolo.runtime.python.backend import (
    BindingError,
    DFLSegmentationContract,
    LTRBSegmentationContract,
    ModelBinding,
    ModelRunner,
    ModelSelection as RuntimeSelection,
    OutputBinding,
    RawOutputs,
    RuntimeMetadata,
    TensorContractError,
    bind_nv12_inputs,
)
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    ImageTransform,
    _semantic_outputs,
    inverse_boxes,
    resize_with_transform,
)
from samples.vision.yoloe.runtime.python.cli import (
    Config,
    Selection,
    resolve_selection,
    validate_config,
)


class PF11Contract(DFLSegmentationContract):
    """YOLOE-11/v8 segmentation heads at strides 8, 16 and 32.

    Attributes:
        allow_packed_nhwc: Accept an NHWC descriptor for packed X5 NV12.
        reg_bins: Number of DFL logits per box side (16).
    """

    allow_packed_nhwc = True

    def __init__(self):
        """Bind 4585 class logits, 64 DFL channels and 32 mask coefficients per cell.

        The three NHWC grids share one (1, 160, 160, 32) prototype tensor.
        """
        super().__init__(classes=4585)


def bgr_to_regular_nv12_planes(pixels):
    """Convert BGR to full-range NV12 as in the X5 1.2.8 calibration transform.

    Args:
        pixels: Even-sized uint8 BGR image of shape (H, W, 3).

    Returns:
        Contiguous uint8 Y (1, H, W, 1) and UV (1, H/2, W/2, 2) planes.

    Raises:
        ValueError: If the input is empty, odd-sized or not uint8 HWC BGR.
    """
    if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
            or pixels.ndim != 3 or pixels.shape[2] != 3
            or min(pixels.shape[:2]) <= 0 or any(v % 2 for v in pixels.shape[:2])):
        raise ValueError("Expected even-sized uint8 HWC BGR pixels.")
    # Sample chroma at the top-left pixel of each 2x2 block before uint8 truncation.
    b, g, r = (pixels[..., i].astype(np.float32) for i in range(3))
    y = np.float32(.299) * r + np.float32(.587) * g + np.float32(.114) * b
    u = (-np.float32(.169) * r - np.float32(.331) * g
         + np.float32(.5) * b + np.float32(128))[::2, ::2]
    v = (np.float32(.5) * r - np.float32(.419) * g
         - np.float32(.081) * b + np.float32(128))[::2, ::2]
    return (np.ascontiguousarray(y.astype(np.uint8)[None, ..., None]),
            np.ascontiguousarray(np.stack((u, v), axis=-1).astype(np.uint8)[None]))


class PF26Contract(LTRBSegmentationContract):
    """YOLOE-26 direct box regression and mask heads at strides 8, 16 and 32.

    Attributes:
        box_channels: Four offsets from each cell center in grid units.
        nms: Disabled because PF26 selects detections by global Top-K.
    """

    def __init__(self):
        """Bind 4585 class logits, four LTRB distances and 32 coefficients per cell.

        The three NHWC grids share one (1, 160, 160, 32) prototype tensor.
        """
        super().__init__(classes=4585)
        object.__setattr__(self, "nms", "none")


def validate_selection(selection):
    """Reject caller-forged publication facts as well as target/variant drift."""
    current = resolve_selection(
        selection.target,
        variant=selection.variant,
        asset_id=selection.source_asset_id,
        model_path=selection.model_path,
        local_float_sha256=selection.local_float_sha256,
    )
    if current != selection:
        raise ValueError("Selection differs from the active YOLOE manifest.")


def runtime_selection(selection):
    validate_selection(selection)
    contract = PF26Contract() if selection.variant.startswith("26") else PF11Contract()
    return RuntimeSelection(
        str(selection.model_path),
        target=selection.target,
        task="segment",
        contract=contract,
        input_shape=(640, 640),
        family="yoloe",
        artifact_id=selection.source_asset_id,
    )


def build_runner(selection, *, runtime_loader=None):
    """Load the selected artifact and bind its native input/output descriptors.

    Args:
        selection: Exact published or explicitly identified local float model.
        runtime_loader: Optional SDK-module factory for host injection.

    Returns:
        YOLOERunner: Loaded runner with validated NV12 and output contracts.

    Raises:
        ValueError: If artifact identity, tensor shape/dtype or SCALE metadata
            does not match the selected model.
    """
    selected = runtime_selection(selection)
    if runtime_loader is None:
        from utils.py_utils.platforms import require_execution_target

        require_execution_target(selection.target)
        if selection.local_float:
            if sha256_file(selection.model_path) != selection.local_float_sha256:
                raise ValueError("Local float SHA-256 mismatch.")
        else:
            verify_asset_file(selection.asset, selection.model_path)
    if runtime_loader is None:
        from utils.py_utils.runtime import RuntimeSession
        session = RuntimeSession(str(selection.model_path), target=selection.target)
        session.load()
        model = session.runtime
    else:
        model = runtime_loader().HB_HBMRuntime(str(selection.model_path))
    if len(getattr(model, "model_names", ())) != 1:
        raise BindingError("YOLOE requires exactly one model.")
    metadata = RuntimeMetadata.from_runtime(model)
    binding = bind_yoloe_outputs(selected, metadata, allow_integer=not (
        selection.published_float or selection.local_float or selection.published_int16),
        local_x5=(selection.local_float or selection.published_int16) and selection.target == "x5")
    if selection.published_int16 and np.dtype("int16") not in metadata.output_dtypes.values():
        raise BindingError("Published mixed X5 model requires INT16 classification heads.")
    return YOLOERunner(model, binding, metadata)


def bind_yoloe_outputs(selection, metadata, *, allow_integer, local_x5=False):
    """Bind ten unique NHWC heads by shape and validate their native quantization.

    Integer S heads retain their SCALE metadata until postprocess. Float heads
    remain raw logits; quantization never changes the decoder's sigmoid policy.

    Args:
        selection: Runtime selection carrying the PF11 or PF26 contract.
        metadata: Native SDK names, shapes, dtypes and quantization descriptors.
        allow_integer: Whether this is a published S native-output route.
        local_x5: Permit three symmetric INT16 classification heads on local PF11.

    Returns:
        ModelBinding: Physical inputs and ten semantic output roles.

    Raises:
        ValueError: On an invalid shape, dtype, NV12 or SCALE descriptor.
    """
    adapter = bind_nv12_inputs(
        resolve_platform(selection.target), metadata.model_name,
        metadata.input_names, metadata.input_shapes, metadata.input_dtypes,
        input_shape_override=(640, 640),
        allow_packed_nhwc=getattr(selection.contract, "allow_packed_nhwc", False),
    )
    # The spatial grid identifies the stride and the channel count identifies the head.
    box_channels = getattr(selection.contract, "box_channels", 64)
    kinds = (("cls", 4585), ("box", box_channels), ("mces", 32))
    expected = {
        f"{kind}_{stride}": (1, 640 // stride, 640 // stride, channels)
        for stride in (8, 16, 32)
        for kind, channels in kinds
    }
    expected["protos"] = (1, 160, 160, 32)
    if len(metadata.output_names) != 10 or len(set(metadata.output_names)) != 10:
        raise BindingError("YOLOE requires exactly ten unique NHWC outputs.")
    scaled = 0
    roles = {}
    for role, shape in expected.items():
        names = [n for n in metadata.output_names if metadata.output_shapes.get(n) == shape]
        if len(names) != 1:
            raise BindingError(f"YOLOE role {role} requires one NHWC tensor {shape}.")
        name = roles[role] = names[0]
        dtype = metadata.output_dtypes.get(name)
        if dtype == np.dtype("float32"):
            continue
        if (local_x5 and selection.target == "x5" and box_channels == 64
                and role.startswith("cls_") and dtype == np.dtype("int16")):
            info = metadata.output_quantization.get(name)
            validate_scale_quantization(info, shape)
            if np.size(info.scale) != 1 or np.any(getattr(info, "zero_point", [])):
                raise BindingError("Expected symmetric scalar INT16 classification.")
            scaled += 1
            continue
        expected_dtype = np.dtype("int32")
        if role == "protos":
            expected_dtype = np.dtype("int8" if box_channels == 4 else "int16")
        if not allow_integer or dtype != expected_dtype:
            raise BindingError(f"Unsupported YOLOE dtype for {name}: {dtype}.")
        validate_scale_quantization(metadata.output_quantization.get(name), shape)
    if scaled not in (0, 3):
        raise BindingError("Expected three INT16 classification heads.")
    output = YOLOEOutputBinding(
        model_name=metadata.model_name, role_to_name=roles,
        shapes=metadata.output_shapes, dtypes=metadata.output_dtypes,
        expected_shapes=expected, channels={r: sh[-1] for r, sh in expected.items()},
        layouts={r: "NHWC" for r in roles}, runtime_order=metadata.output_names,
        quants=metadata.output_quantization,
    )
    return ModelBinding(selection, selection.contract, metadata, adapter, output)


@dataclass(frozen=True)
class YOLOEOutputBinding(OutputBinding):
    """Validate native SDK arrays, then dequantize at the decode boundary.

    Attributes:
        quants: Physical-output SCALE descriptors for integer heads; float32
            heads retain their native values regardless of vestigial metadata.
    """

    quants: Mapping = field(default_factory=dict)

    def read_raw(self, outputs):
        """Return borrowed role-keyed native arrays without transforming values.

        Args:
            outputs: SDK model/output mapping or this binding's RawOutputs.

        Returns:
            RawOutputs: Arrays retaining their physical NHWC shape and dtype.

        Raises:
            TensorContractError: On foreign bindings, names, shape/dtype or
                nonfinite values.
        """
        if isinstance(outputs, RawOutputs):
            if outputs.binding is not self:
                raise TensorContractError("Raw outputs belong to a different model binding.")
            values = {self.role_to_name[r]: v for r, v in outputs.items()}
        else:
            values = self._unwrap(outputs)
        if not isinstance(values, Mapping) or set(values) != set(self.names):
            raise TensorContractError("YOLOE runtime output names differ from its binding.")
        result = {}
        for role, name in self.role_to_name.items():
            value = np.asarray(values[name])
            if (
                value.shape != self.expected_shapes[role]
                or value.dtype != self.dtypes[name]
                or not np.isfinite(value).all()
            ):
                raise TensorContractError(f"YOLOE output {name} differs from bound shape/dtype or is nonfinite.")
            result[role] = value
        return RawOutputs(result, self)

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


class YOLOERunner(ModelRunner):
    """Validate physical NV12 input before reusing the common raw SDK call."""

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
        return super().__call__(tensors)


@dataclass(frozen=True)
class Prepared:
    """Physical input and geometry for one prediction.

    Attributes:
        tensors: Model and input names mapped to owned uint8 NV12 arrays.
        context: ImageTransform for DFL models or PFGeometry for PF26.
    """

    tensors: Any
    context: Any


@dataclass(frozen=True)
class Result:
    """Owned instances in the source image coordinate system.

    Attributes:
        boxes: Float32 (N, 4) clipped xyxy pixel coordinates.
        scores: Float32 (N,) sigmoid probabilities.
        class_ids: Int64 (N,) indices into the fixed PF vocabulary.
        masks: Bool (N, H, W) on X5 DFL, otherwise N uint8 binary crops
            with bounds truncated to integer pixels. A crop axis can be empty.
        mask_layout: "full" for X5 DFL or "roi" for S DFL and PF26.
    """

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: Any
    mask_layout: str


def validate_context(context, selection, cfg):
    """Reject a context that does not belong to this variant and config.

    Args:
        context: The geometry object carried by :class:`Prepared`.
        selection: Resolved YOLOE selection naming the variant.
        cfg: Config naming the expected resize policy.

    Raises:
        ValueError: When the context type or geometry disagrees.
    """
    if selection.variant.startswith("26"):
        if not isinstance(context, PFGeometry):
            raise ValueError("YOLOE-26 requires its prepared PFGeometry.")
    elif (
        not isinstance(context, ImageTransform)
        or context.model_size != (640, 640)
        or context.resize_type != cfg.resize_type
    ):
        raise ValueError("YOLOE-11 requires its matching prepared ImageTransform.")


class YOLOE:
    """Reusable detector and segmenter for one board model.

    Attributes:
        selection: Resolved board, variant and model path.
        cfg: Immutable resize, scoring and mask options.
        runner: Bound NV12 runtime shared by successive predictions.
    """

    def __init__(self, selection, config=None, *, runner=None):
        """Load a 640x640 PF model or reuse a compatible runner.

        Args:
            selection: Published artifact or local model with a trusted digest.
            config: Optional Config with family-specific decoding settings.
            runner: Optional runner bound to the same selection and input size.

        Raises:
            ValueError: If configuration, identity or tensor bindings disagree.
            OSError: If the model file cannot be read.
            RuntimeError: If the board runtime cannot load the model.
        """
        self.selection = selection
        self.cfg = config or Config()
        validate_config(selection, self.cfg)
        selected = runtime_selection(selection)
        if runner is None:
            runner = build_runner(selection)
        self.runner = runner
        self.binding = self.runner.binding
        if self.binding.selection != selected or self.runner.input_size != (640, 640):
            raise ValueError("Injected runner does not match the YOLOE selection.")
        self.contract = self.binding.contract
        self.local_int16 = ((selection.local_float or selection.published_int16) and selection.target == "x5" and
                            np.dtype("int16") in self.binding.metadata.output_dtypes.values()
                            and not selection.variant.startswith("26"))

    def set_scheduling_params(self, *, priority=None, bpu_cores=None):
        """Forward explicit scheduling options to the board runtime.

        Args:
            priority: Optional scheduling priority in 0..255.
            bpu_cores: Optional sequence of BPU core IDs.

        Raises:
            RuntimeError: If the backend lacks scheduling support.
        """
        self.runner.set_scheduling_params(priority=priority, bpu_cores=bpu_cores)

    def preprocess(self, image):
        """Resize one image and encode the model's physical NV12 inputs.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Prepared with this image's resize and padding context plus uint8
            tensors. X5 uses (614400,) packed bytes. S boards use separate
            Y (1, 640, 640, 1) and UV (1, 320, 320, 2) planes.

        Raises:
            ValueError: If the image or encoded planes have invalid shape or dtype.
        """
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or min(image.shape[:2]) <= 0
        ):
            raise ValueError("Expected a nonempty uint8 HWC BGR image.")
        # Keep the exact integer resize and padding for the inverse box and mask transforms.
        if self.selection.variant.startswith("26"):
            pixels, context = letterbox(image)
        else:
            pixels, context = resize_with_transform(image, (640, 640), self.cfg.resize_type)
        # Match the calibration color range, including full-range X5 mixed-precision models.
        convert = (bgr_to_regular_nv12_planes
                   if (self.local_int16 or self.selection.variant == "11s-native-20261102" or
                       (self.selection.packed_nv12 and self.selection.variant.startswith(("26", "v8"))))
                   else bgr_to_nv12_planes)
        y, uv = convert(pixels)
        # The bound adapter packs Y followed by interleaved UV on X5 or binds two S inputs.
        return Prepared(self.runner.prepare_input(y, uv), context)

    def infer(self, prepared):
        """Run one forward pass without decoding the native outputs.

        Args:
            prepared: Prepared image or its bound uint8 NV12 tensor mapping.

        Returns:
            Borrowed RawOutputs valid until the next runner call. Each NHWC
            grid at stride 8/16/32 has 4585 classes, 64 (PF11) or 4 (PF26)
            box channels and 32 coefficients. The prototype is (1,160,160,32).
            Heads retain the bound float32 or SCALE int8/int16/int32 dtype.

        Raises:
            ValueError: If input names, layout or output tensors are invalid.
            RuntimeError: If the SDK call fails.
        """
        return self.runner(
            prepared.tensors if isinstance(prepared, Prepared) else prepared
        )

    def postprocess(self, outputs, context):
        """Restore detections and masks in original image coordinates.

        Args:
            outputs: Native arrays from the matching inference call.
            context: Geometry captured while preprocessing that image.

        Returns:
            Result with float32 (N, 4) xyxy pixel boxes, float32 (N,) scores
            and int64 (N,) PF IDs. X5 DFL returns bool (N, H, W) masks.
            S DFL and PF26 return uint8 0/1 masks cropped to integer boxes.

        Raises:
            ValueError: If geometry, head metadata or decoded values are invalid.
        """
        # Apply SCALE once at the decode boundary so the raw SDK arrays retain their dtype.
        semantic = _semantic_outputs(self.binding, self.contract, outputs, "YOLOE PF")
        return decode_result(semantic, self.contract, self.selection, self.cfg, context)

    def predict(self, image):
        """Run all stages with image-specific geometry.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Owned Result with source-pixel float32 xyxy boxes (N, 4),
            float32 probabilities (N,), int64 PF IDs (N,) and either bool
            (N, H, W) full masks on X5 DFL or N binary uint8 ROI masks.

        Raises:
            ValueError: If image validation or output decoding fails.
            RuntimeError: If board inference fails.
        """
        prepared = self.preprocess(image)
        return self.postprocess(self.infer(prepared), prepared.context)

    def pre_process(self, image):
        """Prepare an image through the legacy spelling of :meth:`preprocess`.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Prepared with packed or split uint8 NV12 and per-image geometry.

        Raises:
            ValueError: If the image shape or dtype is invalid.
        """
        return self.preprocess(image)

    def forward(self, prepared):
        """Call :meth:`infer` through the legacy runner interface.

        Args:
            prepared: Prepared image or bound uint8 NV12 tensor mapping.

        Returns:
            Ten borrowed NHWC heads in their native SDK dtypes.

        Raises:
            ValueError: If input or output tensors violate the binding.
            RuntimeError: If the SDK call fails.
        """
        return self.infer(prepared)

    def post_process(self, outputs, context):
        """Decode through the legacy spelling of :meth:`postprocess`.

        Args:
            outputs: Bound raw heads from the matching inference call.
            context: Geometry from the same input image.

        Returns:
            Result with source-pixel xyxy boxes, scores, PF IDs and full
            bool masks or binary uint8 ROIs.

        Raises:
            ValueError: If the context or tensors fail validation.
        """
        return self.postprocess(outputs, context)


def decode_result(semantic, contract, selection, cfg, context):
    """Decode one semantic output mapping for the selected variant.

    Shared by :meth:`YOLOE.postprocess` and the offline float evaluator.

    Args:
        semantic: Mapping of the ten semantic output roles to float arrays.
        contract: Bound variant contract (channel counts, required roles).
        selection: Resolved YOLOE selection naming target and variant.
        cfg: Config with score/NMS/morphology/max-det policy.
        context: The geometry context carried by this call's Prepared.

    Returns:
        Result: Owned boxes/scores/class_ids plus the variant's masks and
        the declared mask layout (``roi`` or ``full``).

    Raises:
        ValueError: On a config/context/semantic contract violation.
    """
    validate_config(selection, cfg)
    validate_context(context, selection, cfg)
    semantic = validate_semantic(semantic, contract)
    if selection.variant.startswith("26"):
        # PF26 ranks anchors globally and uses four direct LTRB distances without NMS.
        ordered = [semantic[role] for role in contract.required_roles]
        boxes, scores, ids, coefficients = decode_candidates(
            ordered, cfg.score_thres, cfg.max_det, cfg.single_label
        )
        # Mask restoration drops padding-only boxes. Keep classes and scores in the same order.
        boxes, masks, keep = restore_masks(
            boxes, coefficients, semantic["protos"][0], context, return_indices=True
        )
        return Result(boxes, scores[keep], ids[keep], masks, "roi")
    nms = 0.7 if cfg.nms_thres is None else cfg.nms_thres
    if selection.packed_nv12:
        values = decode_x5(semantic, contract, context, cfg.score_thres, nms, max_det=cfg.max_det)
        return Result(*values, "full")
    values = decode_s11(
        semantic, contract, context, cfg.score_thres, nms, do_morph=cfg.do_morph, max_det=cfg.max_det
    )
    return Result(*values, "roi")


def _nms_dfl(boxes, scores, ids, threshold):
    """Match C++ nms_e11 class order, stable score ties and strict suppression."""
    boxes = np.asarray(boxes, dtype=np.float32)
    threshold = np.float32(threshold)
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    keep = []
    # A stable score sort preserves anchor order on ties within each class.
    for label in np.unique(ids):
        indices = np.flatnonzero(ids == label)
        order = indices[np.argsort(-scores[indices], kind="stable")]
        while order.size:
            i, rest = order[0], order[1:]
            keep.append(i)
            width = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
            height = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
            intersection = np.maximum(width, 0) * np.maximum(height, 0)
            iou = intersection / (areas[i] + areas[rest] - intersection + 1e-9)
            order = rest[iou <= threshold]
    return np.asarray(keep, dtype=np.intp)


def _visible_dfl(boxes, scores, ids, threshold, transform, max_det):
    """Apply the E11/v8 cap after class-wise NMS, then discard padding-only boxes."""
    # Cap survivors across classes before discarding boxes that fall entirely in padding.
    keep = _nms_dfl(boxes, scores, ids, threshold)
    if len(keep) > max_det:
        keep = keep[np.argsort(-scores[keep], kind="stable")[:max_det]]
    restored = inverse_boxes(boxes[keep], transform)
    valid = np.all(restored[:, 2:] > restored[:, :2], axis=1)
    return keep[valid], restored[valid]


def decode_x5(outputs, contract, context, score_thres, nms_thres, *, max_det=300):
    """Keep source DFL/NMS, prototype probability crop and full-image bool masks.

    Args:
        outputs: Semantic role mapping with float32 cls/box/mces/protos heads.
        contract: Bound YOLOE-11 contract supplying the box channel count.
        context: ImageTransform of this call; supplies padding and sizes.
        score_thres: Minimum sigmoid probability of the highest-scoring class.
        nms_thres: Classwise NMS IoU threshold.
        max_det: Maximum candidates after NMS and before padding removal.

    Returns:
        Tuple of boxes (N,4) float32, scores (N,) float32, class ids (N,)
        int64, and bool masks (N,H,W) at the original image size.
    """
    boxes, scores, ids, coefficients = [], [], [], []
    threshold = -np.log(1.0 / np.clip(score_thres, 1e-6, 1.0 - 1e-6) - 1.0)
    # Each PF11 side is the expectation of 16 bins, then scaled by the grid stride.
    weights = np.arange(16, dtype=np.float32)[None, None, :]
    for stride in (8, 16, 32):
        conf, cls, selected = post.filter_classification(
            outputs[f"cls_{stride}"], threshold
        )
        boxes.append(
            post.decode_boxes(
                outputs[f"box_{stride}"], selected, 640 // stride, stride, weights
            )
        )
        scores.append(conf)
        ids.append(cls)
        coefficients.append(post.filter_mces(outputs[f"mces_{stride}"], selected))
    boxes, scores, ids, coefficients = [
        np.concatenate(x, axis=0) for x in (boxes, scores, ids, coefficients)
    ]
    keep, restored = _visible_dfl(boxes, scores, ids, nms_thres, context, max_det)
    boxes, scores, ids, coefficients = [
        x[keep] for x in (boxes, scores, ids, coefficients)
    ]
    # Project each retained 32-vector onto the shared prototype grid before sigmoid.
    proto = outputs["protos"][0].transpose(2, 0, 1)
    probabilities = post.sigmoid(
        (coefficients @ proto.reshape(32, -1)).reshape(-1, 160, 160)
    )
    # Source crops probabilities at prototype resolution before either resize.
    bounds = boxes * np.array([0.25, 0.25, 0.25, 0.25])
    x1, y1, x2, y2 = np.split(bounds[:, :, None], 4, axis=1)
    xx = np.arange(160, dtype=np.float32)[None, None, :]
    yy = np.arange(160, dtype=np.float32)[None, :, None]
    probabilities *= (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
    h, w = context.original_size
    left, top, _, _ = context.padding
    rh, rw = context.resized_size
    masks = []
    for probability in probabilities:
        padded = cv2.resize(probability, (640, 640), interpolation=cv2.INTER_LINEAR)
        content = padded[top : top + rh, left : left + rw]
        masks.append(cv2.resize(content, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5)
    return (
        restored,
        np.array(scores, dtype=np.float32, copy=True),
        np.array(ids, dtype=np.int64, copy=True),
        np.array(masks, dtype=bool).reshape(-1, h, w),
    )


def decode_s11(outputs, contract, transform, score_thres, nms_thres, *, do_morph, max_det=300):
    """S YOLOE-11 ROI decode: DFL/NMS candidates and uint8 prototype-crop masks.

    Clip the prototype crop to letterbox content before thresholding at
    0.5. Restore binary support after Lanczos4 and optional 5x5 opening.

    Args:
        outputs: Validated semantic role mapping (see :func:`validate_semantic`).
        contract: Bound PF11 contract supplying strides and reg bins.
        transform: ImageTransform of this call; supplies padding and sizes.
        score_thres: Class confidence threshold on the sigmoid class scores.
        nms_thres: Classwise NMS IoU threshold.
        max_det: Maximum candidates after NMS and before padding removal.
        do_morph: Apply the 5x5 opening after the Lanczos resize.

    Returns:
        Tuple of boxes (N,4) float32, scores (N,) float32, class ids (N,)
        int64, and uint8 ROI masks (one per box, including empty axes).
    """
    height, width = transform.model_size
    threshold = -np.log(1.0 / float(score_thres) - 1.0)
    # Use the same selected anchor indices for DFL bins and mask coefficients.
    weights = np.arange(contract.reg_bins, dtype=np.float32)[None, None, :]
    boxes, scores, ids, coefficients = [], [], [], []
    for stride in contract.strides:
        conf, cls, selected = post.filter_classification(
            outputs[f"cls_{stride}"], threshold
        )
        boxes.append(
            post.decode_boxes(
                outputs[f"box_{stride}"],
                selected,
                height // stride,
                stride,
                weights,
            )
        )
        scores.append(conf)
        ids.append(cls)
        coefficients.append(post.filter_mces(outputs[f"mces_{stride}"], selected))
    boxes, scores, ids, coefficients = [
        np.concatenate(x, axis=0) for x in (boxes, scores, ids, coefficients)
    ]
    keep, xyxy = _visible_dfl(boxes, scores, ids, nms_thres, transform, max_det)
    proto = outputs["protos"][0]
    left, top, right, bottom = transform.padding
    # Clip in model space so letterbox padding never contributes to the S11 prototype crop.
    crops = boxes[keep].copy()
    crops[:, ::2] = crops[:, ::2].clip(left, width - right)
    crops[:, 1::2] = crops[:, 1::2].clip(top, height - bottom)
    masks = post.decode_masks(
        coefficients[keep],
        crops,
        proto,
        width,
        height,
        proto.shape[1],
        proto.shape[0],
        mask_thresh=0.5,
    )
    oh, ow = transform.original_size
    rois = []
    for mask, box in zip(masks, xyxy):
        x1, y1, x2, y2 = np.clip(box, 0, (ow, oh, ow, oh)).astype(int)
        w, h = max(0, x2 - x1), max(0, y2 - y1)
        if not w or not h or not mask.size:
            rois.append(np.zeros((h, w), np.uint8))
            continue
        roi = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LANCZOS4)
        if do_morph:
            roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        rois.append((roi > 0).astype(np.uint8))
    return (
        np.array(xyxy, dtype=np.float32, copy=True),
        np.array(scores[keep], dtype=np.float32, copy=True),
        np.array(ids[keep], dtype=np.int64, copy=True),
        rois,
    )


def validate_semantic(outputs, contract):
    """An injected semantic mapping must satisfy the same float contract as the SDK.

    Args:
        outputs: Candidate semantic role mapping.
        contract: Bound contract supplying the box channel count.

    Returns:
        The same mapping, unchanged, after validation.

    Raises:
        ValueError: On missing/extra roles or wrong shape/dtype/finiteness.
    """
    expected = {
        f"{kind}_{stride}": (1, 640 // stride, 640 // stride, channels)
        for stride in (8, 16, 32)
        for kind, channels in [
            ("cls", 4585),
            ("box", getattr(contract, "box_channels", 64)),
            ("mces", 32),
        ]
    }
    expected["protos"] = (1, 160, 160, 32)
    if set(outputs) != set(expected):
        raise ValueError("YOLOE requires exactly ten semantic output roles.")
    for name, shape in expected.items():
        array = np.asarray(outputs[name])
        if (
            array.shape != shape
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"{name} requires finite float32 {shape}.")
    return outputs
