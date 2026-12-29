# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Detect text, rectify each box and decode the ordered crops with CTC."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from samples.vision.paddle_ocr.runtime.python.backend import (
    validate_stage_inputs,
    validate_stage_output,
)
from samples.vision.paddle_ocr.runtime.python.contracts import (
    MetadataMismatchError,
    OCRPair,
    StageContract,
)
from samples.vision.paddle_ocr.runtime.python.preprocess_v3 import prepare as prepare_v3


def ctc_decode_indices(
    indices: np.ndarray,
    tokens: Sequence[str],
    *,
    raw: bool = False,
    blank_symbol: str = "",
) -> str:
    """Decode an already-argmaxed CTC index sequence.

    Args:
        indices: One-dimensional integer array of predicted class IDs.
        tokens: Class strings with "blank" at index zero.
        raw: Keep repeats and blanks for diagnostic output.
        blank_symbol: String to emit for a blank in raw mode.

    Returns:
        Unicode text in sequence order.

    Raises:
        ValueError: Invalid indices or token table.
    """

    values = np.asarray(indices)
    if values.ndim != 1:
        raise ValueError(f"CTC indices must be one-dimensional, got {values.shape}.")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"CTC indices must be integers, got {values.dtype}.")
    token_table = tuple(tokens)
    if not token_table or token_table[0] != "blank":
        raise ValueError("CTC token table must contain 'blank' at class index 0.")
    if any(not isinstance(token, str) for token in token_table):
        raise ValueError("CTC token table entries must be strings.")

    result: list[str] = []
    previous = -1
    for value in values:
        index = int(value)
        if index < 0 or index >= len(token_table):
            raise ValueError(
                f"CTC class index {index} is outside the token table of length "
                f"{len(token_table)}."
            )
        if raw:
            result.append(blank_symbol if index == 0 else token_table[index])
        elif index != 0 and index != previous:
            result.append(token_table[index])
        previous = index
    return "".join(result)


def ctc_greedy_decode(scores: np.ndarray, tokens: Sequence[str]) -> str:
    """Decode one CTC score tensor using the source-compatible best path.

    ``scores`` may be ``[T,V]`` or ``[1,T,V]``.  Class zero is the blank.  A
    blank resets the repeated-token state. Argmax uses the model scores directly.

    Args:
        scores: Float32 score/logit tensor with one sequence.
        tokens: Token strings indexed by the final class dimension.

    Returns:
        The decoded Unicode text.

    Raises:
        ValueError: If rank, class count, dtype, or finite-value contracts are
            not satisfied.
    """

    values = np.asarray(scores)
    if values.ndim == 3:
        if values.shape[0] != 1:
            raise ValueError(f"CTC decoding accepts one batch, got {values.shape}.")
        values = values[0]
    if values.ndim != 2 or values.shape[0] <= 0 or values.shape[1] <= 0:
        raise ValueError(f"CTC scores must have shape (T,V) or (1,T,V), got {values.shape}.")
    if values.dtype != np.dtype("float32"):
        raise ValueError(f"CTC scores must be float32, got {values.dtype}.")
    if not np.all(np.isfinite(values)):
        raise ValueError("CTC scores contain NaN or infinity.")

    token_table = tuple(tokens)
    if len(token_table) != values.shape[1]:
        raise ValueError(
            f"CTC class count {values.shape[1]} does not match {len(token_table)} tokens."
        )
    if not token_table or token_table[0] != "blank":
        raise ValueError("CTC token table must contain 'blank' at class index 0.")
    if any(not isinstance(token, str) for token in token_table):
        raise ValueError("CTC token table entries must be strings.")

    indices = np.argmax(values, axis=1)
    return ctc_decode_indices(indices, token_table)

# ======================================================================
# Target-local geometry policies used by the detector stage.
# ======================================================================

def dilate_contours(
    contours: Iterable[np.ndarray],
    *,
    target: str,
    ratio_prime: float = 2.7,
) -> tuple[np.ndarray, ...]:
    """Expand contours with the target's source DB/pyclipper policy."""

    if target not in ("x5", "s100"):
        raise ValueError(f"Unsupported OCR geometry target {target!r}.")
    if not np.isfinite(ratio_prime) or ratio_prime < 0:
        raise ValueError("ratio_prime must be a finite non-negative number.")
    contours = tuple(contours)
    if not contours:
        return ()
    try:
        import pyclipper
    except ImportError as exc:  # pragma: no cover - exercised on SDK hosts
        raise RuntimeError(
            "pyclipper is required for OCR detection post-processing; install it "
            "for the execution environment."
        ) from exc

    expanded: list[np.ndarray] = []
    for contour in contours:
        polygon = np.asarray(contour)[:, 0, :]
        arc_length = cv2.arcLength(polygon, True)
        if arc_length == 0:
            continue
        distance = cv2.contourArea(polygon) * ratio_prime / arc_length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(polygon, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        solution = offset.Execute(distance)
        if target == "s100":
            # S100's source filters multi-polygons before conversion because
            # recent NumPy rejects ragged nested lists.
            if len(solution) != 1 or len(solution[0]) == 0:
                continue
            polygon_array = np.array(solution, dtype=np.int64)
        else:
            # X5's source converts first.  A ragged multi-polygon therefore
            # retains its observable NumPy ValueError behavior.
            polygon_array = np.array(solution)
        if polygon_array.size == 0 or len(polygon_array) != 1:
            continue
        expanded.append(polygon_array)
    return tuple(expanded)


def get_bounding_boxes(
    polygons: Iterable[np.ndarray],
    *,
    min_area: float = 100,
) -> tuple[np.ndarray, ...]:
    """Return source-compatible integer minimum-area rectangles."""

    if not np.isfinite(min_area) or min_area < 0:
        raise ValueError("min_area must be a finite non-negative number.")

    boxes: list[np.ndarray] = []
    for polygon in polygons:
        if cv2.contourArea(polygon) < min_area:
            continue
        rectangle = cv2.minAreaRect(polygon)
        boxes.append(cv2.boxPoints(rectangle).astype(np.int64))
    return tuple(boxes)


def crop_and_rotate_image(
    image: np.ndarray,
    box: np.ndarray,
    *,
    target: str,
) -> np.ndarray:
    """Perspective-crop one detected box with the target's edge policy."""

    if target not in ("x5", "s100"):
        raise ValueError(f"Unsupported OCR geometry target {target!r}.")

    rectangle = cv2.minAreaRect(box)
    box_points = cv2.boxPoints(rectangle).astype(np.intp)
    width = int(rectangle[1][0])
    height = int(rectangle[1][1])
    angle = rectangle[2]

    if target == "x5" and (width == 0 or height == 0):
        # X5 falls back to the full source for a degenerate box. DetectionResult
        # takes an owned copy before returning the crop.
        return image
    src_points = box_points.astype("float32")
    dst_points = np.array(
        [
            [0, height - 1],
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
        ],
        dtype="float32",
    )
    transform = cv2.getPerspectiveTransform(src_points, dst_points)
    warped = cv2.warpPerspective(image, transform, (width, height))
    if angle >= 45:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped

# ======================================================================
# Target-local OCR image and tensor preparation.
# ======================================================================

def prepare_detection(image: np.ndarray, pair: OCRPair) -> dict[str, np.ndarray]:
    """Pack an NV12 detector image or normalize an S-series BGR feature map."""

    _validate_bgr_image(image)

    if pair.detector.input_protocol == "bgr_imagenet_f32_nchw":
        return {pair.detector.input_names[0]: prepare_v3(image, "det")}
    # NV12 storage includes the UV plane, so resize to the logical image size.
    interpolation = cv2.INTER_LINEAR if pair.target == "x5" else cv2.INTER_AREA
    if pair.target == "x5":
        height, width = pair.detector.input_shapes["x"][2:]
    else:
        height, width = pair.detector.runtime_input_shapes["x_y"][1:3]
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    y, uv = _bgr_to_nv12_planes(resized)

    if pair.target == "x5":
        packed = np.concatenate((y.reshape(-1), uv.reshape(-1)), axis=0).reshape(
            pair.detector.runtime_input_shapes["x"]
        )
        return {"x": packed.astype(np.uint8, copy=False)}

    return {
        "x_y": y.astype(np.uint8, copy=False),
        "x_uv": uv.astype(np.uint8, copy=False),
    }


def prepare_recognition(image: np.ndarray, pair: OCRPair) -> dict[str, np.ndarray]:
    """Resize a crop to RGB or normalize and right-pad a BGR feature map."""

    _validate_bgr_image(image)

    if pair.recognizer.input_protocol == "bgr_norm_pad_f32_nchw":
        return {pair.recognizer.input_names[0]: prepare_v3(image, "rec")}
    shape = pair.recognizer.runtime_input_shapes["x"]
    height, width = shape[2], shape[3]
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    # Match both legacy Python wrappers' operation order: division produces a
    # float64 temporary and conversion to float32 happens before channel swap.
    resized = (resized / 255.0).astype(np.float32)
    rgb = resized[:, :, [2, 1, 0]]
    return {"x": rgb[None].transpose(0, 3, 1, 2)}


def _validate_bgr_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise ValueError("OCR image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"OCR image must have shape (H,W,3), got {image.shape}.")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("OCR image must have non-zero height and width.")
    if image.dtype != np.dtype("uint8"):
        raise ValueError(f"OCR image must be uint8 BGR, got {image.dtype}.")


def _bgr_to_nv12_planes(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the shared I420-to-NV12 conversion; preserve this entry's checks."""
    height, width = image.shape[:2]
    if height % 2 or width % 2:
        raise ValueError("NV12 preparation requires even image dimensions.")
    from utils.py_utils.image import bgr_to_nv12_planes as convert

    return convert(image)


StageRunner = Callable[[Mapping[str, np.ndarray]], Mapping[str, np.ndarray]]


@dataclass(frozen=True)
class DetectionResult:
    """Owned, ordered detector boxes and perspective crops."""

    boxes: tuple[np.ndarray, ...]
    crops: tuple[np.ndarray, ...]
    polygons: tuple[np.ndarray, ...] = ()

    def __post_init__(self) -> None:
        if len(self.boxes) != len(self.crops):
            raise ValueError("Detection boxes and crops must have equal lengths.")
        # ``polygons`` are the complete, ordered output of contour dilation.
        # ``get_bounding_boxes`` can then discard a polygon below ``min_area``;
        # consequently the two source lists are intentionally independent.
        object.__setattr__(
            self,
            "boxes",
            tuple(np.array(box, copy=True) for box in self.boxes),
        )
        object.__setattr__(
            self,
            "crops",
            tuple(np.array(crop, copy=True) for crop in self.crops),
        )
        object.__setattr__(
            self,
            "polygons",
            tuple(np.array(polygon, copy=True) for polygon in self.polygons),
        )


@dataclass(frozen=True)
class OCRResult:
    """Owned, ordered boxes and recognition strings from one image."""

    target: str
    detector_asset: str
    recognizer_asset: str
    boxes: tuple[np.ndarray, ...]
    texts: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.boxes) != len(self.texts):
            raise ValueError("OCR boxes and texts must have equal lengths.")
        object.__setattr__(
            self,
            "boxes",
            tuple(np.array(box, copy=True) for box in self.boxes),
        )
        object.__setattr__(self, "texts", tuple(str(text) for text in self.texts))

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation for the native CLI."""

        return {
            "target": self.target,
            "detector_asset": self.detector_asset,
            "recognizer_asset": self.recognizer_asset,
            "boxes": [box.tolist() for box in self.boxes],
            "texts": list(self.texts),
        }


@dataclass(frozen=True)
class DetectionInput:
    """Detector tensors and the source image borrowed until cropping finishes."""

    tensors: dict[str, np.ndarray]
    image: np.ndarray


def _call_runner(
    runner: StageRunner,
    contract: StageContract,
    inputs: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Validate both sides of the SDK or injected runner boundary."""
    prepared = validate_stage_inputs(contract, inputs)
    try:
        outputs = runner(prepared)
    except Exception as exc:
        raise RuntimeError(f"{contract.stage} runner call failed: {exc}") from exc
    if not isinstance(outputs, Mapping):
        raise MetadataMismatchError(
            f"{contract.stage} runner must return a flat mapping, got {type(outputs).__name__}."
        )
    return validate_stage_output(contract, outputs)


class OCRDetector:
    """Find text regions and return rectified crops in detector order."""

    def __init__(
        self,
        pair: OCRPair,
        runner: StageRunner,
        *,
        threshold: float = 0.5,
        ratio_prime: float = 2.7,
        min_area: float = 100,
    ) -> None:
        """Bind a detector and configure DB contour extraction.

        Args:
            pair: Detector metadata and target-specific image protocol.
            runner: Callable mapping named input tensors to a score map.
            threshold: Score cutoff in [0, 1].
            ratio_prime: Nonnegative contour expansion ratio.
            min_area: Minimum polygon area in squared source pixels.

        Raises:
            TypeError: The detector runner is not callable.
            ValueError: A numeric setting is nonfinite or out of range.
        """
        if not callable(runner):
            raise TypeError("detector_runner must be callable.")
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be a finite number in [0, 1].")
        if not np.isfinite(ratio_prime) or ratio_prime < 0:
            raise ValueError("ratio_prime must be a finite non-negative number.")
        if not np.isfinite(min_area) or min_area < 0:
            raise ValueError("min_area must be a finite non-negative number.")
        self.pair = pair
        self.runner = runner
        self.threshold = float(threshold)
        self.ratio_prime = float(ratio_prime)
        self.min_area = float(min_area)

    def preprocess(self, image: np.ndarray) -> DetectionInput:
        """Prepare the detector inputs and keep this call's crop context.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Source image and named 640x640 inputs, either packed or split
            uint8 NV12 planes or a normalized float32 (1, 3, 640, 640) BGR tensor.

        Raises:
            ValueError: Invalid shape, dtype or empty image.
        """
        return DetectionInput(prepare_detection(image, self.pair), image)

    def infer(self, prepared: DetectionInput) -> dict[str, np.ndarray]:
        """Run the detector without applying the score threshold.

        Args:
            prepared: Image and tensors returned by preprocess.

        Returns:
            Named float32 score map of shape (1, 1, 640, 640).

        Raises:
            MetadataMismatchError: Tensor names, shapes, dtypes or values are invalid.
            RuntimeError: The detector runner failed.
        """
        return _call_runner(self.runner, self.pair.detector, prepared.tensors)

    def postprocess(
        self, outputs: Mapping[str, np.ndarray], image: np.ndarray
    ) -> DetectionResult:
        """Restore the score mask to source dimensions and rectify text regions.

        Args:
            outputs: Named float32 detector map of shape (1, 1, 640, 640).
            image: Original uint8 BGR array from the same DetectionInput.

        Returns:
            Owned int64 (4, 2) boxes in source (x, y) pixels, uint8 BGR
            crops and expanded polygons before area filtering.

        Raises:
            ValueError: The image or detector output is invalid.
            RuntimeError: Contour expansion requires pyclipper.
        """
        _validate_bgr_image(image)
        validated = validate_stage_output(self.pair.detector, outputs)
        raw = validated[self.pair.detector.output_name]
        # Threshold before scaling back to source pixels, as in the DB decoder.
        mask = np.where(raw[0, 0] > self.threshold, 255, 0).astype(np.uint8)

        height, width = image.shape[:2]
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # S-series PP-OCRv3 uses the X5 DB crop policy regardless of the board.
        geometry = (
            "x5"
            if self.pair.detector.input_protocol == "bgr_imagenet_f32_nchw"
            else self.pair.target
        )
        polygons = dilate_contours(
            contours, target=geometry, ratio_prime=self.ratio_prime
        )
        boxes = get_bounding_boxes(polygons, min_area=self.min_area)
        crops = tuple(
            crop_and_rotate_image(image, box, target=geometry)
            for box in boxes
        )
        return DetectionResult(boxes=boxes, crops=crops, polygons=polygons)

    def predict(self, image: np.ndarray) -> DetectionResult:
        """Detect and crop text in a single image.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Ordered source-pixel boxes, crops and expanded polygons.

        Raises:
            ValueError: Invalid image or tensor data.
            RuntimeError: Detector execution or contour expansion failed.
        """
        prepared = self.preprocess(image)
        outputs = self.infer(prepared)
        return self.postprocess(outputs, prepared.image)


class OCRRecognizer:
    """Recognize one rectified word crop with the selected CTC vocabulary."""

    def __init__(
        self, pair: OCRPair, runner: StageRunner, *, vocabulary_path: str | None = None
    ) -> None:
        """Bind the recognizer and defer dictionary loading until first use.

        Args:
            pair: Recognizer metadata and vocabulary specification.
            runner: Callable mapping named crop tensors to CTC scores.
            vocabulary_path: Optional UTF-8 PP-OCRv6 dictionary override.

        Raises:
            TypeError: The recognizer runner is not callable.
        """
        if not callable(runner):
            raise TypeError("recognizer_runner must be callable.")
        self.pair = pair
        self.runner = runner
        self.vocabulary_path = vocabulary_path
        self._tokens: tuple[str, ...] | None = None

    def preprocess(self, crop: np.ndarray) -> dict[str, np.ndarray]:
        """Prepare a single crop with the recognizer's color and resize policy.

        Args:
            crop: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Named float32 NCHW (1, 3, 48, 320) tensor in RGB [0, 1]
            or right-padded BGR [-1, 1] for S-series PP-OCRv3.

        Raises:
            ValueError: Invalid shape, dtype or empty crop.
        """
        return prepare_recognition(crop, self.pair)

    def infer(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run the recognizer and validate the full score sequence.

        Args:
            inputs: Named float32 crop tensor returned by preprocess.

        Returns:
            Named float32 (1, 40, C) scores, with an extra trailing singleton
            on X5. C is 97 for PP-OCRv3 or 18710 for PP-OCRv6.

        Raises:
            MetadataMismatchError: Tensor names, shapes, dtypes or values are invalid.
            RuntimeError: The recognizer runner failed.
        """
        return _call_runner(self.runner, self.pair.recognizer, inputs)

    def postprocess(self, outputs: Mapping[str, np.ndarray]) -> str:
        """Collapse repeated predictions and remove CTC blanks.

        Args:
            outputs: Named float32 scores for 40 steps in the model layout.

        Returns:
            Decoded Unicode string, empty for all blanks.

        Raises:
            ValueError: Invalid output tensor or vocabulary.
            OSError: The configured vocabulary could not be read.
        """
        validated = validate_stage_output(self.pair.recognizer, outputs)
        raw = validated[self.pair.recognizer.output_name]
        scores = raw.reshape(1, 40, self.pair.vocabulary.class_count)
        if self._tokens is None:
            self._tokens = self.pair.vocabulary.load_tokens(self.vocabulary_path)
        return ctc_greedy_decode(scores, self._tokens)

    def predict(self, crop: np.ndarray) -> str:
        """Recognize one text region.

        Args:
            crop: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Decoded Unicode text for the crop.

        Raises:
            ValueError: Invalid crop, scores or vocabulary.
            OSError: The configured vocabulary could not be read.
            RuntimeError: Recognizer execution failed.
        """
        inputs = self.preprocess(crop)
        outputs = self.infer(inputs)
        return self.postprocess(outputs)


class OCRPipeline:
    """Run the detector once and the recognizer once per ordered crop."""

    def __init__(
        self,
        pair: OCRPair,
        detector_runner: StageRunner,
        recognizer_runner: StageRunner,
        *,
        vocabulary_path: str | None = None,
        threshold: float = 0.5,
        ratio_prime: float = 2.7,
        min_area: float = 100,
    ) -> None:
        """Compose the detector and recognizer from injectable runners.

        Args:
            pair: Matched detector, recognizer and vocabulary.
            detector_runner: Callable producing a named detection score map.
            recognizer_runner: Callable producing named CTC scores.
            vocabulary_path: Optional PP-OCRv6 dictionary override.
            threshold: Detector score cutoff in [0, 1].
            ratio_prime: Contour expansion ratio.
            min_area: Minimum polygon area in squared source pixels.

        Raises:
            TypeError: Either runner is not callable.
            ValueError: Invalid detector settings.
        """
        self.pair = pair
        self.detector = OCRDetector(
            pair, detector_runner, threshold=threshold, ratio_prime=ratio_prime, min_area=min_area
        )
        self.recognizer = OCRRecognizer(pair, recognizer_runner, vocabulary_path=vocabulary_path)

    @classmethod
    def from_models(
        cls,
        pair: OCRPair,
        *,
        vocabulary_path: str | None = None,
        threshold: float = 0.5,
        ratio_prime: float = 2.7,
        min_area: float = 100,
        priority: int | None = None,
        bpu_cores: list[int] | None = None,
        detector_runtime_factory=None,
        recognizer_runtime_factory=None,
        detector_runtime=None,
        recognizer_runtime=None,
    ) -> "OCRPipeline":
        """Construct the pipeline with two lazy stage runtimes.

        Each runner loads its own SDK session on first use. Applications can
        reuse the pipeline for successive images.

        Args:
            pair: Resolved finite detector/recognizer pair from
                ``resolve_pair``.
            vocabulary_path: Optional recognizer vocabulary path override.
            threshold: Detection binarization threshold (source default 0.5).
            ratio_prime: Unclip ratio for box expansion (source default 2.7).
            min_area: Minimum kept contour area (source default 100).
            priority: Optional integer in [0, 255] applied to both stages.
            bpu_cores: Optional list of nonnegative BPU core
                indexes applied to both stages.
            detector_runtime_factory: Optional detector SDK-object factory.
            recognizer_runtime_factory: Optional recognizer SDK-object factory.
            detector_runtime: Optional prebuilt detector SDK object.
            recognizer_runtime: Optional prebuilt recognizer SDK object.

        Returns:
            OCRPipeline: Composition ready for ordered ``predict`` calls.

        Raises:
            TypeError: An injected runner is not callable.
            ValueError: Pipeline parameters or local model settings are
                invalid.

        Notes:
            Each stage loads its model, validates metadata and applies scheduling
            before its first inference call. If detection yields no crops, the
            recognizer stays unloaded. Board or SDK failures propagate from
            stage execution through predict.
        """
        from samples.vision.paddle_ocr.runtime.python.backend import (
            create_stage_runners,
        )

        detector_runner, recognizer_runner = create_stage_runners(
            pair,
            priority=priority,
            bpu_cores=bpu_cores,
            detector_runtime_factory=detector_runtime_factory,
            recognizer_runtime_factory=recognizer_runtime_factory,
            detector_runtime=detector_runtime,
            recognizer_runtime=recognizer_runtime,
        )
        return cls(
            pair,
            detector_runner,
            recognizer_runner,
            vocabulary_path=vocabulary_path,
            threshold=threshold,
            ratio_prime=ratio_prime,
            min_area=min_area,
        )

    def predict(self, image: np.ndarray) -> OCRResult:
        """Detect text and recognize the resulting crops in order.

        Args:
            image: Nonempty uint8 BGR array of shape (H, W, 3).

        Returns:
            Owned int64 (4, 2) boxes in source (x, y) pixels and aligned
            Unicode texts. Empty detections skip the recognizer.

        Raises:
            ValueError: The input image is invalid.
            RuntimeError: A stage failed, with the crop index for recognition.
        """
        _validate_bgr_image(image)
        try:
            detection = self.detector.predict(image)
        except Exception as exc:
            raise RuntimeError(f"detector stage failed: {exc}") from exc
        texts: list[str] = []
        for index, crop in enumerate(detection.crops):
            try:
                texts.append(self.recognizer.predict(crop))
            except Exception as exc:
                raise RuntimeError(
                    f"recognizer stage failed for crop {index}: {exc}"
                ) from exc
        return OCRResult(
            target=self.pair.target,
            detector_asset=self.pair.detector_asset,
            recognizer_asset=self.pair.recognizer_asset,
            boxes=detection.boxes,
            texts=tuple(texts),
        )

    def __call__(self, image: np.ndarray) -> OCRResult:
        """Call ``predict`` using the functional pipeline spelling."""

        return self.predict(image)


__all__ = [
    "DetectionInput", "DetectionResult", "OCRDetector", "OCRRecognizer",
    "OCRPipeline", "OCRResult", "StageRunner",
]
