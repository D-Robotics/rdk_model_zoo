# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""The readable EfficientSAM encoder → decoder pipeline.

This file shows the sample's real two-model composition: the encoder turns
one image into an image embedding, the decoder turns that embedding into
mask candidates, and :meth:`EfficientSAMPipeline.predict` chains the two
stages with per-stage error attribution.  The SAM math itself stays in the
shared implementations — tensor preparation in ``utils/py_utils/sam_tensor_io.py``
and metadata validation in ``utils/py_utils/sam_binding.py`` — so nothing
here reimplements normalization, box validation or mask resizing.

The decoder of the published EfficientSAM artifacts uses the prompt that
was fixed at export time; a runtime box is rejected (the shared decoder
preparation raises for it).
"""

from __future__ import annotations

from typing import Any

from utils.py_utils.sam_stages import DecoderStage, EncoderStage, SAMPipeline, StageError


class EfficientSAMEncoder(EncoderStage):
    """Encoder stage with the canonical three-step spelling.

    ``preprocess``/``infer``/``postprocess`` are thin canonical aliases of
    the inherited shared implementation (``pre_process``/``forward``/
    ``post_process``); there is exactly one implementation.
    """

    def preprocess(self, image: Any):
        """Prepare one image for the encoder.

        Args:
            image: Finite numeric BGR array of shape (H, W, 3).

        Returns:
            PreparedStageInput with the original shape and a contiguous
            float32 RGB tensor in NCHW order (1, 3, 512, 512), normalized
            by dividing RGB values by 255.

        Raises:
            TypeError: The image has a nonnumeric dtype.
            ValueError: Invalid image shape, pixel values or input metadata.
        """
        return self.pre_process(image)

    def infer(self, prepared):
        """Run the encoder once.

        Args:
            prepared: Encoder preprocess result or its named tensor mapping.

        Returns:
            A mapping from image_embeddings to the native (1, 256, 32, 32)
            tensor, with the dtype reported by the runtime.

        Raises:
            MetadataMismatchError: An input or output fails tensor validation.
        """
        return self.forward(prepared)

    def postprocess(self, outputs):
        """Copy the encoder output for use by the decoder.

        Args:
            outputs: Native image_embeddings mapping returned by infer.

        Returns:
            An owned float32 NCHW embedding of shape (1, 256, 32, 32).

        Raises:
            MetadataMismatchError: The embedding fails tensor validation.
            ValueError: The encoder does not have exactly one output.
        """
        return self.post_process(outputs)


class EfficientSAMDecoder(DecoderStage):
    """Decoder stage with the canonical three-step spelling."""

    def preprocess(self, embedding: Any, *, box=None):
        """Prepare decoder inputs for the two fixed points.

        Args:
            embedding: Float32 NCHW encoder output of shape (1, 256, 32, 32).
            box: Must be None because the decoder contains two fixed points.

        Returns:
            PreparedStageInput with an owned float32 embedding and
            per-call context.

        Raises:
            TypeError: The embedding has a nonnumeric dtype.
            ValueError: Invalid embedding, input metadata or runtime box prompt.
        """
        return self.pre_process(embedding, box=box)

    def infer(self, prepared):
        """Run the decoder once.

        Args:
            prepared: Decoder preprocess result or its named tensor mapping.

        Returns:
            A mapping of native low_res_masks (1, 3, H, W) and
            iou_predictions (1, 3) or (1, 3, 1, 1) in the model's dtypes.

        Raises:
            MetadataMismatchError: An input or output fails tensor validation.
        """
        return self.forward(prepared)

    def postprocess(self, outputs):
        """Select the candidate with the highest predicted IoU.

        Args:
            outputs: Native low_res_masks logits and iou_predictions from infer.

        Returns:
            A dict with a boolean (512, 512) mask, float iou, integer
            mask_index and all float32 low_res_masks (1, 3, H, W).
            The mask uses bilinearly resized logits >= 0.

        Raises:
            MetadataMismatchError: The decoder outputs fail tensor validation.
            ValueError: The mask and score counts differ.
        """
        return self.post_process(outputs)


class EfficientSAMPipeline(SAMPipeline):
    """EfficientSAM pipeline with the real orchestration readable here.

    The two stage objects stay public (``encoder``/``decoder``) with their
    three-step APIs; ``encode_image``/``decode_masks`` run one stage each,
    and ``predict`` shows the composition.  Errors are attributed with the
    shared :class:`StageError` so callers can tell encoder from decoder
    failures; the failing stage's successor is never executed.

    Attributes:
        runner: Owner of the loaded encoder and decoder SDK runtimes.
        binding: Validated model-pair metadata and artifact selection.
        encoder: Public image-embedding stage.
        decoder: Public mask-decoding stage.
    """

    def __init__(self, runner, binding):
        """Bind only an ``efficient_sam`` model pair.

        Args:
            runner: Loaded encoder/decoder runtime pair.
            binding: Validated model-pair metadata for this sample.

        Raises:
            ValueError: if the supplied model binding belongs to another
                sample, before any runtime stage is constructed.
        """
        if getattr(getattr(binding, "selection", None), "sample", None) != "efficient_sam":
            raise ValueError("EfficientSAMPipeline requires an efficient_sam model binding")
        self.runner = runner
        self.binding = binding
        super().__init__(runner, binding)
        # Reuse the loaded runtimes when exposing the sample-specific stage methods.
        self.encoder = EfficientSAMEncoder(runner.encoder, binding.encoder)
        self.decoder = EfficientSAMDecoder(runner.decoder, binding.decoder)

    @classmethod
    def from_models(cls, selection, *, runtime_factory=None):
        """Load and bind the encoder/decoder pair and construct the pipeline.

        Args:
            selection: Resolved efficient_sam artifact paths and target from cli.
            runtime_factory: Optional SDK-compatible factory for injected runtimes.
                None uses the board SDK after checking the executing board.

        Returns:
            EfficientSAMPipeline: Pipeline owning both loaded models and metadata.

        Raises:
            ValueError: The selection belongs to another sample or board.
            RuntimeError: SDK loading or model initialization fails.
            MetadataMismatchError: Encoder/decoder tensors violate the contract.
        """
        if getattr(selection, "sample", None) != "efficient_sam":
            raise ValueError("EfficientSAMPipeline requires an efficient_sam model selection")
        from utils.py_utils.sam_runner import RuntimeModelRunner

        runner = RuntimeModelRunner(selection, runtime_factory=runtime_factory)
        binding = runner.load()
        return cls(runner, binding)

    def set_scheduling_params(self, *, priority=None, bpu_cores=None):
        """Apply scheduling settings to the encoder and decoder models.

        Args:
            priority: Native scheduling priority in 0..255, or None to retain it.
            bpu_cores: Nonempty list of nonnegative S-series core indexes.
                Use None on X5, which does not expose core selection here.

        Returns:
            None.

        Raises:
            ValueError: The scheduling arguments are invalid for the target.
            RuntimeError: Either SDK stage rejects the scheduling request.
        """
        self.runner.set_scheduling_params(priority=priority, bpu_cores=bpu_cores)

    def encode_image(self, image):
        """Run the encoder's three public steps and return the embedding."""
        prepared = self.encoder.preprocess(image)
        raw = self.encoder.infer(prepared)
        # Copy the embedding before another encoder call can reuse the SDK buffer.
        return self.encoder.postprocess(raw)

    def decode_masks(self, embedding):
        """Run the decoder's three public steps for one embedding."""
        # The exported decoder supplies the prompts, so only the embedding crosses stages.
        prepared = self.decoder.preprocess(embedding)
        raw = self.decoder.infer(prepared)
        return self.decoder.postprocess(raw)

    def predict(self, image):
        """Encode one image and segment it using the two fixed points.

        Args:
            image: Finite numeric BGR array of shape (H, W, 3).

        Returns:
            A dict with the selected boolean mask (512, 512), predicted
            iou (float), mask_index (0–2) and float32 low_res_masks
            (1, 3, H, W) for all three candidates.

        Raises:
            StageError: The encoder or decoder failed. The stage attribute
                identifies which one.
        """
        # Keep the error handlers separate so callers can identify the failing model.
        try:
            embedding = self.encode_image(image)
        except StageError:
            raise
        except Exception as exc:
            raise StageError("encoder", str(exc)) from exc
        try:
            return self.decode_masks(embedding)
        except StageError:
            raise
        except Exception as exc:
            raise StageError("decoder", str(exc)) from exc


__all__ = ["EfficientSAMDecoder", "EfficientSAMEncoder", "EfficientSAMPipeline"]
