# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Bind and run Paraformer stages, integrating predictor weights on CPU.

Each model consumes and returns named arrays. The pipeline connects encoder,
predictor, CIF and decoder, then converts decoder logits to text.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import wraps
from numbers import Integral
from time import perf_counter

import numpy as np

from utils.py_utils.runtime_meta import MetadataMismatchError, RuntimeMetadata
from utils.py_utils.single_array_runner import NamedArrayRunner
from samples.speech.paraformer.runtime.python.cif import cif_numpy
from samples.speech.paraformer.runtime.python.spec import (
    CONTEXT,
    STAGES,
    Selection,
    resolve_selections,
    variant_for_asset,
)

# ======================================================================
# Published tensor contracts (names/shapes follow the archived native
# lookup and ONNX extraction graphs).
# ======================================================================

INPUTS = {
    "encoder": {"features": (("speech",), (1, 400, 560), "float32")},
    "predictor": {"context": ((CONTEXT,), (1, 400, 512), "float32")},
    "decoder": {
        "context": ((CONTEXT,), (1, 400, 512), "float32"),
        "count": (("token_num",), (1,), "int32"),
        "bias": (("bias_embed",), (1, 1, 512), "float32"),
        "acoustic": (("onnx::Shape_8609", "shape_8609"), (1, 100, 512), "float32"),
    },
}


OUTPUTS = {
    "encoder": {"context": ((CONTEXT,), (1, 400, 512), "float32")},
    "predictor": {
        "alphas": (("/predictor/Add_output_0",), (1, 401), "float32"),
        "hidden": (("/predictor/Concat_5_output_0",), (1, 401, 512), "float32"),
    },
    "decoder": {"logits": (("logits",), (1, 100, 8404), "float32")},
}


@dataclass(frozen=True)
class Binding:
    """Validated publication and physical tensor bindings for one stage.

    Attributes:
        selection: Stage identity and HBM path.
        metadata: Names, shapes and dtypes observed by the runner.
        inputs: Input role to physical tensor name.
        outputs: Output role to physical tensor name.
    """

    selection: Selection
    metadata: RuntimeMetadata
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]

    @property
    def model_name(self):
        """Return the single model name exposed by the selected artifact."""
        return self.metadata.model_name


def _roles(names, shapes, dtypes, contracts):
    if len(set(names)) != len(names):
        raise MetadataMismatchError("Physical tensor names must be unique")
    roles = {}
    for role, (aliases, shape, dtype) in contracts.items():
        matches = [name for name in names if name in aliases]
        if len(matches) != 1:
            raise MetadataMismatchError(f"Expected one exact physical name for {role}")
        name = matches[0]
        if shapes.get(name) != shape or dtypes.get(name) != dtype:
            raise MetadataMismatchError(f"{name} must be {dtype} {shape}")
        roles[role] = name
    if set(names) != set(roles.values()):
        raise MetadataMismatchError("Unexpected extra physical tensors")
    return roles


def validate_selection(selection):
    """Check the stage against its publication before loading the SDK.

    Args:
        selection: Stage, asset and local path to check.

    Raises:
        ValueError: The stage, asset or default path disagrees with the manifest.
    """
    if selection.stage not in STAGES:
        raise ValueError("Unknown Paraformer stage")
    variant = variant_for_asset(
        selection.target, selection.stage, selection.asset.reference
    )
    group = resolve_selections(selection.target, variant=variant)
    expected = group[STAGES.index(selection.stage)]
    if selection.asset != expected.asset or (
        not selection.explicit_model_path
        and selection.model_path != expected.model_path
    ):
        raise ValueError("Selection does not match the declared stage publication/path")


def bind_model(selection, metadata):
    """Match one published stage to its physical tensors.

    Args:
        selection: Stage publication and HBM path.
        metadata: RuntimeMetadata or an equivalent mapping for one model.

    Returns:
        Binding containing the validated metadata and semantic role maps.

    Raises:
        ValueError: Model identity, count or tensors violate the stage contract.
    """
    validate_selection(selection)
    meta = (
        metadata
        if isinstance(metadata, RuntimeMetadata)
        else RuntimeMetadata.from_mapping(metadata)
    )
    if meta.model_names != (meta.model_name,):
        raise MetadataMismatchError(
            "Each Paraformer artifact must expose exactly one model"
        )
    inputs, outputs = bind_stage_io(selection.stage, meta)
    return Binding(selection, meta, inputs, outputs)


def bind_stage_io(stage, metadata):
    """Bind named stage I/O independently of the HBM publication.

    Args:
        stage: Encoder, predictor or decoder stage key.
        metadata: RuntimeMetadata or an equivalent physical tensor mapping.

    Returns:
        Input and output dictionaries mapping roles to exact tensor names.

    Raises:
        ValueError: The stage, names, shapes or dtypes are incompatible.
    """
    if stage not in STAGES:
        raise ValueError("Unknown Paraformer stage")
    meta = (
        metadata
        if isinstance(metadata, RuntimeMetadata)
        else RuntimeMetadata.from_mapping(metadata)
    )
    inputs = _roles(
        meta.input_names, meta.input_shapes, meta.input_dtypes, INPUTS[stage]
    )
    output_contract = dict(OUTPUTS[stage])
    # The source ONNX decoder also exposes token_num. Some compiled interfaces
    # eliminate that pass-through output. Validate it when present, never by position.
    if stage == "decoder" and "token_num" in meta.output_names:
        output_contract["count"] = (("token_num",), (1,), "int32")
    outputs = _roles(
        meta.output_names, meta.output_shapes, meta.output_dtypes, output_contract
    )
    return inputs, outputs


def physical_inputs(binding):
    """Describe required runner inputs in physical model order.

    Args:
        binding: Validated stage binding.

    Returns:
        Mapping from physical names to (shape, dtype) pairs.
    """
    return {
        name: (binding.metadata.input_shapes[name], binding.metadata.input_dtypes[name])
        for name in binding.metadata.input_names
    }

# ======================================================================
# Greedy token decoding and vocabulary validation.
# ======================================================================

def validate_vocabulary(vocabulary):
    """Freeze the vocabulary in decoder class order.

    Args:
        vocabulary: List or tuple of token strings.

    Returns:
        Tuple of 8404 unique nonempty tokens.

    Raises:
        ValueError: The vocabulary violates the decoder class contract.
    """
    if (
        not isinstance(vocabulary, (list, tuple))
        or len(vocabulary) != 8404
        or any(not isinstance(token, str) or not token for token in vocabulary)
        or len(set(vocabulary)) != 8404
    ):
        raise ValueError("Expected 8404 unique nonempty ordered vocabulary tokens")
    return tuple(vocabulary)


def decode_logits(logits, token_count, vocabulary):
    """Select the highest-scoring class at each valid decoder position.

    Args:
        logits: Finite float32 [1,100,8404] scores in batch/time/class order.
        token_count: Number of valid positions, from 0 through 100.
        vocabulary: Token strings in decoder class order.

    Returns:
        Text without special or BPE markers and all selected token IDs.
        Repeated IDs remain separate.

    Raises:
        ValueError: Scores, token count or vocabulary are invalid.
    """
    tokens = validate_vocabulary(vocabulary)
    if (
        not isinstance(logits, np.ndarray)
        or logits.shape != (1, 100, 8404)
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected finite float32 decoder logits [1,100,8404]")
    if type(token_count) is not int or not 0 <= token_count <= 100:
        raise ValueError("token_count must be an integer in [0,100]")
    ids = tuple(int(i) for i in np.argmax(logits[0, :token_count], axis=-1))
    words = [tokens[i] for i in ids]
    text = "".join(
        token.replace("@@", "")
        for token in words
        if not (token.startswith("<") and token.endswith(">"))
    )
    return text, ids

# ======================================================================
# Public per-model stages; CIF remains explicit in application composition.
# ======================================================================

class StageError(ValueError):
    """Stage/operation attribution with the original exception chained as cause."""

    def __init__(self, stage, operation, error):
        """Describe a failed stage operation.

        Args:
            stage: Name of the model or CPU bridge.
            operation: Method or integration step that failed.
            error: Original exception supplied by the caller.
        """
        self.stage, self.operation = stage, operation
        super().__init__(f"{stage} {operation} failed: {error}")


def attributed(operation):
    """Attach the model stage and method name to failures.

    Args:
        operation: An unbound stage method.

    Returns:
        A wrapped method that raises StageError with the original cause.
    """

    @wraps(operation)
    def execute(self, *args, **kwargs):
        try:
            return operation(self, *args, **kwargs)
        except Exception as error:
            raise StageError(self.stage, operation.__name__, error) from error

    return execute


def tensor(value, shape, name, dtype="float32"):
    """Validate one tensor without casting or reshaping it.

    Args:
        value: Array supplied by the caller or runner.
        shape: Required axis lengths.
        name: Tensor name for error reporting.
        dtype: Required NumPy element type.

    Returns:
        An owned C-contiguous copy with the requested shape and dtype.

    Raises:
        ValueError: Type, shape or finiteness checks fail.
    """
    if (
        not isinstance(value, np.ndarray)
        or value.shape != shape
        or value.dtype != np.dtype(dtype)
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"{name} must be finite {dtype} {shape}")
    return np.array(value, order="C", copy=True)


@dataclass(frozen=True)
class PreparedInput:
    """Inputs for one model call.

    Attributes:
        tensors: Owned arrays keyed by physical input name.
        context: Decoder token count in [0,100], or None for other stages.
    """

    tensors: dict[str, np.ndarray]
    context: int | None = None


@dataclass(frozen=True)
class Decoded:
    """Greedy text, unfiltered class IDs and the valid decoder position count."""

    text: str
    token_ids: tuple[int, ...]
    token_count: int


class RawStage:
    """One raw model call, owned array adaptation and exact required I/O checks."""

    def __init__(self, runner, inputs, outputs):
        """Bind a callable to one stage's named tensor contracts.

        Args:
            runner: Callable accepting and returning mappings of named arrays.
            inputs: Required input names mapped to (shape, dtype) pairs.
            outputs: Required output names mapped to (shape, dtype) pairs.

        Raises:
            TypeError: The runner is not callable.
            ValueError: Tensor names or role counts are invalid.
        """
        if not callable(runner):
            raise TypeError("runner must be callable")
        expected = {"encoder": (1, 1), "predictor": (1, 2), "decoder": (4, 1)}
        if (len(inputs), len(outputs)) != expected[self.stage] or any(
            not isinstance(name, str) or not name for name in (*inputs, *outputs)
        ):
            raise ValueError(
                "Each stage role requires a distinct nonempty physical name"
            )
        self.runner, self.inputs, self.outputs = runner, inputs, outputs

    def _validate(self, values, contracts, *, optional_count=False):
        if not isinstance(values, Mapping):
            raise ValueError("Expected a named tensor mapping")
        accepted = dict(contracts)
        if optional_count and "token_num" in values and "token_num" not in accepted:
            accepted["token_num"] = ((1,), "int32")
        if set(values) != set(accepted):
            raise ValueError(f"Expected exactly tensor names {tuple(accepted)}")
        return {
            name: tensor(values[name], shape, name, dtype)
            for name, (shape, dtype) in accepted.items()
        }

    @attributed
    def infer(self, tensors):
        """Execute one model and copy its raw outputs before buffer reuse.

        Args:
            tensors: Physical inputs from preprocess, finite float32 arrays
                except for the decoder's int32 [1] count in [0,100].

        Returns:
            Named, owned arrays matching the bound output shapes and dtypes.
            The decoder may also return an int32 [1] token count.

        Raises:
            StageError: Input validation, runner execution or output checks fail.
        """
        feed = self._validate(tensors, self.inputs)
        if self.stage == "decoder" and not 0 <= int(feed[self.count_name][0]) <= 100:
            raise ValueError("token count must be in [0,100]")
        return self._validate(
            self.runner(feed), self.outputs, optional_count=self.stage == "decoder"
        )


class EncoderStage(RawStage):
    """Map normalized speech frames to contextual encoder states."""

    stage = "encoder"

    def __init__(self, runner, input_name, output_name):
        """Bind the encoder to its feature and context tensors.

        Args:
            runner: Named-array encoder callable.
            input_name: Physical speech feature input.
            output_name: Physical encoder context output.

        Raises:
            TypeError: The runner is not callable.
            ValueError: A tensor name is invalid.
        """
        self.input_name, self.output_name = input_name, output_name
        super().__init__(
            runner,
            {input_name: ((1, 400, 560), "float32")},
            {output_name: ((1, 400, 512), "float32")},
        )

    @attributed
    def preprocess(self, features):
        """Bind one utterance to the encoder input.

        Args:
            features: Float32 [1,400,560] batch/time/feature array after CMVN.

        Returns:
            PreparedInput owning a contiguous copy of the features.

        Raises:
            StageError: Features have invalid shape, dtype or values.
        """
        return PreparedInput(
            {self.input_name: tensor(features, (1, 400, 560), "features")}
        )

    @attributed
    def postprocess(self, outputs):
        """Extract context shared by the predictor and decoder.

        Args:
            outputs: Named raw encoder arrays.

        Returns:
            Owned float32 [1,400,512] batch/time/channel context.

        Raises:
            StageError: The context tensor is missing or malformed.
        """
        return self._validate(outputs, self.outputs)[self.output_name]


class PredictorStage(RawStage):
    """Predict frame weights and hidden states for CPU CIF integration."""

    stage = "predictor"

    def __init__(self, runner, input_name, alphas_name, hidden_name):
        """Bind predictor input and output names.

        Args:
            runner: Named-array predictor callable.
            input_name: Physical encoder context input.
            alphas_name: Physical frame weight output.
            hidden_name: Physical hidden state output.

        Raises:
            TypeError: The runner is not callable.
            ValueError: Names are invalid or outputs coincide.
        """
        self.input_name, self.alphas_name, self.hidden_name = (
            input_name,
            alphas_name,
            hidden_name,
        )
        super().__init__(
            runner,
            {input_name: ((1, 400, 512), "float32")},
            {
                alphas_name: ((1, 401), "float32"),
                hidden_name: ((1, 401, 512), "float32"),
            },
        )

    @attributed
    def preprocess(self, context):
        """Prepare a separate predictor input buffer.

        Args:
            context: Float32 [1,400,512] batch/time/channel encoder states.

        Returns:
            PreparedInput owning the named context copy.

        Raises:
            StageError: Context shape, dtype or values are invalid.
        """
        return PreparedInput(
            {self.input_name: tensor(context, (1, 400, 512), "context")}
        )

    @attributed
    def postprocess(self, outputs):
        """Extract the two arrays needed for CIF.

        Args:
            outputs: Named raw predictor arrays.

        Returns:
            Owned float32 weights [1,401] and hidden states [1,401,512].

        Raises:
            StageError: Predictor outputs are missing or malformed.
        """
        raw = self._validate(outputs, self.outputs)
        return raw[self.alphas_name], raw[self.hidden_name]


class DecoderStage(RawStage):
    """Bind CIF embeddings and decode the valid prefix of token logits."""

    stage = "decoder"

    def __init__(
        self,
        runner,
        context_name,
        count_name,
        bias_name,
        acoustic_name,
        logits_name,
        vocabulary,
    ):
        """Bind the four decoder inputs, scores and class vocabulary.

        Args:
            runner: Named-array decoder callable.
            context_name: Encoder context input.
            count_name: CIF token count input.
            bias_name: Zero bias embedding input.
            acoustic_name: CIF acoustic embedding input.
            logits_name: Decoder class score output.
            vocabulary: Ordered list or tuple of 8404 tokens.

        Raises:
            TypeError: The runner is not callable.
            ValueError: Names or vocabulary violate the decoder contract.
        """
        (
            self.context_name,
            self.count_name,
            self.bias_name,
            self.acoustic_name,
            self.logits_name,
        ) = (context_name, count_name, bias_name, acoustic_name, logits_name)
        self.vocabulary = validate_vocabulary(vocabulary)
        super().__init__(
            runner,
            {
                context_name: ((1, 400, 512), "float32"),
                count_name: ((1,), "int32"),
                bias_name: ((1, 1, 512), "float32"),
                acoustic_name: ((1, 100, 512), "float32"),
            },
            {logits_name: ((1, 100, 8404), "float32")},
        )

    @attributed
    def preprocess(self, context, count, acoustic):
        """Snapshot the valid token count with the decoder inputs.

        Args:
            context: Float32 [1,400,512] encoder states.
            count: Int32 [1] CIF token count in [0,100].
            acoustic: Float32 [1,100,512] CIF embeddings in token order.

        Returns:
            PreparedInput owning all arrays, including a zero float32
            [1,1,512] bias, with the Python integer count as context.

        Raises:
            StageError: The arrays or token count are invalid.
        """
        values = {
            self.context_name: context,
            self.count_name: count,
            self.bias_name: np.zeros((1, 1, 512), np.float32),
            self.acoustic_name: acoustic,
        }
        values = self._validate(values, self.inputs)
        length = int(values[self.count_name][0])
        if not 0 <= length <= 100:
            raise ValueError("token count must be in [0,100]")
        return PreparedInput(values, length)

    @attributed
    def postprocess(self, outputs, context):
        """Decode the positions selected by this call's CIF count.

        Args:
            outputs: Named float32 [1,100,8404] logits and optional int32
                [1] count from the same decoder execution.
            context: Integer token count saved by preprocess.

        Returns:
            Decoded text, IDs including special tokens and valid count.

        Raises:
            StageError: Output tensors or the supplied count are invalid.
        """
        raw = self._validate(outputs, self.outputs, optional_count=True)
        text, ids = decode_logits(raw[self.logits_name], context, self.vocabulary)
        return Decoded(text, ids, context)

# ======================================================================
# Three shared raw runners with explicit model binding.
# ======================================================================

def load_model_runners(selections, vocabulary, *, runtime_factory=None):
    """Validate and load the three physical model contracts.

    Args:
        selections: Ordered encoder, predictor and decoder selections for S100.
        vocabulary: Ordered 8404-token decoder vocabulary, validated before load.
        runtime_factory: Optional injected SDK factory accepting a model path.

    Returns:
        tuple: Three loaded NamedArrayRunner instances and their TensorNames.

    Raises:
        ValueError: A selection, vocabulary or tensor contract is invalid.
        RuntimeError: Board SDK loading fails. Normal loading checks board
            identity and asset files before constructing the SDK.
    """
    validate_vocabulary(vocabulary)
    if tuple(s.stage for s in selections) != STAGES:
        raise ValueError("Expected ordered encoder, predictor and decoder selections")
    if any(s.target != "s100" for s in selections):
        raise ValueError("All three models must target s100")
    variants = {
        variant_for_asset(s.target, s.stage, s.asset.reference) for s in selections
    }
    if len(variants) != 1:
        raise ValueError("Paraformer stages must belong to one complete publication profile")
    for selection in selections:
        validate_selection(selection)
    runners = tuple(
        NamedArrayRunner(
            selection,
            binding_loader=bind_model,
            physical_inputs=physical_inputs,
            task_name=f"Paraformer {selection.stage}",
            runtime_factory=runtime_factory,
        )
        for selection in selections
    )
    encoder, predictor, decoder = (runner.load() for runner in runners)

    names = TensorNames(
        encoder_input=encoder.inputs["features"],
        encoder_output=encoder.outputs["context"],
        predictor_input=predictor.inputs["context"],
        predictor_alphas=predictor.outputs["alphas"],
        predictor_hidden=predictor.outputs["hidden"],
        decoder_context=decoder.inputs["context"],
        decoder_count=decoder.inputs["count"],
        decoder_bias=decoder.inputs["bias"],
        decoder_acoustic=decoder.inputs["acoustic"],
        decoder_logits=decoder.outputs["logits"],
    )
    return runners, names

# ======================================================================
# Application-level three-model composition, with an explicit CPU CIF
# bridge.
# ======================================================================

@dataclass(frozen=True)
class TensorNames:
    """Names supplied by model binding; no positional or substring fallback."""

    encoder_input: str
    encoder_output: str
    predictor_input: str
    predictor_alphas: str
    predictor_hidden: str
    decoder_context: str
    decoder_count: str
    decoder_bias: str
    decoder_acoustic: str
    decoder_logits: str

    def __post_init__(self):
        if any(
            not isinstance(getattr(self, field.name), str)
            or not getattr(self, field.name)
            for field in fields(self)
        ):
            raise ValueError("Every tensor role requires a nonempty name")
        if (
            self.predictor_alphas == self.predictor_hidden
            or len(
                {
                    self.decoder_context,
                    self.decoder_count,
                    self.decoder_bias,
                    self.decoder_acoustic,
                }
            )
            != 4
        ):
            raise ValueError("Distinct tensor roles cannot share a physical name")


@dataclass(frozen=True)
class Prediction:
    """Transcription and stage timings for one utterance.

    Attributes:
        text: Decoded text with special and BPE markers removed.
        token_ids: Selected class IDs before marker removal.
        token_count: Valid CIF positions, capped at 100.
        timings_ms: Model inference and CIF times in milliseconds. Decoder
            time is None when CIF emitted no tokens.
        decoder_executed: Whether the decoder was called.
    """

    text: str
    token_ids: tuple[int, ...]
    token_count: int
    timings_ms: dict[str, float | None]
    decoder_executed: bool


class ParaformerPipeline:
    """Compose encoder → predictor → CPU CIF → decoder → greedy text.

    Attributes:
        runners: Ordered encoder, predictor and decoder callables. Pipelines
            created by from_models own three loaded NamedArrayRunner instances.
        names: Bound physical tensor names for the complete model group.
        vocabulary: Frozen ordered decoder token strings.
        encoder_stage: Feature-to-context stage using float32 [1,400,560] input.
        predictor_stage: Context-to-weight/hidden stage for the CPU CIF bridge.
        decoder_stage: Context/acoustic/count-to-token stage.
    """

    def __init__(self, encoder, predictor, decoder, names, vocabulary):
        """Compose three reusable model runners around the CPU CIF bridge.

        Args:
            encoder: Named-array feature-to-context callable.
            predictor: Named-array context-to-weights and hidden states callable.
            decoder: Named-array embedding-to-logits callable.
            names: TensorNames bound to these three models.
            vocabulary: Ordered sequence of 8404 decoder token strings.

        Raises:
            TypeError: Runners are not callable or names are not TensorNames.
            ValueError: Vocabulary or stage bindings are invalid.
        """
        if not all(callable(runner) for runner in (encoder, predictor, decoder)):
            raise TypeError("Each model requires its own callable runner")
        if not isinstance(names, TensorNames):
            raise TypeError("Expected explicit TensorNames from model binding")
        self.runners = (encoder, predictor, decoder)
        self.encoder = encoder
        self.predictor = predictor
        self.decoder = decoder
        self.names = names
        self.vocabulary = validate_vocabulary(vocabulary)
        self.encoder_stage = EncoderStage(
            lambda feed: self.encoder(feed), names.encoder_input, names.encoder_output
        )
        self.predictor_stage = PredictorStage(
            lambda feed: self.predictor(feed),
            names.predictor_input,
            names.predictor_alphas,
            names.predictor_hidden,
        )
        self.decoder_stage = DecoderStage(
            lambda feed: self.decoder(feed),
            names.decoder_context,
            names.decoder_count,
            names.decoder_bias,
            names.decoder_acoustic,
            names.decoder_logits,
            self.vocabulary,
        )

    @classmethod
    def from_models(cls, selections, vocabulary, *, runtime_factory=None):
        """Load and bind the encoder, predictor and decoder for inference.

        Args:
            selections: Ordered encoder, predictor and decoder selections
                targeting S100. Normal loading checks board and model identity.
            vocabulary: Ordered sequence of 8404 decoder token strings.
            runtime_factory: Optional SDK factory used for injected runtimes.

        Returns:
            ParaformerPipeline: A loaded pipeline ready for predict.

        Raises:
            ValueError: Model selections, vocabulary or physical tensor metadata
                do not match the declared three-model contract.
            RuntimeError: SDK construction or model loading fails.
        """

        runners, names = load_model_runners(
            selections, vocabulary, runtime_factory=runtime_factory
        )
        return cls(*runners, names, vocabulary)

    def set_scheduling_params(self, *, priority=None, bpu_cores=None):
        """Apply model-keyed scheduling to all three loaded runtimes.

        Args:
            priority: Optional integer SDK scheduling priority in [0,255].
            bpu_cores: Optional list of nonnegative BPU core indexes.

        Raises:
            RuntimeError: Any runtime lacks a scheduling setter or rejects it.
            ValueError: Scheduling values are invalid. SDK failures propagate;
                earlier applied settings are retained if a later setter fails.
        """
        if priority is None and bpu_cores is None:
            return
        for runner in self.runners:
            if not callable(getattr(runner.runtime, "set_scheduling_params", None)):
                raise RuntimeError(
                    "Every model runtime must expose set_scheduling_params"
                )
        for runner in self.runners:
            runner.set_scheduling_params(priority=priority, bpu_cores=bpu_cores)

    def predict(self, features, feature_length):
        """Transcribe one prepared utterance in encoder, predictor, CIF and decoder order.

        Args:
            features: Finite float32 [1,400,560] batch/time/feature array.
            feature_length: Valid frames in [1,400] before zero padding.

        Returns:
            Prediction with text, token IDs and stage timings excluding file
            I/O and frontend work. Zero tokens skip decoding and yield empty text.

        Raises:
            ValueError: The valid frame count is out of range or not integral.
            StageError: A model stage or CIF fails, with the original cause chained.
        """
        if (
            isinstance(feature_length, (bool, np.bool_))
            or not isinstance(feature_length, Integral)
            or not 1 <= feature_length <= 400
        ):
            raise ValueError("feature_length must be an integer in [1,400]")
        timings = {}
        # Keep the encoder context for both the predictor and decoder.
        prepared = self.encoder_stage.preprocess(features)
        start = perf_counter()
        raw = self.encoder_stage.infer(prepared.tensors)
        timings["encoder"] = (perf_counter() - start) * 1000
        context = self.encoder_stage.postprocess(raw)

        prepared = self.predictor_stage.preprocess(context)
        start = perf_counter()
        raw = self.predictor_stage.infer(prepared.tensors)
        timings["predictor"] = (perf_counter() - start) * 1000
        alphas, hidden = self.predictor_stage.postprocess(raw)

        start = perf_counter()
        try:
            acoustic, count = cif_numpy(alphas, hidden, real_T=feature_length)
        except Exception as error:
            raise StageError("cif", "integrate", error) from error
        timings["cif"] = (perf_counter() - start) * 1000
        token_count = int(count[0])
        # A silent utterance has no decoder positions or decoder timing.
        if token_count == 0:
            timings["decoder"] = None
            return Prediction("", (), 0, timings, False)

        prepared = self.decoder_stage.preprocess(context, count, acoustic)
        start = perf_counter()
        raw = self.decoder_stage.infer(prepared.tensors)
        timings["decoder"] = (perf_counter() - start) * 1000
        decoded = self.decoder_stage.postprocess(raw, prepared.context)
        return Prediction(
            decoded.text, decoded.token_ids, decoded.token_count, timings, True
        )
