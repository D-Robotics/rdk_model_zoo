# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline HIMLoco policy stages, tensor binding and raw runner construction.

No robot control, SDK loading or file handling happens here: the board SDK
stays a lazy import inside the shared transport, and this module only
validates the fixed policy tensors, calls the runner and returns owned
actions. The model-owned loader :meth:`HimLocoTask.from_model` keeps runner
construction, load and binding inside the model class so callers never
assemble runners themselves. Offline policy inference only — never
actuators.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
import sys
import numpy as np
from utils.py_utils.platforms import require_execution_target
from utils.py_utils.runtime_meta import MetadataMismatchError, RuntimeMetadata
from utils.py_utils.single_array_runner import NamedArrayRunner
from .spec import ModelSelection, validate_selection

INPUT_NAME = "obs_history"
OUTPUT_NAME = "actions"


@dataclass(frozen=True)
class ModelBinding:
    """Validated X5 selection and physical SDK layouts for history and actions."""

    selection: ModelSelection
    metadata: RuntimeMetadata
    input_name: str = "obs_history"
    output_name: str = "actions"

    @property
    def model_name(self):
        return self.metadata.model_name


def bind_model(selection, metadata):
    """Bind fixed policy values in compact or singleton-spatial SDK layouts.

    The semantic interface remains obs_history F32[1,270] and actions
    F32[1,12]. X5 may expose those vectors as NCHW or NHWC with unit
    spatial dimensions; layouts that distribute values over multiple axes
    are rejected. The binding retains the exact physical SDK dimensions.
    """
    validate_selection(selection)
    meta = (
        metadata
        if isinstance(metadata, RuntimeMetadata)
        else RuntimeMetadata.from_mapping(metadata)
    )
    if meta.model_names != (meta.model_name,):
        raise MetadataMismatchError("HIMLoco requires exactly one packed model")
    for side, name, shape in (
        ("input", "obs_history", (1, 270)),
        ("output", "actions", (1, 12)),
    ):
        if (
            getattr(meta, side + "_names") != (name,)
            or getattr(meta, side + "_shapes").get(name) not in (
                shape, (1, shape[1], 1, 1), (1, 1, 1, shape[1])
            )
            or getattr(meta, side + "_dtypes").get(name) != "float32"
        ):
            raise MetadataMismatchError(f"Expected {side} {name} float32 {shape}")
    return ModelBinding(selection, meta)


class RuntimeModelRunner(NamedArrayRunner):
    """Lazy raw transport using shared board/hash gates and scheduling support."""

    def __init__(self, selection, *, runtime_factory=None, runtime=None):
        """Validate the X5 publication and configure lazy policy loading.

        Args:
            selection: Manifest entry and path for the fused policy.
            runtime_factory: Optional callable that opens a runtime by path.
            runtime: Optional runtime instance to use directly.

        Raises:
            ValueError: The selection differs from the published policy.
        """
        validate_selection(selection)
        super().__init__(
            selection,
            binding_loader=bind_model,
            physical_input=lambda binding: (
                binding.metadata.input_shapes[binding.input_name], "float32"
            ),
            task_name="HIMLoco",
            runtime_factory=runtime_factory,
            runtime=runtime,
            execution_target_gate=require_execution_target,
        )


    def __call__(self, tensors):
        """Adapt semantic policy vectors to the bound singleton SDK layout.

        Args:
            tensors: Exactly obs_history finite float32[1,270].

        Returns:
            dict: Owned actions float32[1,12], with values and joint order
            unchanged from the validated physical SDK output.

        Raises:
            ValueError: The semantic observation contract is violated.
            MetadataMismatchError: Physical runtime tensors changed.
        """
        binding = self.load()
        observation = _physical(tensors, INPUT_NAME, (1, 270))
        shape = binding.metadata.input_shapes[binding.input_name]
        outputs = super().__call__({binding.input_name: observation.reshape(shape)})
        return {OUTPUT_NAME: outputs[binding.output_name].reshape(1, 12)}


@dataclass(frozen=True)
class PreparedInput:
    """Owned float32 [1,270] tensors; no hidden history or mutable task context."""

    tensors: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class RawOutputs:
    """Owned raw model arrays and latency from this call, never instance state."""

    tensors: Mapping[str, np.ndarray]
    latency_ms: float


@dataclass(frozen=True)
class HimLocoResult:
    """Owned float32 [1,12] raw policy actions and synchronous runner latency."""

    actions: np.ndarray
    latency_ms: float


def _physical(values, name, shape):
    if not isinstance(values, Mapping) or set(values) != {name}:
        raise ValueError(f"Expected exactly one physical tensor {name!r}")
    value = values[name]
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.float32
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"{name} must be finite float32 {shape}")
    return np.array(value, order="C", copy=True)


class HimLocoTask:
    """Pure policy boundary for a separately bound, injected single-model runner.

    The caller supplies all six observations, current first. No history updates,
    joint reordering, input scaling, output clipping or action application occurs.
    Runner metadata/target checks belong to the SDK adapter. Instances keep no
    per-call result state; the runner itself may require serial access.
    """

    def __init__(self, runner):
        """Wrap a callable that maps observation history to policy actions.

        Args:
            runner: Bound runner accepting a named float32 tensor mapping.

        Raises:
            TypeError: The supplied runner is not callable.
        """
        if not callable(runner):
            raise TypeError("runner must be callable")
        self.runner = runner

    @classmethod
    def from_model(cls, selection, *, runtime=None, runtime_factory=None):
        """Construct the loaded policy task for one resolved selection.

        The model class owns the low-level assembly: it creates the raw
        runner, loads and binds the model (running the board/asset gates
        unless a ``runtime`` or ``runtime_factory`` host seam is supplied)
        and returns a task whose ``predict`` is ready to call.

        Args:
            selection: ModelSelection from ``resolve_selection``; its target
                must match the executing board on real execution.
            runtime: Optional injected SDK runtime (host-test seam).
            runtime_factory: Optional SDK factory callable (host-test seam).

        Returns:
            HimLocoTask: Loaded task constructed with the pure injected
            constructor; ``metadata``/``runtime_module_source`` expose the
            bound SDK evidence for reports.

        Raises:
            ValueError: Board identity or publication checks fail, or the
                selection differs from the declared X5 publication.
            MetadataMismatchError: SDK metadata differs from the policy
                contract.
            RuntimeError: The board SDK is unavailable or loading fails.
        """
        runner = RuntimeModelRunner(
            selection, runtime=runtime, runtime_factory=runtime_factory
        )
        runner.load()
        return cls(runner)

    @property
    def metadata(self):
        """Bound SDK metadata of the loaded model (evidence for reports)."""
        return self.runner.binding.metadata

    @property
    def runtime_module_source(self):
        """File (or synthesizing module) of the loaded board SDK runtime."""
        sdk_module = sys.modules.get("hbm_runtime")
        return str(
            getattr(sdk_module, "__file__", type(self.runner.runtime).__module__)
        )

    def set_scheduling_params(self, *, priority=None, bpu_cores=None) -> None:
        """Apply scheduling options to the loaded board runtime.

        Args:
            priority: Optional integer in [0, 255]; None leaves it unchanged.
            bpu_cores: Optional list of nonnegative BPU core indexes.

        Returns:
            None.

        Raises:
            ValueError: Priority or a core index is out of range.
            RuntimeError: The SDK cannot apply the scheduling options.
        """
        self.runner.set_scheduling_params(priority=priority, bpu_cores=bpu_cores)

    # ------------------------------------------------------------------
    # The three pipeline stages, each public and usable on its own.
    # ------------------------------------------------------------------

    def preprocess(self, observation):
        """Pack six observations in the supplied order, current first.

        Args:
            observation: 270 real values in C order, typically shaped (6, 45).

        Returns:
            PreparedInput holding an owned float32 obs_history array of shape (1, 270).

        Raises:
            ValueError: The values have the wrong count or cannot form finite float32 data.
        """
        value = np.asarray(observation)
        if value.size != 270 or value.dtype.kind not in "fiu":
            raise ValueError("Expected exactly 270 real numeric observation values")
        with np.errstate(over="ignore", invalid="ignore"):
            tensor = np.array(value, dtype=np.float32, order="C", copy=True).reshape(
                1, 270
            )
        if not np.isfinite(tensor).all():
            raise ValueError("Observation must contain finite float32 values")
        return PreparedInput({INPUT_NAME: tensor})

    def infer(self, tensors):
        """Measure one synchronous runner call, excluding tensor checks and copies.

        Args:
            tensors: Mapping containing float32 obs_history of shape (1, 270).

        Returns:
            RawOutputs with owned float32 actions (1, 12) and elapsed milliseconds.

        Raises:
            ValueError: An input or output violates the fixed tensor contract.
        """
        value = _physical(tensors, INPUT_NAME, (1, 270))
        start = perf_counter()
        outputs = self.runner({INPUT_NAME: value})
        elapsed = (perf_counter() - start) * 1000
        actions = _physical(outputs, OUTPUT_NAME, (1, 12))
        return RawOutputs({OUTPUT_NAME: actions}, elapsed)

    def postprocess(self, outputs):
        """Copy the policy actions without scaling, clipping or applying joint offsets.

        Args:
            outputs: RawOutputs returned by the corresponding infer call.

        Returns:
            HimLocoResult with owned float32 actions (1, 12) and runner latency in ms.

        Raises:
            ValueError: The action tensor or latency is invalid.
        """
        if not isinstance(outputs, RawOutputs):
            raise ValueError("Expected RawOutputs from the corresponding infer call")
        if (
            isinstance(outputs.latency_ms, bool)
            or not isinstance(outputs.latency_ms, (int, float))
            or not np.isfinite(outputs.latency_ms)
            or outputs.latency_ms < 0
        ):
            raise ValueError("Runner latency must be finite and nonnegative")
        return HimLocoResult(
            _physical(outputs.tensors, OUTPUT_NAME, (1, 12)), outputs.latency_ms
        )

    def predict(self, observation):
        """Run one offline policy step without retaining observation history.

        Args:
            observation: 270 prepared values, ordered from newest to oldest.

        Returns:
            HimLocoResult with float32 actions (1, 12) and runner latency in ms.

        Raises:
            ValueError: The observation or model output violates the policy contract.
        """
        prepared = self.preprocess(observation)
        return self.postprocess(self.infer(prepared.tensors))
