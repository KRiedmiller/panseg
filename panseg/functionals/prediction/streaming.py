"""Lazy, bounded-memory native U-Net prediction for frames and time series.

The eager path stays in :mod:`panseg.functionals.prediction.prediction`. This
module shares its planner (:func:`resolve_native_unet_plan`), metadata-only
planner (:func:`resolve_native_unet_plan_from_metadata`), patch grid
(:func:`patch_starts`), input framing, output activation and halo/activation
post-processing, and replaces only the full-volume padding/statistics/output
accumulators with lazy bounded tasks:

* per selected timepoint, global mean/std are computed lazily in one gated
  sequential pass over the original unpadded float32 input (all input channels)
  and shared by every patch task of that timepoint;
* a patch read maps padded halo coordinates through the existing two-stage
  reflection directly to a bounded slice of the unpadded input;
* each patch forward returns all output channels together, and every bounded
  output-group task computes its own contributing patches under the working
  gate, caches those bounded patch results locally, and reduces them in native
  tile order into group-local sums and counts before averaging;
* output groups are published as chunks of one lazy Dask array, so the task
  layer can expose one lazy ``PanSegImage`` per output channel. Separate output
  groups may recompute shared boundary patches; patch results are never left as
  Dask scheduler dependencies.

All memory-holding work in one run -- the statistics source pass, a patch
source read + standardization + forward batch, and an output-group
accumulation -- acquires one shared ``_WorkingUnitGate``. A time series shares
one loaded model and one gate across all its timepoints, which are assembled
incrementally through the bounded timepoint executor. Host working-unit
admission and accelerator patch-batch admission are bounded independently; a
device-budget or OOM retry keeps the spatial plan fixed and discards partial
group work. No task waits on another task while holding the gate: source passes
and group-local patch loops use the synchronous scheduler inside their own
task.
"""

from __future__ import annotations

import logging
import math
import operator
import os
import threading
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import dask
import dask.array as da
import numpy as np
import torch

from panseg.core import streaming as _streaming_core
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    _source_dropped_chunk_spans,
)
from panseg.core.streaming import (
    DEVICE_BUDGET_ENV_VAR,
    DeviceWorkingSet,
    StreamingUnsupportedError,
    WorkingSet,
    _mark_streaming_unet_output,
    check_device_working_set,
    check_working_set,
    device_memory_budget,
    execution_mode,
    host_memory_budget,
    is_streaming,
    is_streaming_unet_output,
)
from panseg.core.timepoint_executor import BoundedTimepointExecutor
from panseg.functionals.dataprocessing.dataprocessing import (
    fix_layout,
    fix_layout_to_CZYX,
    fix_layout_to_ZYX,
)
from panseg.functionals.precision import AmpSetting, amp_context, validate_amp
from panseg.functionals.prediction.prediction import (
    NativeUNetPlan,
    create_native_unet_from_metadata,
    create_native_unet_model_from_metadata,
    load_native_unet_metadata,
    load_native_unet_weights,
    load_native_unet_weights_from_metadata,
    resolve_native_unet_plan,
    resolve_native_unet_plan_from_metadata,
)
from panseg.functionals.prediction.utils.array_predictor import (
    finalize_patch_predictions,
    resolve_output_activation,
    run_model_forward,
)
from panseg.functionals.prediction.utils.size_finder import (
    channels_last_3d_enabled,
    is_oom_error,
)
from panseg.functionals.prediction.utils.slice_builder import patch_starts
from panseg.functionals.training.augs import Standardize, ToTensor
from panseg.functionals.transfer import to_device
from panseg.io.voxelsize import VoxelSize

logger = logging.getLogger(__name__)

TASK_NAME = "unet_prediction_task"
# Runtime-only identity provenance for lazy streaming U-Net outputs is owned by
# panseg.core.streaming (is_streaming_unet_output).  Streaming GASP uses the
# predicate to stage the bounded recomputable prediction into a private
# seekable boundary source once during solve instead of rejecting the
# reference workflow or recomputing upstream work for every plane read.
SUPPORTED_LAYOUTS = frozenset(
    {"YX", "ZYX", "CYX", "CZYX", "TYX", "TZYX", "TCYX", "TCZYX"}
)

# An output group spans at most this many patch-shaped output blocks per axis.
# The group is the bounded unit that owns patch results: growing the input
# adds groups, never a larger group, and boundary patches are recomputed
# between separate groups instead of being handed through the Dask scheduler.
OUTPUT_GROUP_BLOCKS = (1, 3, 3)

# Conservative multiplier from input/output tensor footprint to total
# accelerator working set per patch. A U-Net forward also holds feature
# activations, convolution workspace and the model's parameter buffers; those
# are not captured by the input/output tensors alone. The factor is
# uncalibrated per architecture, so it stays conservative and is paired with
# the device-budget safety fraction in panseg.core.streaming.
DEVICE_WORKING_SET_ACTIVATION_FACTOR = 4

# Conservative cap on an explicitly calibrated patch batch. A batch is only an
# execution grouping; the spatial plan never changes and retries halve it.
# Kept small until per-architecture device footprints are calibrated.
MAX_STREAMING_BATCH_SIZE = 4

# Automatic CUDA free-memory budgets start at batch 1 until a setup is
# calibrated with an explicit device budget (argument or environment override).
UNCALIBRATED_CUDA_MAX_BATCH_SIZE = 1

# Metadata-only refusal wrapper for malformed/unsupported metadata, geometry
# and plan validation. StreamingUnsupportedError raised by our own validators
# is preserved unchanged.
_REFUSAL_ERRORS = (NotImplementedError, ValueError, KeyError, TypeError)


@contextmanager
def _streaming_refusal_context(
    task_name: str,
    context: str,
    *,
    extra_errors: tuple[type[BaseException], ...] = (),
) -> Iterator[None]:
    try:
        yield
    except StreamingUnsupportedError:
        raise
    except _REFUSAL_ERRORS + extra_errors as error:
        reason = str(error) or type(error).__name__
        raise StreamingUnsupportedError(task_name, f"{context}: {reason}") from error


# Cross-run model-forward serialization. Within one run the working-unit gate
# already serializes all source/patch/output work; this lock additionally keeps
# independent runs from forwarding on the GPU concurrently.
_MODEL_FORWARD_LOCK = threading.Lock()


class _LazyVolume:
    """A lazy Dask volume read inside bounded tasks rather than as a dependency.

    Dask does not traverse this wrapper when building a delayed task, so the
    task reads only its bounded slice inside the shared gate instead of the
    scheduler materializing the slice (or the whole volume) before the task's
    budget check and concurrency bound run. A plain class (not a dataclass)
    keeps Dask's collection traversal from descending into attributes.
    """

    def __init__(self, array: Any):
        self.array = array

    def __dask_tokenize__(self):
        return ("panseg-lazy-volume", self.array.name)


class _WorkingUnitGate:
    """Serialize all host-memory working-unit work for one streaming run.

    The admission estimate covers one working unit. Every task body that reads
    source chunks, holds patch tensors or allocates output accumulators enters
    this gate; its per-task budget check runs before the read/allocation inside
    the gate, so a budget lowered after dispatch refuses before pixels are read.
    One gate is shared by every timepoint of a streaming time series so parallel
    frame work cannot exceed the run's bounded working unit.
    """

    def __init__(
        self,
        working_set: WorkingSet,
        task_name: str,
        streaming_enabled: bool,
    ):
        self.working_set = working_set
        self.task_name = task_name
        self.streaming_enabled = streaming_enabled
        self._lock = threading.Lock()

    def __dask_tokenize__(self):
        return ("panseg-working-unit-gate", id(self))

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @contextmanager
    def hold(self, context: str) -> Iterator[None]:
        with self._lock:
            if self.streaming_enabled:
                with execution_mode(True):
                    check_working_set(
                        self.task_name,
                        self.working_set,
                        context=context,
                    )
            yield


class _ProgressCoordinator:
    """Thread-safe progress reporting for completed lazy output groups.

    Graph construction never reports progress. A distinct group increments
    progress only once after its complete bounded result has been produced, so
    failed retry attempts, unpublished partial work and Dask recomputation of an
    already completed group never count. In time-series mode a frame's progress
    ticks once when all of its distinct output groups completed; in single-frame
    mode each distinct completed output group ticks once.
    """

    def __init__(
        self,
        tracker,
        *,
        mode: str,
        groups_per_frame: int,
        frame_count: int,
    ):
        if mode not in ("groups", "timepoints"):
            raise ValueError(f"unknown progress mode {mode!r}")
        self.tracker = tracker
        self.mode = mode
        self.groups_per_frame = int(groups_per_frame)
        self.frame_count = int(frame_count)
        self._lock = threading.Lock()
        self._completed: list[set[object]] = [set() for _ in range(self.frame_count)]

    def __dask_tokenize__(self):
        return ("panseg-progress", id(self))

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def configure_total(self) -> None:
        if self.tracker is None:
            return
        self.tracker.total = (
            self.frame_count if self.mode == "timepoints" else self.groups_per_frame
        )

    def group_completed(self, frame_index: int, group_id: object) -> None:
        if self.tracker is None:
            return
        index = int(frame_index)
        with self._lock:
            completed = self._completed[index]
            if group_id in completed:
                return
            completed.add(group_id)
            if self.mode == "groups":
                if len(completed) <= self.groups_per_frame:
                    self.tracker.progress += 1
                return
            if len(completed) == self.groups_per_frame:
                self.tracker.progress += 1


class _RetryableDeviceLimit(RuntimeError):
    """Internal signal that a batch was too large for the device budget."""

    def __init__(self, refusal: StreamingUnsupportedError, batch_size: int):
        super().__init__(refusal.reason)
        self.refusal = refusal
        self.batch_size = batch_size


class _RetryableDeviceOOM(RuntimeError):
    """Internal signal that a batch forward failed with a device OOM."""

    def __init__(self, error: RuntimeError, batch_size: int):
        super().__init__(str(error))
        self.error = error
        self.batch_size = batch_size


def _source_chunk_metadata(
    raw: Any, layout: str, plan: NativeUNetPlan
) -> tuple[int, int]:
    """Metadata-only maximum source chunk footprint and dtype size.

    Dask slicing materializes whole intersecting source chunks, so the working
    unit must include one maximal chunk even when a patch window is small.
    ``chunks`` are normalized to the input layout by singleton axis changes
    and never reordered, so the maximum chunk voxel count is the product of
    the largest chunk along each axis. NumPy inputs use the same bounded chunk
    shape that execution assigns them. No pixels are read.
    """
    if isinstance(raw, da.Array):
        if raw.ndim == 0:
            return 1, int(np.dtype(raw.dtype).itemsize)
        max_voxels = math.prod(
            max(axis_chunks) for axis_chunks in raw.chunks if len(axis_chunks)
        )
        for dropped_span in _source_dropped_chunk_spans(raw):
            if dropped_span > 0:
                max_voxels *= dropped_span
        return max_voxels, int(np.dtype(raw.dtype).itemsize)
    shape = tuple(int(extent) for extent in raw.shape)
    chunks = _numpy_input_chunks(layout, shape, plan.patch)
    return math.prod(chunks), int(np.dtype(raw.dtype).itemsize)


def unet_streaming_working_set(
    plan: NativeUNetPlan,
    *,
    source_chunk: tuple[int, int] | None = None,
    batch_size: int = 1,
) -> WorkingSet:
    """Host working unit of one streaming patch batch and its output group.

    Depends only on the resolved spatial plan and the source chunk metadata,
    never on the input extent, so growing the image adds output groups but not
    a larger working unit.

    ``source_chunk`` is ``(max_chunk_voxels, source_dtype_bytes)`` from
    metadata; when omitted, a patch-shaped float32 chunk is assumed. The
    estimated source staging includes whole-source-chunk selection plus the
    float64 Welford conversion and arithmetic temporaries in the statistics
    pass. ``batch_size`` only adds the host staging buffers for the active patch
    batch; it never changes the fixed spatial plan.
    """
    if int(batch_size) < 1:
        raise ValueError("batch_size must be at least 1")
    batch_size = int(batch_size)
    patch_voxels = math.prod(plan.patch)
    model_input = tuple(p + 2 * h for p, h in zip(plan.patch, plan.patch_halo))
    model_input_voxels = math.prod(model_input)
    halo_voxels = max(0, model_input_voxels - patch_voxels)
    input_bytes = plan.in_channels * 4  # float32 input patch

    if source_chunk is None:
        source_chunk_voxels = patch_voxels * max(1, plan.in_channels)
        source_dtype_bytes = 4
    else:
        source_chunk_voxels, source_dtype_bytes = source_chunk
    if source_chunk_voxels < 0 or source_dtype_bytes < 0:
        raise ValueError("source chunk metadata must be non-negative")

    # Output groups span OUTPUT_GROUP_BLOCKS patch-shaped blocks per axis.
    # Bound the native patches that can intersect one group: regular starts
    # are at most `stride` apart, plus at most one flush-to-edge start.
    group_shape = tuple(
        patch_len * factor for patch_len, factor in zip(plan.patch, OUTPUT_GROUP_BLOCKS)
    )
    group_voxels = math.prod(group_shape)
    max_patches = 1
    for group_len, patch_len, stride in zip(group_shape, plan.patch, plan.stride):
        span = max(group_len + patch_len - 2, 0)
        max_patches *= span // max(int(stride), 1) + 2

    patch_result_bytes = patch_voxels * plan.out_channels * 4
    group_accumulator_bytes = group_voxels * plan.out_channels * 4
    group_count_bytes = group_voxels * 1  # uint8 visit counts
    group_output_bytes = group_voxels * plan.out_channels * 4

    # One whole source chunk materialized in its source dtype plus the
    # float32 normalized copy; the statistics pass additionally holds a
    # float64 conversion and two float64 arithmetic temporaries for that chunk.
    source_chunk_bytes = source_chunk_voxels * (source_dtype_bytes + 4)
    stats_chunk_scratch = source_chunk_voxels * 8 * 3

    # Host staging for a patch batch: each patch in the batch is held once as
    # its standardized per-patch tensor and once more in the stacked batch
    # tensor until the stack list is released (two model-input buffers per
    # patch), plus its finalized result buffer. For a single-patch batch this
    # keeps the established two-buffer task scratch accounting.
    batch_input_staging = batch_size * 2 * model_input_voxels * input_bytes
    extra_batch_results = (batch_size - 1) * patch_result_bytes

    return WorkingSet(
        unit_name="one U-Net patch batch and output group",
        # source patch slice plus halo, plus one whole materialized source
        # chunk when the source is chunked more coarsely than the patch
        decoded_input=patch_voxels * input_bytes + source_chunk_bytes,
        halos=halo_voxels * input_bytes,
        task_scratch=(batch_input_staging + stats_chunk_scratch),
        # group-local sums/counts/output and the bounded contributor patch
        # results cached by one output group task
        output_buffers=(
            group_accumulator_bytes
            + group_count_bytes
            + group_output_bytes
            + max_patches * patch_result_bytes
            + extra_batch_results
        ),
    )


def _device_batch_working_set(
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    in_channels: int,
    out_channels: int,
    *,
    device: str,
    batch_size: int,
) -> DeviceWorkingSet:
    if int(batch_size) < 1:
        raise ValueError("batch_size must be at least 1")
    batch_size = int(batch_size)
    model_input = tuple(p + 2 * h for p, h in zip(patch_shape, halo_shape))
    model_input_voxels = math.prod(model_input)
    # Conservative device working unit per patch forward batch: the input
    # tensor, its standardized copy, and the raw/activated output tensors,
    # scaled by DEVICE_WORKING_SET_ACTIVATION_FACTOR for U-Net feature
    # activations, convolution workspace and model parameter buffers.
    tensor_bytes = model_input_voxels * (in_channels + out_channels) * 4 * 2
    per_patch_bytes = tensor_bytes * DEVICE_WORKING_SET_ACTIVATION_FACTOR
    return DeviceWorkingSet(
        device=str(device),
        bytes=batch_size * per_patch_bytes,
        unit_name=f"one U-Net patch batch of {batch_size}",
    )


def unet_streaming_device_working_set(
    plan: NativeUNetPlan,
    *,
    device: str = "cpu",
    batch_size: int = 1,
) -> DeviceWorkingSet:
    """Accelerator working unit for one patch forward batch.

    Kept separate from :func:`unet_streaming_working_set` (host memory) and
    checked through the shared :func:`check_device_working_set`.
    """
    return _device_batch_working_set(
        plan.patch,
        plan.patch_halo,
        plan.in_channels,
        plan.out_channels,
        device=device,
        batch_size=batch_size,
    )


def _layout_value(layout: Any) -> str:
    return str(getattr(layout, "value", layout))


def _validate_layout_value(layout: str, *, is_timeseries: bool = False) -> None:
    del is_timeseries
    if layout not in SUPPORTED_LAYOUTS:
        raise StreamingUnsupportedError(
            TASK_NAME,
            f"unsupported image layout {layout!r}; supported streaming "
            f"layouts are: {', '.join(sorted(SUPPORTED_LAYOUTS))}",
        )


def _frame_layout_and_shape(
    layout: str, shape: tuple[int, ...]
) -> tuple[str, tuple[int, ...]]:
    """Project a supported layout and shape onto one spatial frame."""
    if "T" not in layout:
        return layout, tuple(shape)
    if len(shape) != len(layout):
        raise StreamingUnsupportedError(
            TASK_NAME,
            f"image shape {tuple(shape)} does not match layout {layout!r}",
        )
    time_axis = layout.index("T")
    frame_layout = layout.replace("T", "")
    frame_shape = tuple(shape[:time_axis]) + tuple(shape[time_axis + 1 :])
    return frame_layout, frame_shape


def _check_layout(image) -> str:
    layout = _layout_value(getattr(image, "image_layout", None))
    _validate_layout_value(
        layout, is_timeseries=bool(getattr(image, "is_timeseries", False))
    )
    return layout


def _validate_channels(layout: str, shape: tuple[int, ...], in_channels: int) -> None:
    channel_axis = layout.find("C")
    n_channels = int(shape[channel_axis]) if channel_axis >= 0 else 1
    if in_channels > 1:
        if channel_axis < 0 or n_channels != in_channels:
            raise StreamingUnsupportedError(
                TASK_NAME,
                f"unsupported input layout/channels {layout!r} "
                f"({n_channels} channel(s)); the streaming model expects "
                f"{in_channels} input channels",
            )
    elif n_channels != 1:
        raise StreamingUnsupportedError(
            TASK_NAME,
            f"unsupported input layout/channels {layout!r} "
            f"({n_channels} channels); the streaming model expects a "
            "single-channel spatial input",
        )


def _validate_patch_parameters(patch: Any, patch_halo: Any) -> None:
    for name, value, minimum in (
        ("patch", patch, 1),
        ("patch_halo", patch_halo, 0),
    ):
        if value is None:
            continue
        try:
            values = tuple(int(part) for part in value)
        except (TypeError, ValueError) as error:
            raise StreamingUnsupportedError(
                TASK_NAME, f"{name} must be a 3-tuple of integers >= {minimum}"
            ) from error
        if len(values) != 3 or any(part < minimum for part in values):
            raise StreamingUnsupportedError(
                TASK_NAME, f"{name} must be a 3-tuple of integers >= {minimum}"
            )


def _is_cuda_device(device: str) -> bool:
    try:
        return torch.device(str(device)).type == "cuda"
    except (RuntimeError, TypeError, ValueError):
        return False


def _device_budget_is_calibrated(explicit: int | None) -> bool:
    """True when an explicit argument or env override supplied the budget.

    An automatic CUDA budget is derived from transient free memory and is not
    a per-model calibration, so batching stays conservative for it.
    """
    if explicit is not None:
        return True
    override = os.environ.get(DEVICE_BUDGET_ENV_VAR)
    return override is not None and override.strip() != ""


def _initial_batch_size(
    plan: NativeUNetPlan,
    *,
    single_batch_mode: bool,
    device: str,
    device_budget: int | None,
    calibrated_budget: bool = False,
    max_batches: int | None = None,
) -> int:
    """Choose the initial patch batch size without changing the spatial plan.

    ``single_batch_mode`` keeps the historical batch size of one. Otherwise a
    known calibrated accelerator budget bounds the initial batch; on CPU
    without an injected device budget (or when no budget is known) the safe
    default is still one, matching the eager CPU batch size. Automatic CUDA
    free-memory budgets stay at batch 1 until calibrated, while the explicitly
    calibrated cap remains conservative (``MAX_STREAMING_BATCH_SIZE``).
    """
    if single_batch_mode or device_budget is None:
        return 1
    per_patch = unet_streaming_device_working_set(
        plan, device=device, batch_size=1
    ).bytes
    if per_patch <= 0:
        return 1
    batch_size = max(1, device_budget // per_patch)
    cap = MAX_STREAMING_BATCH_SIZE
    if _is_cuda_device(device) and not calibrated_budget:
        cap = min(cap, UNCALIBRATED_CUDA_MAX_BATCH_SIZE)
    batch_size = min(batch_size, cap)
    if max_batches is not None:
        batch_size = min(batch_size, max(1, int(max_batches)))
    return max(1, batch_size)


def _host_batch_limit(
    plan: NativeUNetPlan,
    source_chunk: tuple[int, int],
    *,
    upper: int,
    task_name: str,
) -> int:
    """Largest batch whose host working unit fits the current host budget.

    Host admission is established against the minimum (batch 1) working unit;
    this derives the largest active batch up to the device limit that also
    fits the same host budget. The working-set total is monotonic in batch
    size, so stopping at the first over-budget batch is exact.
    """
    if not is_streaming():
        return upper
    try:
        budget = host_memory_budget()
    except ValueError as error:
        raise StreamingUnsupportedError(
            task_name, f"host budget validation failed: {error}"
        ) from error
    fit = 0
    for candidate in range(1, max(1, int(upper)) + 1):
        working_set = unet_streaming_working_set(
            plan, source_chunk=source_chunk, batch_size=candidate
        )
        if working_set.total_bytes <= budget:
            fit = candidate
        else:
            break
    return max(1, fit)


_CORE_CHECK_DEVICE_WORKING_SET = check_device_working_set
_CORE_DEVICE_MEMORY_BUDGET = device_memory_budget


def _current_device_budget(device: str) -> int | None:
    resolver = globals()["device_memory_budget"]
    if resolver is _CORE_DEVICE_MEMORY_BUDGET:
        resolver = _streaming_core.device_memory_budget
    return resolver(device)


def _device_admission(
    task_name: str, working_set: DeviceWorkingSet, *, budget_bytes: int | None
) -> None:
    checker = globals()["check_device_working_set"]
    if checker is _CORE_CHECK_DEVICE_WORKING_SET:
        checker = _streaming_core.check_device_working_set
    checker(task_name, working_set, budget_bytes=budget_bytes)


def _check_device_minimum(
    task_name: str,
    plan: NativeUNetPlan,
    *,
    device: str,
    device_budget_bytes: int | None,
) -> None:
    _device_admission(
        task_name,
        unet_streaming_device_working_set(plan, device=device, batch_size=1),
        budget_bytes=device_budget_bytes,
    )


def _resolve_device_budget(device: str, explicit: int | None = None) -> int | None:
    if explicit is not None:
        if isinstance(explicit, bool):
            raise ValueError("device_budget_bytes must be a non-negative integer")
        try:
            value = operator.index(explicit)
        except TypeError as error:
            raise ValueError(
                "device_budget_bytes must be a non-negative integer"
            ) from error
        if value < 0:
            raise ValueError("device_budget_bytes must be a non-negative integer")
        return int(value)
    return _current_device_budget(device)


def _resolve_task_device_budget(
    task_name: str, device: str, explicit: int | None
) -> int | None:
    """Resolve a device budget at execution/admission as a structured refusal.

    An explicit argument always wins over the environment; a malformed
    environment override becomes a structured streaming refusal instead of a
    raw ``ValueError`` leaking out of a Dask task.
    """
    try:
        return _resolve_device_budget(device, explicit)
    except ValueError as error:
        raise StreamingUnsupportedError(
            task_name, f"device budget validation failed: {error}"
        ) from error


def check_unet_prediction_streaming(kwargs: Mapping[str, Any]) -> WorkingSet | None:
    """Metadata-only streaming capability check for `unet_prediction_task`.

    Validates layout, patch/halo parameters, model config/channel metadata and
    returns a working-unit estimate when the plan (including CPU auto-patch) can
    be resolved from metadata alone. It never instantiates a model, allocates
    parameters, downloads weights or config files, or probes a device. When
    metadata or an exact plan is unavailable without those operations, it
    returns None and execution rechecks the working unit before constructing
    the model or loading weights (apart from a non-CPU auto-patch probe, which
    inherently requires an architecture and is documented on the execution
    helper). Accelerator admission is checked independently of host memory
    using :func:`check_device_working_set`.
    """
    image = kwargs.get("image")
    if image is None:
        raise StreamingUnsupportedError(TASK_NAME, "missing image input")
    layout = _check_layout(image)
    patch = kwargs.get("patch")
    patch_halo = kwargs.get("patch_halo")
    _validate_patch_parameters(patch, patch_halo)
    amp = validate_amp(kwargs.get("amp", "auto"))

    with _streaming_refusal_context(
        TASK_NAME, "unet_prediction_task streaming metadata/plan validation"
    ):
        metadata = load_native_unet_metadata(
            model_name=kwargs.get("model_name"),
            model_id=kwargs.get("model_id"),
            model_update=bool(kwargs.get("model_update", False)),
            config_path=kwargs.get("config_path"),
            model_weights_path=kwargs.get("model_weights_path"),
            allow_metadata_fetch=False,
        )
        if metadata is None:
            return None
        shape = tuple(int(extent) for extent in image.shape)
        _validate_channels(layout, shape, int(metadata.model_config["in_channels"]))
        frame_layout, frame_shape = _frame_layout_and_shape(layout, shape)
        device = kwargs.get("device", "cuda")
        plan = resolve_native_unet_plan_from_metadata(
            metadata,
            frame_shape,
            frame_layout,
            patch=patch,
            patch_halo=patch_halo,
            device=device,
            amp=amp,
            channels_last_3d=bool(kwargs.get("channels_last_3d", False)),
            log_plan=False,
        )
        if plan is None:
            return None
        source_chunk = _source_chunk_metadata(image.lazy_data, layout, plan)
        device_budget = _resolve_device_budget(
            device, kwargs.get("device_budget_bytes")
        )
        _check_device_minimum(
            TASK_NAME, plan, device=device, device_budget_bytes=device_budget
        )
        # Host dispatch admission is against the minimum batch working unit;
        # the active batch is derived from both host and device limits at
        # execution, so a larger device batch never inflates host admission.
        return unet_streaming_working_set(plan, source_chunk=source_chunk, batch_size=1)


def _reflect_indices(coords: np.ndarray, length: int) -> np.ndarray:
    """Map coordinates through NumPy's ``mode='reflect'`` (no edge repeat)."""
    coords = np.asarray(coords, dtype=np.int64)
    if length <= 1:
        return np.zeros_like(coords, dtype=np.int64)
    period = 2 * (length - 1)
    folded = np.mod(coords, period)
    return np.where(folded < length, folded, period - folded).astype(np.int64)


def _raw_patch_indices(
    start: int,
    patch_len: int,
    halo: int,
    domain_len: int,
    raw_len: int,
) -> np.ndarray:
    """Original-input indices for a patch window with two-stage reflection.

    Eager prediction first reflects the high end of the input up to the aligned
    domain, then mirror-pads the halo around that domain. Composing the two
    reflections gives the exact original index for every padded coordinate.
    """
    padded = np.arange(start - halo, start + patch_len + halo, dtype=np.int64)
    domain_coords = _reflect_indices(padded, domain_len)
    return _reflect_indices(domain_coords, raw_len)


def _axis_source_bounds(
    start: int,
    patch_len: int,
    halo: int,
    domain_len: int,
    raw_len: int,
) -> tuple[int, int]:
    indices = _raw_patch_indices(start, patch_len, halo, domain_len, raw_len)
    return int(indices.min()), int(indices.max()) + 1


def _source_bounds(
    patch_start: tuple[int, int, int], plan: NativeUNetPlan
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    z, y, x = (
        _axis_source_bounds(start, patch_len, halo, domain_len, raw_len)
        for start, patch_len, halo, domain_len, raw_len in zip(
            patch_start,
            plan.patch,
            plan.patch_halo,
            plan.domain_shape,
            plan.raw_shape,
        )
    )
    return z, y, x


def _numpy_input_chunks(
    layout: str, shape: tuple[int, ...], patch: tuple[int, int, int]
) -> tuple[int, ...]:
    """Bounded chunks for an eager NumPy input converted to a lazy source."""
    chunks = []
    for axis, extent in zip(layout, shape):
        if axis == "Z":
            chunk = patch[0]
        elif axis == "Y":
            chunk = patch[1]
        elif axis == "X":
            chunk = patch[2]
        elif axis == "T":
            # One timepoint per bounded source tile: timepoints are streamed
            # independently and a full-T chunk must never be materialized.
            chunk = 1
        else:
            chunk = extent
        chunks.append(max(1, min(int(extent), int(chunk))))
    return tuple(chunks)


def _stats_body(source: _LazyVolume) -> tuple[np.float32, np.float32]:
    """Bounded, sequential global mean/std pass over the unpadded input.

    Runs inside the working-unit gate; computes one source block at a time with
    the synchronous scheduler so no concurrent source chunks are materialized.
    Uses a float64 Welford merge and returns float32 scalars matching the eager
    float32 input statistics.
    """
    count = 0
    mean = 0.0
    m2 = 0.0
    for block in source.array.to_delayed().ravel():
        values = np.asarray(block.compute(scheduler="single-threaded"))
        block_count = int(values.size)
        if block_count == 0:
            continue
        block_values = np.asarray(values, dtype=np.float64)
        block_mean = float(block_values.mean())
        block_m2 = float(((block_values - block_mean) ** 2).sum())
        total = count + block_count
        delta = block_mean - mean
        mean += delta * block_count / total
        m2 += block_m2 + delta * delta * count * block_count / total
        count = total
    if count == 0:
        return np.float32(0.0), np.float32(0.0)
    return np.float32(mean), np.float32(np.sqrt(m2 / count))


def _stats_task(source: _LazyVolume, gate: _WorkingUnitGate):
    with gate.hold("before statistics source pass"):
        return _stats_body(source)


def _read_patch_array(
    source: _LazyVolume,
    patch_start: tuple[int, int, int],
    source_lo: tuple[int, int, int],
    spatial_bounds: tuple[tuple[int, int], ...],
    raw_shape: tuple[int, int, int],
    domain_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    multichannel_input: bool,
) -> np.ndarray:
    spatial_key = tuple(slice(lo, hi) for lo, hi in spatial_bounds)
    key = (slice(None),) + spatial_key if multichannel_input else spatial_key
    source_slice = np.asarray(
        source.array[key].compute(scheduler="single-threaded"),
        dtype=np.float32,
    )
    indices = [
        _raw_patch_indices(start, patch_len, halo, domain_len, raw_len) - lo
        for start, patch_len, halo, domain_len, raw_len, lo in zip(
            patch_start,
            patch_shape,
            halo_shape,
            domain_shape,
            raw_shape,
            source_lo,
        )
    ]
    ix = np.ix_(*indices)
    if multichannel_input:
        patch = source_slice[(slice(None),) + ix]
    else:
        patch = source_slice[ix]
    return np.asarray(patch, dtype=np.float32)


def _predict_patch_body(
    source: _LazyVolume,
    patch_start: tuple[int, int, int],
    source_lo: tuple[int, int, int],
    spatial_bounds: tuple[tuple[int, int], ...],
    raw_shape: tuple[int, int, int],
    domain_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    out_channels: int,
    multichannel_input: bool,
    model,
    activate,
    stats,
    device: str,
    amp: AmpSetting,
    model_is_2d: bool,
    channels_last_3d: bool,
) -> np.ndarray:
    patch = _read_patch_array(
        source,
        patch_start,
        source_lo,
        spatial_bounds,
        raw_shape,
        domain_shape,
        patch_shape,
        halo_shape,
        multichannel_input,
    )
    mean, std = stats
    standardized = Standardize(mean=mean, std=std)(patch)
    tensor = ToTensor(expand_dims=True)(standardized).unsqueeze(0)
    tensor = to_device(tensor, device)

    with _MODEL_FORWARD_LOCK, amp_context(amp, device), torch.no_grad():
        prediction = run_model_forward(
            model,
            tensor,
            model_is_2d=model_is_2d,
            channels_last_3d=channels_last_3d,
        )
        result = finalize_patch_predictions(prediction, halo_shape, activate)

    # Drop the batch axis and keep the configured output channels.
    return result[0][:out_channels]


def _predict_patch_batch_body(
    source: _LazyVolume,
    descriptors: list[
        tuple[
            tuple[int, int, int],
            tuple[int, int, int],
            tuple[tuple[int, int], ...],
            tuple[slice, ...],
            tuple[slice, ...],
        ]
    ],
    raw_shape: tuple[int, int, int],
    domain_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    out_channels: int,
    multichannel_input: bool,
    model,
    activate,
    stats,
    device: str,
    amp: AmpSetting,
    model_is_2d: bool,
    channels_last_3d: bool,
) -> list[np.ndarray]:
    """Run one bounded batch of patch forwards with all output channels."""
    mean, std = stats
    tensors = []
    for patch_start, source_lo, spatial_bounds, _dest, _patch in descriptors:
        patch = _read_patch_array(
            source,
            patch_start,
            source_lo,
            spatial_bounds,
            raw_shape,
            domain_shape,
            patch_shape,
            halo_shape,
            multichannel_input,
        )
        standardized = Standardize(mean=mean, std=std)(patch)
        tensors.append(ToTensor(expand_dims=True)(standardized))
    tensor = torch.stack(tensors, dim=0)
    del tensors
    tensor = to_device(tensor, device)

    with _MODEL_FORWARD_LOCK, amp_context(amp, device), torch.no_grad():
        prediction = run_model_forward(
            model,
            tensor,
            model_is_2d=model_is_2d,
            channels_last_3d=channels_last_3d,
        )
        batch_result = finalize_patch_predictions(prediction, halo_shape, activate)
        results = [
            np.ascontiguousarray(batch_result[index][:out_channels])
            for index in range(batch_result.shape[0])
        ]
    del tensor, prediction, batch_result
    return results


def _evaluate_output_block_body(
    block_shape: tuple[int, int, int],
    contributor_specs: list[tuple[tuple[slice, ...], tuple[slice, ...]]],
    patch_results: list[np.ndarray],
    out_channels: int,
) -> np.ndarray:
    """Reduce group-cached contributor patch results into one output group."""
    sums = np.zeros((out_channels, *block_shape), dtype=np.float32)
    counts = np.zeros(block_shape, dtype=np.uint8)
    for (dest_slices, patch_slices), patch_result in zip(
        contributor_specs, patch_results
    ):
        sums[(slice(None),) + dest_slices] += patch_result[
            (slice(None),) + patch_slices
        ]
        counts[dest_slices] += 1
    return sums / counts


def _check_device_batch(
    task_name: str,
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    in_channels: int,
    out_channels: int,
    device: str,
    batch_size: int,
    *,
    device_budget_bytes: int | None = None,
) -> None:
    """Check the active patch batch against the accelerator budget.

    ``device_budget_bytes`` is the explicit budget supplied to the run (or
    ``None`` to resolve the current environment/device budget). Passing it
    through from graph construction prevents the environment from overriding
    an explicit argument during execution/retry.

    A too-large batch raises the internal retryable signal so the caller can
    retry the same spatial plan with a smaller batch; the shared
    :func:`check_device_working_set` remains the source of the structured
    refusal when even batch size 1 cannot fit.
    """
    budget = _resolve_task_device_budget(task_name, device, device_budget_bytes)
    working_set = _device_batch_working_set(
        patch_shape,
        halo_shape,
        in_channels,
        out_channels,
        device=device,
        batch_size=batch_size,
    )
    try:
        _device_admission(task_name, working_set, budget_bytes=budget)
    except StreamingUnsupportedError as error:
        raise _RetryableDeviceLimit(error, batch_size) from error


def _evaluate_output_group_attempt(
    group_shape: tuple[int, int, int],
    patch_descriptors: list[
        tuple[
            tuple[int, int, int],
            tuple[int, int, int],
            tuple[tuple[int, int], ...],
            tuple[slice, ...],
            tuple[slice, ...],
        ]
    ],
    source: _LazyVolume,
    raw_shape: tuple[int, int, int],
    domain_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    in_channels: int,
    out_channels: int,
    multichannel_input: bool,
    model,
    activate,
    stats,
    device: str,
    amp: AmpSetting,
    model_is_2d: bool,
    channels_last_3d: bool,
    task_name: str,
    batch_size: int,
    *,
    device_budget_bytes: int | None = None,
) -> np.ndarray:
    contributor_specs: list[tuple[tuple[slice, ...], tuple[slice, ...]]] = []
    patch_results: list[np.ndarray] = []
    chunk = None
    batch_results = None
    result = None
    descriptor = None
    try:
        offset = 0
        while offset < len(patch_descriptors):
            chunk = patch_descriptors[offset : offset + batch_size]
            actual_batch = len(chunk)
            # Device admission happens before reads/allocations for this batch.
            _check_device_batch(
                task_name,
                patch_shape,
                halo_shape,
                in_channels,
                out_channels,
                device,
                actual_batch,
                device_budget_bytes=device_budget_bytes,
            )
            if actual_batch == 1:
                try:
                    batch_results = [
                        _predict_patch_body(
                            source,
                            chunk[0][0],
                            chunk[0][1],
                            chunk[0][2],
                            raw_shape,
                            domain_shape,
                            patch_shape,
                            halo_shape,
                            out_channels,
                            multichannel_input,
                            model,
                            activate,
                            stats,
                            device,
                            amp,
                            model_is_2d,
                            channels_last_3d,
                        )
                    ]
                except RuntimeError as error:
                    if not is_oom_error(error, device):
                        raise
                    raise _RetryableDeviceOOM(error, actual_batch) from error
            else:
                try:
                    batch_results = _predict_patch_batch_body(
                        source,
                        chunk,
                        raw_shape,
                        domain_shape,
                        patch_shape,
                        halo_shape,
                        out_channels,
                        multichannel_input,
                        model,
                        activate,
                        stats,
                        device,
                        amp,
                        model_is_2d,
                        channels_last_3d,
                    )
                except RuntimeError as error:
                    if not is_oom_error(error, device):
                        raise
                    raise _RetryableDeviceOOM(error, actual_batch) from error
            for descriptor, result in zip(chunk, batch_results):
                contributor_specs.append((descriptor[3], descriptor[4]))
                patch_results.append(result)
            batch_results = None
            offset += actual_batch
        return _evaluate_output_block_body(
            group_shape,
            contributor_specs,
            patch_results,
            out_channels,
        )
    finally:
        # Discard unfinished partial patch work before any retry can begin.
        patch_results.clear()
        contributor_specs.clear()
        chunk = None
        batch_results = None
        result = None
        descriptor = None


def _evaluate_output_group_body(
    group_shape: tuple[int, int, int],
    patch_descriptors: list[
        tuple[
            tuple[int, int, int],
            tuple[int, int, int],
            tuple[tuple[int, int], ...],
            tuple[slice, ...],
            tuple[slice, ...],
        ]
    ],
    source: _LazyVolume,
    raw_shape: tuple[int, int, int],
    domain_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    in_channels: int,
    out_channels: int,
    multichannel_input: bool,
    model,
    activate,
    stats,
    device: str,
    amp: AmpSetting,
    model_is_2d: bool,
    channels_last_3d: bool,
    task_name: str,
    batch_size: int,
    *,
    device_budget_bytes: int | None = None,
) -> np.ndarray:
    """Compute one bounded output group's own contributors and reduce them.

    Contributors are cached only for this group, so the number of live patch
    results is bounded by the group's estimated contributor count independent
    of the input extent. No patch result becomes a Dask task dependency.
    A batch-size retry keeps the same patch descriptors and spatial plan and
    discards all partial work from the failed attempt before retrying.
    """
    current_batch_size = max(1, int(batch_size))
    while True:
        try:
            return _evaluate_output_group_attempt(
                group_shape,
                patch_descriptors,
                source,
                raw_shape,
                domain_shape,
                patch_shape,
                halo_shape,
                in_channels,
                out_channels,
                multichannel_input,
                model,
                activate,
                stats,
                device,
                amp,
                model_is_2d,
                channels_last_3d,
                task_name,
                current_batch_size,
                device_budget_bytes=device_budget_bytes,
            )
        except _RetryableDeviceLimit as error:
            if current_batch_size <= 1 or error.batch_size <= 1:
                raise error.refusal from None
            smaller = max(1, current_batch_size // 2)
            logger.warning(
                "Streaming U-Net batch of %d does not fit the device budget "
                "for patch shape %s with halo %s; retrying the same spatial "
                "plan with batch size %d.",
                current_batch_size,
                patch_shape,
                halo_shape,
                smaller,
            )
            current_batch_size = smaller
        except _RetryableDeviceOOM as error:
            if current_batch_size <= 1 or error.batch_size <= 1:
                raise StreamingUnsupportedError(
                    task_name,
                    f"minimum supported working unit (batch size 1) does not "
                    f"fit on device {device!r} for patch shape {patch_shape} "
                    f"with halo {halo_shape}; the spatial plan is kept fixed "
                    "rather than changing patch geometry mid-run",
                ) from error.error
            smaller = max(1, current_batch_size // 2)
            logger.warning(
                "Streaming U-Net batch of %d ran out of memory on %r for "
                "patch shape %s with halo %s; retrying the same spatial plan "
                "with batch size %d.",
                current_batch_size,
                device,
                patch_shape,
                halo_shape,
                smaller,
            )
            current_batch_size = smaller


def _evaluate_output_group_task(
    group_shape: tuple[int, int, int],
    patch_descriptors: list[
        tuple[
            tuple[int, int, int],
            tuple[int, int, int],
            tuple[tuple[int, int], ...],
            tuple[slice, ...],
            tuple[slice, ...],
        ]
    ],
    source: _LazyVolume,
    raw_shape: tuple[int, int, int],
    domain_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    halo_shape: tuple[int, int, int],
    in_channels: int,
    out_channels: int,
    multichannel_input: bool,
    model,
    activate,
    stats,
    device: str,
    amp: AmpSetting,
    model_is_2d: bool,
    channels_last_3d: bool,
    task_name: str,
    batch_size: int,
    gate: _WorkingUnitGate,
    progress: _ProgressCoordinator | None,
    frame_index: int,
    group_id: object,
    device_budget_bytes: int | None = None,
) -> np.ndarray:
    with gate.hold("before output group allocation and patch computation"):
        result = _evaluate_output_group_body(
            group_shape,
            patch_descriptors,
            source,
            raw_shape,
            domain_shape,
            patch_shape,
            halo_shape,
            in_channels,
            out_channels,
            multichannel_input,
            model,
            activate,
            stats,
            device,
            amp,
            model_is_2d,
            channels_last_3d,
            task_name,
            batch_size,
            device_budget_bytes=device_budget_bytes,
        )
    if progress is not None:
        progress.group_completed(frame_index, group_id)
    return result


def _partition_axis(extent: int, block: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + block, extent)) for start in range(0, extent, max(1, block))
    ]


def _contributor_specs(
    patch_start: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    block_start: tuple[int, int, int],
    block_stop: tuple[int, int, int],
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    dest = []
    source = []
    for p0, psize, b0, b1 in zip(patch_start, patch_shape, block_start, block_stop):
        lo = max(p0, b0)
        hi = min(p0 + psize, b1)
        dest.append(slice(lo - b0, hi - b0))
        source.append(slice(lo - p0, hi - p0))
    return tuple(dest), tuple(source)


def _assemble_block_grid(blocks: list[list[list[da.Array]]]) -> da.Array:
    rows = [
        [da.concatenate(block_row, axis=3) for block_row in plane] for plane in blocks
    ]
    planes = [da.concatenate(row, axis=2) for row in rows]
    return da.concatenate(planes, axis=1)


def _output_group_partitions(plan: NativeUNetPlan) -> list[list[tuple[int, int]]]:
    group_tile = tuple(
        patch_len * factor for patch_len, factor in zip(plan.patch, OUTPUT_GROUP_BLOCKS)
    )
    return [
        _partition_axis(extent, tile)
        for extent, tile in zip(plan.raw_shape, group_tile)
    ]


def _group_patch_descriptors(
    plan: NativeUNetPlan,
    axis_starts: list[list[int]],
    bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> list[
    tuple[
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[tuple[int, int], ...],
        tuple[slice, ...],
        tuple[slice, ...],
    ]
]:
    (z0, z1), (y0, y1), (x0, x1) = bounds
    ranges = []
    for axis, ((g0, g1), patch_len) in enumerate(
        zip(((z0, z1), (y0, y1), (x0, x1)), plan.patch)
    ):
        relevant = axis_starts[axis]
        lo = bisect_right(relevant, g0 - patch_len)
        hi = bisect_left(relevant, g1)
        ranges.append(relevant[lo:hi])
    descriptors = []
    for pz in ranges[0]:
        for py in ranges[1]:
            for px in ranges[2]:
                start = (pz, py, px)
                if any(p0 >= extent for p0, extent in zip(start, plan.raw_shape)):
                    # A flush-tail patch lying wholly in the aligned domain
                    # padding never contributes to the cropped output.
                    continue
                stop = tuple(s + p for s, p in zip(start, plan.patch))
                if not all(
                    p0 < b1 and p1 > b0
                    for p0, p1, b0, b1 in zip(
                        start,
                        stop,
                        (z0, y0, x0),
                        (z1, y1, x1),
                    )
                ):
                    continue
                spatial_bounds = _source_bounds(start, plan)
                source_lo = (
                    spatial_bounds[0][0],
                    spatial_bounds[1][0],
                    spatial_bounds[2][0],
                )
                dest, patch_slices = _contributor_specs(
                    start,
                    plan.patch,
                    (z0, y0, x0),
                    (z1, y1, x1),
                )
                descriptors.append(
                    (start, source_lo, spatial_bounds, dest, patch_slices)
                )
    return descriptors


class _StreamingRun:
    """Shared model, gate, plan and budget state for one streaming run."""

    def __init__(
        self,
        *,
        plan: NativeUNetPlan,
        frame_layout: str,
        model,
        activate,
        device: str,
        amp: AmpSetting,
        channels_last: bool,
        working_set: WorkingSet,
        gate: _WorkingUnitGate,
        task_name: str,
        initial_batch_size: int,
        progress: _ProgressCoordinator,
        explicit_device_budget_bytes: int | None = None,
    ):
        self.plan = plan
        self.frame_layout = frame_layout
        self.model = model
        self.activate = activate
        self.device = device
        self.amp = amp
        self.channels_last = channels_last
        self.working_set = working_set
        self.gate = gate
        self.task_name = task_name
        self.initial_batch_size = initial_batch_size
        self.progress = progress
        self.explicit_device_budget_bytes = explicit_device_budget_bytes
        self.partitions = _output_group_partitions(plan)
        starts = patch_starts(plan.domain_shape, plan.patch, plan.stride)
        self.axis_starts = [
            sorted({start[axis] for start in starts}) for axis in range(3)
        ]


def _prepare_streaming_run(
    raw,
    layout: str,
    *,
    model_name: str | None,
    model_id: str | None,
    patch: tuple[int, int, int] | None,
    patch_halo: tuple[int, int, int] | None,
    single_batch_mode: bool,
    device: str,
    model_update: bool,
    config_path: Path | None,
    model_weights_path: Path | None,
    tracker,
    amp: AmpSetting,
    channels_last_3d: bool,
    task_name: str,
    progress_mode: str,
    frame_count: int,
    device_budget_bytes: int | None = None,
) -> _StreamingRun:
    """Validate, admit and prepare one shared streaming U-Net run.

    Host admission and accelerator admission run independently before any
    weights/model allocation (apart from the documented non-CPU auto-patch
    architecture probe) and before any input pixel read.
    """
    amp = validate_amp(amp)
    _validate_layout_value(layout)
    _validate_patch_parameters(patch, patch_halo)
    shape = tuple(int(extent) for extent in raw.shape)
    frame_layout, frame_shape = _frame_layout_and_shape(layout, shape)

    with _streaming_refusal_context(
        task_name, f"{task_name} streaming metadata/plan validation"
    ):
        metadata = load_native_unet_metadata(
            model_name=model_name,
            model_id=model_id,
            model_update=model_update,
            config_path=config_path,
            model_weights_path=model_weights_path,
            allow_metadata_fetch=True,
        )
        if metadata is None:  # allow_metadata_fetch=True resolves metadata or raises
            raise RuntimeError("native U-Net metadata could not be loaded")
        _validate_channels(layout, shape, int(metadata.model_config["in_channels"]))
        plan = resolve_native_unet_plan_from_metadata(
            metadata,
            frame_shape,
            frame_layout,
            patch=patch,
            patch_halo=patch_halo,
            device=device,
            amp=amp,
            channels_last_3d=channels_last_3d,
            log_plan=True,
        )

        model = None
        if plan is None:
            # Automatic patch on a non-CPU device needs the model's device probe;
            # build the architecture (still no weights download) and resolve once.
            model = create_native_unet_model_from_metadata(metadata)
            plan = resolve_native_unet_plan(
                frame_shape,
                frame_layout,
                model,
                metadata.model_config,
                patch=patch,
                patch_halo=patch_halo,
                device=device,
                amp=amp,
                channels_last_3d=channels_last_3d,
                log_plan=True,
            )
        source_chunk = _source_chunk_metadata(raw, layout, plan)
        device_budget = _resolve_device_budget(device, device_budget_bytes)
        _check_device_minimum(
            task_name, plan, device=device, device_budget_bytes=device_budget
        )
        # Host admission is against the minimum (batch 1) working unit; the
        # active batch is then the smaller of the device and host batch limits
        # so host staging can never silently exceed the host budget.
        minimum_working_set = unet_streaming_working_set(
            plan, source_chunk=source_chunk, batch_size=1
        )
        check_working_set(
            task_name,
            minimum_working_set,
            context="before streaming U-Net prediction graph/allocation",
        )
        device_batch_limit = _initial_batch_size(
            plan,
            single_batch_mode=single_batch_mode,
            device=device,
            device_budget=device_budget,
            calibrated_budget=_device_budget_is_calibrated(device_budget_bytes),
        )
        host_batch_limit = _host_batch_limit(
            plan,
            source_chunk,
            upper=device_batch_limit,
            task_name=task_name,
        )
        initial_batch_size = max(1, min(device_batch_limit, host_batch_limit))
        working_set = unet_streaming_working_set(
            plan, source_chunk=source_chunk, batch_size=initial_batch_size
        )
        if initial_batch_size > 1:
            check_working_set(
                task_name,
                working_set,
                context="active streaming patch batch",
            )

    with _streaming_refusal_context(
        task_name,
        f"{task_name} streaming model configuration validation",
        extra_errors=(AssertionError,),
    ):
        if model is None:
            model, weights_path = create_native_unet_from_metadata(metadata)
        else:
            weights_path = load_native_unet_weights_from_metadata(metadata, model)
    load_native_unet_weights(model, weights_path)
    activate = resolve_output_activation(model)
    model.eval()
    model = model.to(device)
    channels_last = channels_last_3d_enabled(model, device, channels_last_3d)
    if channels_last:
        model = model.to(memory_format=torch.channels_last_3d)

    streaming_enabled = is_streaming()
    gate = _WorkingUnitGate(working_set, task_name, streaming_enabled)
    partitions = _output_group_partitions(plan)
    groups_per_frame = math.prod(len(entries) for entries in partitions)
    progress = _ProgressCoordinator(
        tracker,
        mode=progress_mode,
        groups_per_frame=groups_per_frame,
        frame_count=frame_count,
    )
    progress.configure_total()
    return _StreamingRun(
        plan=plan,
        frame_layout=frame_layout,
        model=model,
        activate=activate,
        device=device,
        amp=amp,
        channels_last=channels_last,
        working_set=working_set,
        gate=gate,
        task_name=task_name,
        initial_batch_size=initial_batch_size,
        progress=progress,
        explicit_device_budget_bytes=device_budget_bytes,
    )


def _build_frame_graph(
    run: _StreamingRun,
    frame_raw,
    *,
    frame_index: int = 0,
) -> da.Array:
    plan = run.plan
    if isinstance(frame_raw, da.Array):
        raw_lazy = frame_raw
    else:
        raw_array = np.asarray(frame_raw)
        raw_lazy = da.from_array(
            raw_array,
            chunks=_numpy_input_chunks(run.frame_layout, raw_array.shape, plan.patch),
        )

    if plan.multichannel_input:
        layout_fixed = fix_layout_to_CZYX(raw_lazy, cast(Any, plan.input_layout))
    else:
        layout_fixed = fix_layout_to_ZYX(raw_lazy, cast(Any, plan.input_layout))
    raw_f32 = layout_fixed.astype(np.float32)
    source = _LazyVolume(raw_f32)

    # One pair of statistics per selected timepoint over its original unpadded
    # float32 input, including all input channels; the shared gate runs the
    # source chunks one at a time and the small scalars are reused across this
    # frame's patch tasks only.
    stats = dask.delayed(_stats_task, pure=False)(source, run.gate)

    block_grid: list[list[list[da.Array]]] = []
    for iz, (z0, z1) in enumerate(run.partitions[0]):
        plane: list[list[da.Array]] = []
        for iy, (y0, y1) in enumerate(run.partitions[1]):
            row: list[da.Array] = []
            for ix, (x0, x1) in enumerate(run.partitions[2]):
                group_shape = (z1 - z0, y1 - y0, x1 - x0)
                descriptors = _group_patch_descriptors(
                    plan,
                    run.axis_starts,
                    ((z0, z1), (y0, y1), (x0, x1)),
                )
                if not descriptors:
                    raise RuntimeError(
                        "streaming U-Net output group has no contributing patch"
                    )
                blocked = dask.delayed(_evaluate_output_group_task, pure=False)(
                    group_shape,
                    descriptors,
                    source,
                    plan.raw_shape,
                    plan.domain_shape,
                    plan.patch,
                    plan.patch_halo,
                    plan.in_channels,
                    plan.out_channels,
                    plan.multichannel_input,
                    run.model,
                    run.activate,
                    stats,
                    run.device,
                    run.amp,
                    plan.model_is_2d,
                    run.channels_last,
                    run.task_name,
                    run.initial_batch_size,
                    run.gate,
                    run.progress,
                    frame_index,
                    (iz, iy, ix),
                    run.explicit_device_budget_bytes,
                )
                row.append(
                    da.from_delayed(
                        blocked,
                        shape=(plan.out_channels, *group_shape),
                        dtype=np.float32,
                    )
                )
            plane.append(row)
        block_grid.append(plane)

    return _assemble_block_grid(block_grid)


class _DirectInputImage(PanSegImage):
    """Exact-layout metadata view for direct raw-array time-series streaming.

    ``panseg.core.image.PanSegImage`` applies singleton-axis squeezing for
    convenience metadata handling, which would erase a singleton T, C or Z axis
    of a raw input layout. Direct streaming has only the raw array and layout,
    so this metadata-only view preserves the exact axes for executor planning
    and ``timepoint_view``; it never carries pixels outside its lazy array.
    """

    def _check_shape(self, data, properties):
        return data, properties

    def timepoint_view(self, t_index: int) -> "_DirectInputImage":
        if not self.is_timeseries:
            return self
        assert self.time_axis is not None, "No time axis known!"
        n_timepoints = self.shape[self.time_axis]
        if not -n_timepoints <= t_index < n_timepoints:
            raise IndexError(
                f"Timepoint index {t_index} is out of range for a timeseries "
                f"with {n_timepoints} timepoints"
            )
        if t_index < 0:
            t_index += n_timepoints
        key: list[slice | int] = [slice(None)] * self._data.ndim
        key[self.time_axis] = t_index
        sliced = self._data[tuple(key)]
        frame_layout = ImageLayout(self.image_layout.value.replace("T", ""))
        properties = ImageProperties(
            name=f"{self.name}_t{t_index}",
            semantic_type=self._properties.semantic_type,
            voxel_size=self._properties.voxel_size,
            image_layout=frame_layout,
            original_voxel_size=self._properties.original_voxel_size,
            source_file_name=self._properties.source_file_name,
            t_spacing=None,
            t_unit=self._properties.t_unit,
        )
        return _DirectInputImage(sliced, properties)


def unet_prediction_streaming(
    raw,
    input_layout: str,
    model_name: str | None,
    model_id: str | None,
    patch: tuple[int, int, int] | None = None,
    patch_halo: tuple[int, int, int] | None = None,
    single_batch_mode: bool = True,
    device: str = "cuda",
    model_update: bool = False,
    disable_tqdm: bool = False,
    config_path: Path | None = None,
    model_weights_path: Path | None = None,
    tracker=None,
    amp: AmpSetting = "auto",
    channels_last_3d: bool = False,
    task_name: str = TASK_NAME,
    device_budget_bytes: int | None = None,
) -> da.Array:
    """Lazy native U-Net prediction for one spatial frame or time series.

    For a single spatial frame returns a Dask array shaped ``(out_channels, Z,
    Y, X)`` (with singleton Z for 2D layouts), mirroring `unet_prediction` but
    without allocating a padded input volume or full-volume accumulators.
    For a layout carrying ``T`` returns a stacked Dask array shaped ``(T,
    out_channels, Z, Y, X)``; each timepoint has independent bounded-pass
    statistics and patch work, sharing one loaded model and one bounded
    working-unit gate. Direct ``T`` layouts route frame admission and lazy
    graph construction through :class:`BoundedTimepointExecutor` just like the
    time-series task path, using an exact-layout metadata view (no pixel reads
    and no singleton-axis squeezing).

    ``single_batch_mode`` and a known accelerator budget bound the active patch
    batch; a device-budget or GPU OOM retry keeps the fixed spatial plan and
    discards partial group work. Progress ticks only for completed output
    groups (or completed timepoints for the PanSegImage task path). The
    spatial plan, host minimum admission and active host/device batch limits
    are resolved before weights or input pixels are read.
    """
    del disable_tqdm  # accepted for eager API parity; streaming uses no tqdm
    layout = _layout_value(input_layout)
    _validate_layout_value(layout)
    _validate_patch_parameters(patch, patch_halo)
    shape = tuple(int(extent) for extent in raw.shape)
    is_series = "T" in layout
    frame_count = shape[layout.index("T")] if is_series else 1
    run = _prepare_streaming_run(
        raw,
        layout,
        model_name=model_name,
        model_id=model_id,
        patch=patch,
        patch_halo=patch_halo,
        single_batch_mode=single_batch_mode,
        device=device,
        model_update=model_update,
        config_path=config_path,
        model_weights_path=model_weights_path,
        tracker=tracker,
        amp=amp,
        channels_last_3d=channels_last_3d,
        task_name=task_name,
        progress_mode="timepoints" if is_series else "groups",
        frame_count=frame_count,
        device_budget_bytes=device_budget_bytes,
    )
    if not is_series:
        output = _build_frame_graph(run, raw)
        _mark_streaming_unet_output(output)
        return output

    raw_lazy = raw
    if not isinstance(raw_lazy, da.Array):
        raw_array = np.asarray(raw_lazy)
        raw_lazy = da.from_array(
            raw_array,
            chunks=_numpy_input_chunks(layout, raw_array.shape, run.plan.patch),
        )

    # A lightweight exact-layout metadata view exposes the lazy timepoint
    # slices to the shared bounded executor without allocating pixels or
    # squeezing singleton T/C/Z axes.
    input_image = _DirectInputImage(
        raw_lazy,
        ImageProperties(
            name="streaming_input",
            semantic_type=SemanticType.RAW,
            voxel_size=VoxelSize(),
            image_layout=ImageLayout(layout),
            original_voxel_size=VoxelSize(),
        ),
    )

    frame_graphs: list[da.Array] = []

    def _admit_frame(index: int, frame_kwargs: Mapping[str, Any]) -> None:
        frame_kwargs["_frame_index"] = index
        check_working_set(
            task_name,
            run.working_set,
            context=f"admitted timepoint {index} before frame graph/allocation",
        )
        device_budget = _resolve_task_device_budget(
            task_name, device, run.explicit_device_budget_bytes
        )
        _check_device_minimum(
            task_name,
            run.plan,
            device=device,
            device_budget_bytes=device_budget,
        )

    def _frame_fn(**frame_kwargs: Any) -> list[da.Array]:
        frame_image = frame_kwargs["image"]
        index = int(frame_kwargs.pop("_frame_index"))
        return [_build_frame_graph(run, frame_image.lazy_data, frame_index=index)]

    def _publish_frame(_index: int, result: list[da.Array]) -> None:
        frame_graphs.append(result[0])

    def _release_frame_result(result: Any) -> None:
        if isinstance(result, list):
            result.clear()

    executor = BoundedTimepointExecutor(
        task_name,
        max_in_flight=1,
        admission_check=_admit_frame,
        release=_release_frame_result,
    )
    plan_t = executor.plan({"image": input_image})
    if plan_t.n_timepoints != frame_count:
        raise RuntimeError("timepoint plan count changed unexpectedly")
    outcome = executor.run(_frame_fn, {"image": input_image}, publish=_publish_frame)
    if outcome.stopped_result is not None:
        raise RuntimeError("streaming U-Net direct execution returned a failure result")
    if len(frame_graphs) != frame_count:
        raise RuntimeError("streaming U-Net direct execution did not build all frames")
    output = da.stack(frame_graphs, axis=0)
    _mark_streaming_unet_output(output)
    return output


def unet_prediction_streaming_timeseries(
    image: PanSegImage,
    *,
    model_name: str | None,
    model_id: str | None,
    patch: tuple[int, int, int] | None = None,
    patch_halo: tuple[int, int, int] | None = None,
    single_batch_mode: bool = True,
    device: str = "cuda",
    model_update: bool = False,
    disable_tqdm: bool = False,
    config_path: Path | None = None,
    model_weights_path: Path | None = None,
    tracker=None,
    suffix: str = "_prediction",
    amp: AmpSetting = "auto",
    channels_last_3d: bool = False,
    task_name: str = TASK_NAME,
    device_budget_bytes: int | None = None,
) -> PanSegImage | list[PanSegImage]:
    """Lazy bounded native U-Net prediction over a PanSegImage time series.

    Each admitted timepoint is processed through :class:`BoundedTimepointExecutor`
    with its own bounded-pass statistics and bounded output groups, while all
    timepoints share one loaded model and one serialized working-unit gate.
    Completed frame results are absorbed into the shared lazy timepoint output
    accumulator and released before the next frame advances; the returned
    images are lazy time series sharing the input's selected T length, layout
    metadata, spacing and calibration. Like eager ``@timepoint_map``, a
    single-channel model collapses to one ``PanSegImage``; multiple output
    channels return a list in channel order.
    """
    del disable_tqdm
    layout = _check_layout(image)
    if "T" not in layout or not image.is_timeseries:
        raise StreamingUnsupportedError(
            task_name, "time series streaming requires an image layout with a T axis"
        )
    assert image.time_axis is not None, "No time axis known!"
    shape = tuple(int(extent) for extent in image.shape)
    frame_count = shape[image.time_axis]
    raw = image.lazy_data
    run = _prepare_streaming_run(
        raw,
        layout,
        model_name=model_name,
        model_id=model_id,
        patch=patch,
        patch_halo=patch_halo,
        single_batch_mode=single_batch_mode,
        device=device,
        model_update=model_update,
        config_path=config_path,
        model_weights_path=model_weights_path,
        tracker=tracker,
        amp=amp,
        channels_last_3d=channels_last_3d,
        task_name=task_name,
        progress_mode="timepoints",
        frame_count=frame_count,
        device_budget_bytes=device_budget_bytes,
    )

    def _admit_frame(index: int, frame_kwargs: Mapping[str, Any]) -> None:
        # Carry the frame index with the admitted frame explicitly; no id-keyed
        # side table can go stale when an admission fails or in-flight frames
        # overlap.
        frame_kwargs["_frame_index"] = index
        check_working_set(
            task_name,
            run.working_set,
            context=f"admitted timepoint {index} before frame graph/allocation",
        )
        device_budget = _resolve_task_device_budget(
            task_name, device, run.explicit_device_budget_bytes
        )
        _check_device_minimum(
            task_name,
            run.plan,
            device=device,
            device_budget_bytes=device_budget,
        )

    def _release_frame_result(result: Any) -> None:
        if isinstance(result, list):
            result.clear()

    executor = BoundedTimepointExecutor(
        task_name,
        max_in_flight=1,
        admission_check=_admit_frame,
        release=_release_frame_result,
    )
    plan_t = executor.plan({"image": image})
    if plan_t.n_timepoints != frame_count:
        raise RuntimeError("timepoint plan count changed unexpectedly")
    from panseg.tasks.workflow_handler import _StreamingTimepointOutputAccumulator

    accumulator = _StreamingTimepointOutputAccumulator(
        task_name, {"image": image}, plan_t.shared_t_spacing
    )

    def _frame_fn(**frame_kwargs: Any) -> list[PanSegImage]:
        frame_image = frame_kwargs["image"]
        index = int(frame_kwargs.pop("_frame_index"))
        pmaps = _build_frame_graph(
            run,
            frame_image.lazy_data,
            frame_index=index,
        )
        outputs = []
        for channel_index in range(pmaps.shape[0]):
            pmap = pmaps[channel_index]
            pmap = fix_layout(
                pmap,
                input_layout=ImageLayout.ZYX.value,
                output_layout=frame_image.image_layout.value,
            )
            outputs.append(
                frame_image.derive_new(
                    pmap,
                    name=f"{frame_image.name}_{suffix}_{channel_index}",
                    semantic_type=SemanticType.PREDICTION,
                    image_layout=frame_image.image_layout,
                )
            )
        return outputs

    outcome = executor.run(
        _frame_fn,
        {"image": image},
        publish=accumulator.add,
    )
    if outcome.stopped_result is not None:
        return outcome.stopped_result  # type: ignore[return-value]
    result = accumulator.finish()
    if result is None:
        raise RuntimeError("streaming U-Net time series produced no output")
    outputs = result if isinstance(result, (list, tuple)) else [result]
    for output_image in outputs:
        _mark_streaming_unet_output(output_image.lazy_data)
    return result


__all__ = [
    "SUPPORTED_LAYOUTS",
    "TASK_NAME",
    "check_unet_prediction_streaming",
    "is_streaming_unet_output",
    "unet_prediction_streaming",
    "unet_prediction_streaming_timeseries",
    "unet_streaming_device_working_set",
    "unet_streaming_working_set",
]
