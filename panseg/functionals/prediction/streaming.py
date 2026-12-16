"""Lazy, bounded-memory native U-Net prediction for a single spatial frame.

The eager path stays in :mod:`panseg.functionals.prediction.prediction`. This
module shares its planner (:func:`resolve_native_unet_plan`), metadata-only
planner (:func:`resolve_native_unet_plan_from_metadata`), patch grid
(:func:`patch_starts`), input framing, output activation and halo/activation
post-processing, and replaces only the full-volume padding/statistics/output
accumulators with lazy bounded tasks:

* global mean/std are computed lazily in one gated sequential pass over the
  original unpadded float32 input (all input channels) and shared by every
  patch task;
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
source read + standardization + forward, and an output-group accumulation --
acquires one shared ``_WorkingUnitGate``. Admission accounts for one working
unit (including a coarse source chunk, its statistics temporary copies,
contributing patch results and one bounded output group) and the gate prevents
the Dask threaded scheduler from holding several working units at once. No task
waits on another task while holding the gate: source passes and group-local
patch loops use the synchronous scheduler inside their own task.
"""

from __future__ import annotations

import logging
import math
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

from panseg.core.image import _source_dropped_chunk_spans
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    check_working_set,
    execution_mode,
    is_streaming,
)
from panseg.functionals.dataprocessing.dataprocessing import (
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
from panseg.functionals.prediction.utils.size_finder import channels_last_3d_enabled
from panseg.functionals.prediction.utils.slice_builder import patch_starts
from panseg.functionals.training.augs import Standardize, ToTensor
from panseg.functionals.transfer import to_device

logger = logging.getLogger(__name__)

TASK_NAME = "unet_prediction_task"
SUPPORTED_LAYOUTS = frozenset({"YX", "ZYX", "CYX", "CZYX"})

# An output group spans at most this many patch-shaped output blocks per axis.
# The group is the bounded unit that owns patch results: growing the input
# adds groups, never a larger group, and boundary patches are recomputed
# between separate groups instead of being handed through the Dask scheduler.
OUTPUT_GROUP_BLOCKS = (1, 3, 3)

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
) -> WorkingSet:
    """Host working unit of one streaming patch and its bounded output group.

    Depends only on the resolved spatial plan and the source chunk metadata,
    never on the input extent, so growing the image adds output groups but not
    a larger working unit.

    ``source_chunk`` is ``(max_chunk_voxels, source_dtype_bytes)`` from
    metadata; when omitted, a patch-shaped float32 chunk is assumed. The
    estimated source staging includes whole-source-chunk selection plus the
    float64 Welford conversion and arithmetic temporaries in the statistics
    pass.
    """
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

    return WorkingSet(
        unit_name="one U-Net patch and output group",
        # source patch slice plus halo, plus one whole materialized source
        # chunk when the source is chunked more coarsely than the patch
        decoded_input=patch_voxels * input_bytes + source_chunk_bytes,
        halos=halo_voxels * input_bytes,
        task_scratch=2 * model_input_voxels * input_bytes + stats_chunk_scratch,
        # group-local sums/counts/output and the bounded contributor patch
        # results cached by one output group task
        output_buffers=(
            group_accumulator_bytes
            + group_count_bytes
            + group_output_bytes
            + max_patches * patch_result_bytes
        ),
    )


def _layout_value(layout: Any) -> str:
    return str(getattr(layout, "value", layout))


def _validate_layout_value(layout: str, *, is_timeseries: bool = False) -> None:
    if is_timeseries or "T" in layout:
        raise StreamingUnsupportedError(
            TASK_NAME,
            "time series inputs are not supported in streaming U-Net prediction "
            "yet; a single spatial frame is required",
        )
    if layout not in SUPPORTED_LAYOUTS:
        raise StreamingUnsupportedError(
            TASK_NAME,
            f"unsupported image layout {layout!r}; supported single-frame "
            f"layouts are: {', '.join(sorted(SUPPORTED_LAYOUTS))}",
        )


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
    helper).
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
        _validate_channels(
            layout, tuple(image.shape), int(metadata.model_config["in_channels"])
        )
        plan = resolve_native_unet_plan_from_metadata(
            metadata,
            tuple(image.shape),
            layout,
            patch=patch,
            patch_halo=patch_halo,
            device=kwargs.get("device", "cuda"),
            amp=amp,
            channels_last_3d=bool(kwargs.get("channels_last_3d", False)),
            log_plan=False,
        )
        if plan is None:
            return None
        source_chunk = _source_chunk_metadata(image.lazy_data, layout, plan)
        return unet_streaming_working_set(plan, source_chunk=source_chunk)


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
    patch = np.asarray(patch, dtype=np.float32)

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
    """Compute one bounded output group's own contributors and reduce them.

    Contributors are cached only for this group, so the number of live patch
    results is bounded by the group's estimated contributor count independent
    of the input extent. No patch result becomes a Dask task dependency.
    """
    contributor_specs: list[tuple[tuple[slice, ...], tuple[slice, ...]]] = []
    patch_results: list[np.ndarray] = []
    for (
        patch_start,
        source_lo,
        spatial_bounds,
        dest_slices,
        patch_slices,
    ) in patch_descriptors:
        patch_result = _predict_patch_body(
            source,
            patch_start,
            source_lo,
            spatial_bounds,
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
        patch_results.append(patch_result)
        contributor_specs.append((dest_slices, patch_slices))
    return _evaluate_output_block_body(
        group_shape,
        contributor_specs,
        patch_results,
        out_channels,
    )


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
    out_channels: int,
    multichannel_input: bool,
    model,
    activate,
    stats,
    device: str,
    amp: AmpSetting,
    model_is_2d: bool,
    channels_last_3d: bool,
    gate: _WorkingUnitGate,
) -> np.ndarray:
    with gate.hold("before output group allocation and patch computation"):
        return _evaluate_output_group_body(
            group_shape,
            patch_descriptors,
            source,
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
) -> da.Array:
    """Lazy native U-Net prediction for one spatial frame.

    Returns a Dask array shaped ``(out_channels, Z, Y, X)`` (with singleton Z
    for 2D layouts), mirroring `unet_prediction` but without allocating a
    padded input volume or full-volume output accumulators.

    ``single_batch_mode``, ``disable_tqdm`` and ``tracker`` are accepted for API
    parity with the eager surface. Streaming currently ignores them: it runs
    each patch forward at batch size 1 with no batch-size retry, no
    ``torch.compile``, no multi-GPU DataParallel wrapping and no task progress
    reporting; those accelerator/progress behaviors belong to ticket 31. The
    spatial plan and working-unit admission are resolved before the model or
    its weights are loaded; device-dependent automatic patch probing on a
    non-CPU device is the only case that needs the architecture before the
    final working-unit check, and it still checks before weight download.
    """
    del single_batch_mode, disable_tqdm, tracker  # ticket 31 owns these
    amp = validate_amp(amp)
    layout = _layout_value(input_layout)
    _validate_layout_value(layout)
    _validate_patch_parameters(patch, patch_halo)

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
        _validate_channels(
            layout, tuple(raw.shape), int(metadata.model_config["in_channels"])
        )
        plan = resolve_native_unet_plan_from_metadata(
            metadata,
            tuple(raw.shape),
            layout,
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
                tuple(raw.shape),
                layout,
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
        working_set = unet_streaming_working_set(plan, source_chunk=source_chunk)
        check_working_set(
            task_name,
            working_set,
            context="before streaming U-Net prediction graph/allocation",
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

    if isinstance(raw, da.Array):
        raw_lazy = raw
    else:
        raw_array = np.asarray(raw)
        raw_lazy = da.from_array(
            raw_array,
            chunks=_numpy_input_chunks(layout, raw_array.shape, plan.patch),
        )

    if plan.multichannel_input:
        layout_fixed = fix_layout_to_CZYX(raw_lazy, cast(Any, plan.input_layout))
    else:
        layout_fixed = fix_layout_to_ZYX(raw_lazy, cast(Any, plan.input_layout))
    raw_f32 = layout_fixed.astype(np.float32)

    streaming_enabled = is_streaming()
    gate = _WorkingUnitGate(working_set, task_name, streaming_enabled)
    source = _LazyVolume(raw_f32)

    # One global pair of statistics over the original unpadded float32 input,
    # including all input channels; the gate runs the source chunks one at a
    # time and the small scalars are shared by every patch task.
    stats = dask.delayed(_stats_task, pure=False)(source, gate)

    starts = patch_starts(plan.domain_shape, plan.patch, plan.stride)
    axis_starts = [sorted({start[axis] for start in starts}) for axis in range(3)]
    group_tile = tuple(
        patch_len * factor for patch_len, factor in zip(plan.patch, OUTPUT_GROUP_BLOCKS)
    )
    partitions = [
        _partition_axis(extent, tile)
        for extent, tile in zip(plan.raw_shape, group_tile)
    ]

    def group_patch_descriptors(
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

    block_grid: list[list[list[da.Array]]] = []
    for iz, (z0, z1) in enumerate(partitions[0]):
        plane: list[list[da.Array]] = []
        for iy, (y0, y1) in enumerate(partitions[1]):
            row: list[da.Array] = []
            for ix, (x0, x1) in enumerate(partitions[2]):
                group_shape = (z1 - z0, y1 - y0, x1 - x0)
                descriptors = group_patch_descriptors(((z0, z1), (y0, y1), (x0, x1)))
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
                    plan.out_channels,
                    plan.multichannel_input,
                    model,
                    activate,
                    stats,
                    device,
                    amp,
                    plan.model_is_2d,
                    channels_last,
                    gate,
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


__all__ = [
    "SUPPORTED_LAYOUTS",
    "TASK_NAME",
    "check_unet_prediction_streaming",
    "unet_prediction_streaming",
    "unet_streaming_working_set",
]
