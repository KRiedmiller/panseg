"""Shared streaming-mode admission contract.

This module owns the workflow-level execution mode, the structured refusal
exception, the host-memory admission policy and the capability/working-unit
declaration seam used by registered workflow tasks in both napari and headless
mode.

Extension seams for later streaming tickets
-------------------------------------------

* Execution mode: use :func:`streaming_mode` as a context manager (or
  :func:`set_streaming_mode` for an interactive session). Call
  :func:`is_streaming` to check the active mode. The mode is runtime state and
  must never be written to workflow YAML or task parameters.
* Budget: :func:`host_memory_budget` returns the conservative host-memory
  admission budget in bytes. It is recomputed from ``available_memory_bytes()``
  on every call unless the ``PANSEG_STREAMING_BUDGET_BYTES`` environment
  variable overrides it with a non-negative integer number of bytes. The
  override is read on every call so tests and callers can change it per run.
  :func:`remaining_host_memory` exposes the remaining allowance for incremental
  caps. GPU/accelerator admission is deliberately a separate concern:
  :class:`DeviceWorkingSet` and :func:`check_device_working_set` never
  contribute to the host budget and the host budget never inspects devices.
  Automatic CUDA budgets apply a conservative headroom fraction to currently
  free memory (allocator/other-process overhead); an explicit device-budget
  override is honored verbatim as the calibrated budget.
* Capability and working unit: declare per registered task support with
  :class:`StreamingCapability` (accepted by ``@task_tracker(streaming=...)`` or
  registered through ``workflow_handler.register_streaming_capability``). A
  declaration may restrict image axes and provides a metadata-only callback
  that validates actual task parameters and returns one or more
  :class:`WorkingSet` estimates covering decoded input, halos, rechunking, task
  scratch, output buffers, browsing cache and displayed data as applicable.
* Working-set checks: :func:`check_working_set` is the shared check used both at
  task dispatch and by task implementations that derive data-dependent bounds
  later. Call it before the relevant allocation/read. Tasks that have not
  declared streaming capability are refused by :func:`check_streaming_task`
  with :class:`StreamingUnsupportedError`; there is never a silent eager
  fallback in streaming mode.
* Bounded timepoint execution: :mod:`panseg.core.timepoint_executor` owns the
  metadata-only frame-pairing plan, per-admitted-timepoint admission callback,
  bounded in-flight execution, ordered publication/release, progress and
  failure/cancellation cleanup used by streaming ``@timepoint_map`` tasks and
  later streaming algorithms.
"""

from __future__ import annotations

import math
import numbers
import os
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any

BUDGET_ENV_VAR = "PANSEG_STREAMING_BUDGET_BYTES"
DEVICE_BUDGET_ENV_VAR = "PANSEG_STREAMING_DEVICE_BUDGET_BYTES"
DEFAULT_AVAILABLE_MEMORY_FRACTION = 0.5
DEFAULT_DEVICE_AVAILABLE_MEMORY_FRACTION = 0.5
DEFAULT_FALLBACK_BUDGET_BYTES = 512 * 1024 * 1024


class ExecutionMode(str, Enum):
    """Workflow execution mode."""

    EAGER = "eager"
    STREAMING = "streaming"


_execution_mode: ContextVar[ExecutionMode] = ContextVar(
    "panseg_execution_mode", default=ExecutionMode.EAGER
)


# Runtime-only provenance for lazy streaming U-Net prediction outputs.  An
# identity registry (rather than a public truthy attribute) keeps the contract
# unforgeable through ordinary metadata/attribute assignment and drops the
# marker automatically when Dask derives a new array (arithmetic, transpose,
# slice, pickle).  Only the exact marked array object is recognized; explicit
# metadata-only propagation helpers are used for frame layout conversion and
# timepoint slicing on the reference path.
_STREAMING_UNET_OUTPUT_LOCK = threading.Lock()
_STREAMING_UNET_OUTPUT_REGISTRY: dict[
    int, tuple[object, weakref.ReferenceType[Any]]
] = {}


def _mark_streaming_unet_output(array: Any) -> None:
    """Record a lazy array as a genuine streaming U-Net prediction output."""
    key = id(array)
    token = object()

    def _forget(_reference, *, key=key, token=token):
        with _STREAMING_UNET_OUTPUT_LOCK:
            entry = _STREAMING_UNET_OUTPUT_REGISTRY.get(key)
            if entry is not None and entry[0] is token:
                del _STREAMING_UNET_OUTPUT_REGISTRY[key]

    try:
        reference = weakref.ref(array, _forget)
    except TypeError:
        return
    with _STREAMING_UNET_OUTPUT_LOCK:
        _STREAMING_UNET_OUTPUT_REGISTRY[key] = (token, reference)


def _propagate_streaming_unet_output(source: Any, target: Any) -> None:
    """Carry provenance only across an explicit metadata-only transformation."""
    if is_streaming_unet_output(source):
        _mark_streaming_unet_output(target)


def is_streaming_unet_output(array: Any) -> bool:
    """True only for the exact lazy array registered by streaming U-Net."""
    key = id(array)
    with _STREAMING_UNET_OUTPUT_LOCK:
        entry = _STREAMING_UNET_OUTPUT_REGISTRY.get(key)
        if entry is None:
            return False
        reference = entry[1]
    return reference() is array


class StreamingUnsupportedError(RuntimeError):
    """Shared structured refusal raised for any streaming-mode failure.

    Args:
        task_name: Registered workflow task name that was refused/stopped.
        reason: Structured human-readable explanation of the refusal.
        message: Optional complete presentation message; by default a readable
            message is composed from ``task_name`` and ``reason``.
    """

    def __init__(
        self,
        task_name: str,
        reason: str,
        *,
        message: str | None = None,
    ):
        self.task_name = str(task_name)
        self.reason = str(reason)
        self.message = message or (
            f"Streaming mode refused task '{self.task_name}': {self.reason}"
        )
        super().__init__(self.message)

    @property
    def task(self) -> str:
        """Alias for the refused task name."""
        return self.task_name


def current_mode() -> ExecutionMode:
    """Return the active execution mode."""
    return _execution_mode.get()


def is_streaming() -> bool:
    """True when the current execution context is in streaming mode."""
    return current_mode() is ExecutionMode.STREAMING


def _coerce_mode(enabled: bool | ExecutionMode) -> ExecutionMode:
    if isinstance(enabled, ExecutionMode):
        return enabled
    return ExecutionMode.STREAMING if enabled else ExecutionMode.EAGER


def set_streaming_mode(enabled: bool | ExecutionMode) -> None:
    """Activate a mode for the current context without automatic restore.

    Used by the interactive napari session after an explicit checkbox change.
    Scoped callers should prefer :func:`streaming_mode`.
    """
    _execution_mode.set(_coerce_mode(enabled))


@contextmanager
def execution_mode(mode: bool | ExecutionMode) -> Iterator[ExecutionMode]:
    """Run a block in the given execution mode and restore the previous one."""
    resolved = _coerce_mode(mode)
    token: Token[ExecutionMode] = _execution_mode.set(resolved)
    try:
        yield resolved
    finally:
        _execution_mode.reset(token)


@contextmanager
def streaming_mode(enabled: bool | ExecutionMode = True) -> Iterator[ExecutionMode]:
    """Run a block in streaming (default) or eager mode."""
    with execution_mode(
        ExecutionMode.STREAMING if enabled else ExecutionMode.EAGER
    ) as mode:
        yield mode


def reset_streaming_mode() -> None:
    """Reset the current context to eager mode."""
    _execution_mode.set(ExecutionMode.EAGER)


@dataclass(frozen=True)
class WorkingSet:
    """Estimated host memory held at once by one bounded working unit.

    The category fields make the admission policy account explicitly for
    decoded input, halos, rechunking, task scratch, output buffers, browsing
    cache and displayed data where applicable. The values are estimates in
    bytes and the check is an admission policy, not an OS RSS limit.
    """

    unit_name: str = "working unit"
    decoded_input: int = 0
    halos: int = 0
    rechunking: int = 0
    task_scratch: int = 0
    output_buffers: int = 0
    browsing_cache: int = 0
    displayed_data: int = 0

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.name == "unit_name":
                continue
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"WorkingSet.{field.name} must be an integer byte count"
                )
            if value < 0:
                raise ValueError(f"WorkingSet.{field.name} must be non-negative")

    @property
    def total_bytes(self) -> int:
        """Total estimated host memory of this working unit in bytes."""
        return sum(
            getattr(self, field.name)
            for field in fields(self)
            if field.name != "unit_name"
        )

    def components(self) -> dict[str, int]:
        """Non-zero memory components keyed by category name."""
        return {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name != "unit_name" and getattr(self, field.name)
        }

    def __add__(self, other: WorkingSet) -> WorkingSet:
        if not isinstance(other, WorkingSet):
            return NotImplemented
        return WorkingSet(
            unit_name=self.unit_name,
            decoded_input=self.decoded_input + other.decoded_input,
            halos=self.halos + other.halos,
            rechunking=self.rechunking + other.rechunking,
            task_scratch=self.task_scratch + other.task_scratch,
            output_buffers=self.output_buffers + other.output_buffers,
            browsing_cache=self.browsing_cache + other.browsing_cache,
            displayed_data=self.displayed_data + other.displayed_data,
        )


@dataclass(frozen=True)
class DeviceWorkingSet:
    """Estimated accelerator memory request, kept separate from host budget."""

    device: str
    bytes: int
    unit_name: str = "device working unit"

    def __post_init__(self) -> None:
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int):
            raise TypeError("DeviceWorkingSet.bytes must be an integer byte count")
        if self.bytes < 0:
            raise ValueError("DeviceWorkingSet.bytes must be non-negative")


def _known_nonnegative_int(
    value: Any, *, allow_integral_float: bool = True
) -> int | None:
    """Parse a non-negative finite integer extent, or return None if unknown."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, numbers.Integral):
        parsed = int(value)
    elif allow_integral_float and isinstance(value, numbers.Real):
        try:
            as_float = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(as_float) or not as_float.is_integer():
            return None
        parsed = int(as_float)
    else:
        return None
    if parsed < 0:
        return None
    return parsed


def max_chunk_bytes(data: Any, *, drop_axes: tuple[int, ...] = ()) -> int:
    """Metadata-only byte size of the largest decoded block of an array.

    Dask arrays report the largest chunk footprint from their chunk metadata;
    NumPy-backed arrays report their full size because their data is already
    resident. ``drop_axes`` excludes axes (for example a timeseries T axis
    handled frame-by-frame) from the block estimate. No pixel data is read.

    Chunk sizes must be finite non-negative integers. If an array's chunk
    metadata contains unknown or non-integer sizes (for example boolean-indexed
    Dask arrays, whose chunks contain ``nan``), a conservative known estimate
    is returned when the full array shape/nbytes is known. Otherwise a
    ``ValueError`` is raised; task capability checks wrap it into a structured
    :class:`StreamingUnsupportedError`.
    """
    itemsize = int(getattr(data.dtype, "itemsize", 0))
    dropped_axes = frozenset(int(axis) for axis in drop_axes)
    chunks = getattr(data, "chunks", None)
    chunk_metadata_unknown = False
    if isinstance(chunks, tuple) and all(isinstance(axis, tuple) for axis in chunks):
        if getattr(data, "ndim", 0) == 0:
            return itemsize
        axis_chunks: list[list[int]] = []
        for axis_index, axis in enumerate(chunks):
            if axis_index in dropped_axes:
                continue
            if len(axis) == 0:
                continue
            parsed_axis = [_known_nonnegative_int(size) for size in axis]
            if any(size is None for size in parsed_axis):
                chunk_metadata_unknown = True
                break
            axis_chunks.append([size for size in parsed_axis if size is not None])
        if not chunk_metadata_unknown:
            if not axis_chunks:
                return 0
            max_voxels = math.prod(max(axis) for axis in axis_chunks)
            return max_voxels * itemsize

    nbytes = _known_nonnegative_int(getattr(data, "nbytes", None))
    if not dropped_axes and nbytes is not None:
        return nbytes
    shape = getattr(data, "shape", None)
    if isinstance(shape, tuple):
        parsed_shape = [_known_nonnegative_int(extent) for extent in shape]
        if all(extent is not None for extent in parsed_shape):
            voxels = math.prod(
                extent
                for axis_index, extent in enumerate(parsed_shape)
                if extent is not None and axis_index not in dropped_axes
            )
            return voxels * itemsize
    reason = (
        "chunk metadata contains unknown or non-integer chunk sizes"
        if chunks is not None
        else "array has no usable chunk, nbytes, or shape metadata"
    )
    raise ValueError(
        "Cannot estimate the largest decoded chunk: "
        f"{reason} (chunks={chunks!r}, shape={shape!r})."
    )


StreamingCapabilityCheck = Callable[
    [Mapping[str, Any]], "WorkingSet | Iterable[WorkingSet] | None"
]


@dataclass(frozen=True)
class StreamingCapability:
    """Metadata-only streaming declaration for one registered task.

    Args:
        axes: Optional supported image layout/axes values, e.g. ``{"YX",
            "ZYX"}``. Each ``PanSegImage`` argument is checked against the
            actual image layout (or its spatial axes projection) before the
            callback runs. ``None`` leaves axes validation to the callback.
        check: Optional metadata-only callback receiving the effective task
            invocation (actual keyword arguments plus signature defaults). It
            must not read pixels. It may raise :class:`StreamingUnsupportedError`
            for unsupported modes/parameters/layouts and return one or more
            :class:`WorkingSet` estimates to check against the host budget.
    """

    axes: frozenset[str] | None = None
    check: StreamingCapabilityCheck | None = None

    def __post_init__(self) -> None:
        if self.axes is None:
            return
        if isinstance(self.axes, str):
            raise TypeError(
                "StreamingCapability.axes must be a collection of axis layouts "
                "such as {'YX', 'ZYX'}, not a bare string"
            )
        normalized = frozenset(str(axis).strip().upper() for axis in self.axes)
        object.__setattr__(self, "axes", normalized)


def _sysconf_first(*names: str) -> int | None:
    for name in names:
        try:
            return int(os.sysconf(name))
        except (AttributeError, OSError, ValueError):
            continue
    return None


def _available_memory_windows() -> int | None:
    try:
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dw_length", ctypes.c_ulong),
                ("dw_memory_load", ctypes.c_ulong),
                ("ull_total_phys", ctypes.c_ulonglong),
                ("ull_avail_phys", ctypes.c_ulonglong),
                ("ull_total_page_file", ctypes.c_ulonglong),
                ("ull_avail_page_file", ctypes.c_ulonglong),
                ("ull_total_virtual", ctypes.c_ulonglong),
                ("ull_avail_virtual", ctypes.c_ulonglong),
                ("ull_avail_extended_virtual", ctypes.c_ulonglong),
            ]

        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        stat = MemoryStatusEx()
        stat.dw_length = ctypes.sizeof(MemoryStatusEx)
        if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ull_avail_phys)
    except (AttributeError, OSError):
        pass
    return None


def available_memory_bytes() -> int | None:
    """Return currently available physical host memory in bytes, if detectable.

    This is queried fresh on each budget calculation; tests may monkeypatch
    this function to make budget derivation deterministic.
    """
    pages = _sysconf_first("SC_AVPHYS_PAGES")
    page_size = _sysconf_first("SC_PAGE_SIZE", "SC_PAGESIZE")
    if pages is not None and page_size is not None:
        return pages * page_size
    return _available_memory_windows()


def _parse_budget_override(raw: str, env_var: str = BUDGET_ENV_VAR) -> int:
    try:
        value = int(raw.strip())
    except ValueError as error:
        raise ValueError(
            f"{env_var} must be a non-negative integer number of bytes, got {raw!r}"
        ) from error
    if value < 0:
        raise ValueError(
            f"{env_var} must be a non-negative integer number of bytes, got {value}"
        )
    return value


def host_memory_budget() -> int:
    """Return the current conservative host-memory admission budget in bytes.

    ``PANSEG_STREAMING_BUDGET_BYTES`` overrides the derivation and is read on
    every call. Without the override, half of the currently available host
    memory is used; if availability cannot be queried, a conservative 512 MiB
    fallback is used.
    """
    override = os.environ.get(BUDGET_ENV_VAR)
    if override is not None and override.strip() != "":
        return _parse_budget_override(override)
    available = available_memory_bytes()
    if available is None:
        return DEFAULT_FALLBACK_BUDGET_BYTES
    return max(0, math.floor(available * DEFAULT_AVAILABLE_MEMORY_FRACTION))


def device_memory_budget(device: str = "cpu") -> int | None:
    """Return the accelerator-memory admission budget for ``device`` in bytes.

    Accelerator budgeting is independent of :func:`host_memory_budget`:
    this function never consults available host memory and host admission
    never calls it. ``PANSEG_STREAMING_DEVICE_BUDGET_BYTES`` overrides the
    device budget for any device on every call; this is also the injectable
    seam that lets CPU tests exercise accelerator admission/retry without a
    GPU, and the override is treated as an already calibrated budget. Without
    an override, a CUDA device reports its currently free memory reduced by
    :data:`DEFAULT_DEVICE_AVAILABLE_MEMORY_FRACTION` so allocator overhead and
    other device users retain headroom; other devices have no device-memory
    limit (``None``).
    """
    override = os.environ.get(DEVICE_BUDGET_ENV_VAR)
    if override is not None and override.strip() != "":
        return _parse_budget_override(override, DEVICE_BUDGET_ENV_VAR)
    try:
        import torch  # type: ignore[reportMissingImports]
    except ImportError:  # pragma: no cover - torch is a hard runtime dependency
        return None
    try:
        if torch.device(device).type != "cuda":
            return None
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
        return max(
            0,
            math.floor(int(free_bytes) * DEFAULT_DEVICE_AVAILABLE_MEMORY_FRACTION),
        )
    except (RuntimeError, ValueError, AssertionError):
        return None


def remaining_host_memory(used_bytes: int = 0) -> int:
    """Return the host admission budget remaining after ``used_bytes``."""
    if isinstance(used_bytes, bool) or not isinstance(used_bytes, int):
        raise TypeError("used_bytes must be an integer byte count")
    if used_bytes < 0:
        raise ValueError("used_bytes must be non-negative")
    return max(0, host_memory_budget() - used_bytes)


def _coerce_working_sets(
    working_set: WorkingSet | Iterable[WorkingSet] | None,
) -> list[WorkingSet]:
    if working_set is None:
        return []
    if isinstance(working_set, WorkingSet):
        return [working_set]
    result = list(working_set)
    for item in result:
        if not isinstance(item, WorkingSet):
            raise TypeError(
                "Streaming capability checks must return WorkingSet objects, "
                f"got {type(item)}"
            )
    return result


def check_working_set(
    task_name: str,
    working_set: WorkingSet | Iterable[WorkingSet] | None,
    *,
    context: str | None = None,
) -> None:
    """Refuse streaming work if any declared working unit exceeds the budget.

    This is a no-op in eager mode. In streaming mode every provided working
    unit is checked; if even one cannot fit, a
    :class:`StreamingUnsupportedError` is raised with the task name and a
    reason including the unit size, component breakdown and current budget.
    """
    if not is_streaming():
        return
    budget = host_memory_budget()
    for unit in _coerce_working_sets(working_set):
        total = unit.total_bytes
        if total <= budget:
            continue
        breakdown = ", ".join(
            f"{name}={value}" for name, value in unit.components().items()
        )
        reason = (
            f"{unit.unit_name} needs {total} bytes, which exceeds the host "
            f"memory budget of {budget} bytes"
        )
        if breakdown:
            reason += f" ({breakdown})"
        if context:
            reason = f"{context}: {reason}"
        raise StreamingUnsupportedError(task_name, reason)


def check_device_working_set(
    task_name: str,
    working_set: DeviceWorkingSet,
    *,
    budget_bytes: int | None,
) -> None:
    """Separate accelerator-memory admission check, independent of host budget.

    ``budget_bytes`` is supplied by the accelerator/device layer (for example
    from a model placement decision); host-memory admission never consults this
    and this never consults the host budget.
    """
    if budget_bytes is None:
        return
    if budget_bytes < 0:
        raise ValueError("budget_bytes must be non-negative")
    if working_set.bytes <= budget_bytes:
        return
    raise StreamingUnsupportedError(
        task_name,
        f"{working_set.unit_name} on {working_set.device} needs "
        f"{working_set.bytes} bytes, which exceeds the device memory budget of "
        f"{budget_bytes} bytes",
    )


def _is_image_like(value: Any) -> bool:
    # Avoid a module-level import cycle with panseg.core.image.
    from panseg.core.image import PanSegImage

    return isinstance(value, PanSegImage)


def _layout_value(image: Any) -> str | None:
    layout = getattr(image, "image_layout", None)
    if layout is None:
        return None
    return str(getattr(layout, "value", layout)).upper()


def _check_axes(
    task_name: str, kwargs: Mapping[str, Any], axes: frozenset[str] | None
) -> None:
    if axes is None:
        return
    for arg_name, value in kwargs.items():
        if not _is_image_like(value):
            continue
        layout = getattr(value, "image_layout", None)
        layout_value = _layout_value(value)
        if layout_value is None:
            continue
        spatial_axes = getattr(layout, "spatial_axes", None)
        spatial_value = str(spatial_axes).upper() if spatial_axes is not None else None
        if layout_value in axes or (
            spatial_value is not None and spatial_value in axes
        ):
            continue
        raise StreamingUnsupportedError(
            task_name,
            f"unsupported image axes {layout_value!r} for input {arg_name!r}; "
            f"supported axes: {', '.join(sorted(axes))}",
        )


def check_streaming_task(
    task_name: str,
    kwargs: Mapping[str, Any],
    *,
    capability: StreamingCapability | None,
) -> None:
    """Run the shared capability and working-set check for a task dispatch.

    This is a no-op in eager mode. In streaming mode an undeclared task is
    refused before its body/timepoint wrapper runs. Declared tasks are checked
    against their supported axes and their metadata-only capability callback is
    invoked with the actual effective arguments; returned working sets are
    checked against :func:`host_memory_budget`.
    """
    if not is_streaming():
        return
    if capability is None:
        raise StreamingUnsupportedError(
            task_name,
            "streaming mode is not supported for this task yet (no bounded "
            "streaming implementation is declared)",
        )
    _check_axes(task_name, kwargs, capability.axes)
    if capability.check is not None:
        result = capability.check(dict(kwargs))
        check_working_set(task_name, result, context="declared working unit")


__all__ = [
    "BUDGET_ENV_VAR",
    "DEFAULT_AVAILABLE_MEMORY_FRACTION",
    "DEFAULT_DEVICE_AVAILABLE_MEMORY_FRACTION",
    "DEFAULT_FALLBACK_BUDGET_BYTES",
    "DEVICE_BUDGET_ENV_VAR",
    "DeviceWorkingSet",
    "ExecutionMode",
    "StreamingCapability",
    "StreamingCapabilityCheck",
    "StreamingUnsupportedError",
    "WorkingSet",
    "available_memory_bytes",
    "check_device_working_set",
    "check_streaming_task",
    "check_working_set",
    "current_mode",
    "device_memory_budget",
    "execution_mode",
    "host_memory_budget",
    "is_streaming",
    "max_chunk_bytes",
    "remaining_host_memory",
    "reset_streaming_mode",
    "set_streaming_mode",
    "streaming_mode",
]
