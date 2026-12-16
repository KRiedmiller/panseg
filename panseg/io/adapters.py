"""Format adapter seam for streaming import and export.

Streaming entry points resolve a format reader or writer adapter through this
module instead of calling the eager load/save path.  A reader exposes metadata
without reading pixels, reads requested regions through the format-specific
path, and manages its storage handles.  A writer owns chunk selection, private
staging, metadata encoding and publication.  Future format tickets (OME-Zarr,
TIFF) add readers and writers through :func:`register_streaming_reader` and
:func:`register_streaming_writer` without changing task dispatch or the shared
import/export orchestration.

This module deliberately has no dependency on ``panseg.core.image`` so format
implementations can use it without import cycles.
"""

from __future__ import annotations

import importlib
import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import dask
import dask.array as da
import numpy as np

from panseg.io.voxelsize import VoxelSize

if TYPE_CHECKING:
    from panseg.core.streaming import WorkingSet

DEFAULT_CHUNK_TARGET_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class DatasetMetadata:
    """Format-independent metadata available before any pixel read.

    Attributes:
        shape: Full dataset shape in storage order.
        dtype: Dataset dtype in storage order.
        voxel_size: Physical calibration read from the format metadata.
        axis_order: Axis order recorded in the file metadata (for example
            ``"TZYX"``), or None when the format/attributes carry none.
        t_spacing: Time spacing in the unit reported by ``t_unit``, or None
            when unknown.
        t_unit: Time spacing unit; PanSeg normalizes it to seconds later.
    """

    shape: tuple[int, ...]
    dtype: np.dtype
    voxel_size: VoxelSize
    axis_order: str | None = None
    t_spacing: float | None = None
    t_unit: str = "s"

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(size) for size in self.shape))
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        if self.axis_order is not None:
            object.__setattr__(self, "axis_order", str(self.axis_order))

    @property
    def ndim(self) -> int:
        return len(self.shape)


class FormatReader(ABC):
    """Streaming reader adapter interface.

    Implementations expose :attr:`metadata` without touching pixel data and
    translate region requests into format-specific reads.  Readers that own
    live handles must close them in :meth:`close`; delayed HDF5 reads reopen
    the dataset by path/key instead of capturing a live dataset handle.
    """

    path: Path
    key: str | None
    metadata: DatasetMetadata

    @abstractmethod
    def read_region(self, selection: tuple[slice | int, ...]) -> np.ndarray:
        """Read a requested bounded region as a NumPy array."""

    @abstractmethod
    def lazy_array(
        self, *, chunks: tuple[int, ...] | Sequence[int] | None = None
    ) -> da.Array:
        """Return a Dask array whose blocks request bounded regions."""

    @abstractmethod
    def working_set(self) -> WorkingSet | Iterable[WorkingSet]:
        """Declared working unit(s) for reading one bounded block."""

    def resolve_layout(
        self, explicit_layout: str | None = None, *, task_name: str = "streaming import"
    ) -> str:
        """Resolve the input layout from explicit layout or metadata."""
        return resolve_axis_layout(self.metadata, explicit_layout, task_name=task_name)

    def close(self) -> None:
        """Release any reader-owned handles/resources. Idempotent."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class FormatWriter(ABC):
    """Streaming writer adapter interface.

    The constructor validates the target and plans chunks metadata-only; no
    file is created until :meth:`open`.  :meth:`open` creates private staging,
    :meth:`write_region` accepts blocks aligned to :attr:`chunk_shape`, and
    :meth:`commit` publishes only a complete output.  :meth:`abort` removes any
    unpublished staging and is safe to call on every failure path.
    """

    path: Path
    key: str | None
    shape: tuple[int, ...]
    dtype: np.dtype
    chunk_shape: tuple[int, ...]

    @abstractmethod
    def open(self) -> None:
        """Create private staging and the output structure."""

    @abstractmethod
    def write_region(self, selection: tuple[slice, ...], block: np.ndarray) -> None:
        """Write one bounded block into its aligned output region."""

    @abstractmethod
    def commit(self) -> None:
        """Publish the completed staged output."""

    @abstractmethod
    def abort(self) -> None:
        """Discard unpublished staging and close the writer handle."""

    @abstractmethod
    def working_set(self) -> WorkingSet:
        """Declared working unit(s) for one bounded write block."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.commit()
        else:
            self.abort()


ReaderFactory = Callable[..., FormatReader]
WriterFactory = Callable[..., FormatWriter]


@dataclass(frozen=True)
class ReaderSpec:
    name: str
    extensions: tuple[str, ...]
    factory: ReaderFactory


@dataclass(frozen=True)
class WriterSpec:
    name: str
    factory: WriterFactory


_READER_EXTENSIONS: dict[str, ReaderSpec] = {}
_READER_SPECS: dict[str, ReaderSpec] = {}
_WRITER_SPECS: dict[str, WriterSpec] = {}
_BUILTIN_MODULES = ("panseg.io.h5",)
_BUILTINS_LOADED = False


def _normalize_extensions(extensions: Sequence[str]) -> tuple[str, ...]:
    normalized = []
    for extension in extensions:
        value = str(extension).lower()
        if not value.startswith("."):
            value = "." + value
        normalized.append(value)
    return tuple(dict.fromkeys(normalized))


def register_streaming_reader(
    name: str,
    extensions: Sequence[str],
    factory: ReaderFactory,
) -> None:
    """Register a streaming reader for one or more file extensions."""
    spec = ReaderSpec(
        name=str(name), extensions=_normalize_extensions(extensions), factory=factory
    )
    _READER_SPECS[spec.name] = spec
    for extension in spec.extensions:
        _READER_EXTENSIONS[extension] = spec


def register_streaming_writer(
    name: str,
    factory: WriterFactory,
    *,
    formats: Sequence[str] | None = None,
) -> None:
    """Register a streaming writer for one or more export_format names."""
    spec = WriterSpec(name=str(name), factory=factory)
    _WRITER_SPECS[spec.name.lower()] = spec
    for format_name in formats or (name,):
        _WRITER_SPECS[str(format_name).lower()] = spec


def _ensure_builtin_adapters() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    for module_name in _BUILTIN_MODULES:
        importlib.import_module(module_name)
    _BUILTINS_LOADED = True


def streaming_reader_extensions() -> tuple[str, ...]:
    """All extensions currently handled by a registered streaming reader."""
    _ensure_builtin_adapters()
    return tuple(sorted(_READER_EXTENSIONS))


def streaming_export_formats() -> tuple[str, ...]:
    """All export format names currently handled by a streaming writer."""
    _ensure_builtin_adapters()
    return tuple(sorted(_WRITER_SPECS))


def get_streaming_reader_spec(path: Path | str) -> ReaderSpec | None:
    """Resolve the registered reader spec for a path's extension."""
    _ensure_builtin_adapters()
    extension = Path(path).suffix.lower()
    return _READER_EXTENSIONS.get(extension)


def get_streaming_writer_spec(export_format: str) -> WriterSpec | None:
    """Resolve the registered writer spec for an export format name."""
    _ensure_builtin_adapters()
    return _WRITER_SPECS.get(str(export_format).lower())


def open_streaming_reader(
    path: Path | str,
    key: str | None = None,
    *,
    task_name: str = "streaming import",
    layout: str | None = None,
) -> FormatReader:
    """Open a metadata-only streaming reader for ``path``.

    Unsupported formats and metadata/layout refusals are reported through the
    shared :class:`StreamingUnsupportedError` before any pixel read.
    """
    path = Path(path)
    from panseg.core.streaming import StreamingUnsupportedError

    spec = get_streaming_reader_spec(path)
    if spec is None:
        extensions = ", ".join(streaming_reader_extensions()) or "(none)"
        raise StreamingUnsupportedError(
            task_name,
            f"format of '{path.name}' (extension {path.suffix or '(none)'!r}) "
            f"is not supported in streaming mode; supported extensions: {extensions}",
        )
    if key == "":
        key = None
    try:
        return spec.factory(path, key, task_name=task_name, layout=layout)
    except StreamingUnsupportedError:
        raise
    except Exception as error:  # adapter validation errors become refusals
        raise StreamingUnsupportedError(
            task_name, f"cannot stream '{path.name}': {error}"
        ) from error


def create_streaming_writer(
    export_format: str,
    *,
    task_name: str = "streaming export",
    **kwargs: Any,
) -> FormatWriter:
    """Validate parameters and create a streaming writer adapter.

    Construction is metadata-only and creates no file; the caller opens it
    with :meth:`FormatWriter.open` after admission succeeds.
    """
    from panseg.core.streaming import StreamingUnsupportedError

    spec = get_streaming_writer_spec(export_format)
    if spec is None:
        formats = ", ".join(streaming_export_formats()) or "(none)"
        raise StreamingUnsupportedError(
            task_name,
            f"export format {export_format!r} is not supported in streaming "
            f"mode; supported formats: {formats}",
        )
    try:
        return spec.factory(task_name=task_name, **kwargs)
    except StreamingUnsupportedError:
        raise
    except Exception as error:
        raise StreamingUnsupportedError(
            task_name,
            f"cannot stream export as {export_format!r}: {error}",
        ) from error


def resolve_axis_layout(
    metadata: DatasetMetadata,
    explicit_layout: str | None,
    *,
    task_name: str = "streaming import",
) -> str:
    """Resolve an input layout from an explicit layout or metadata.

    An explicit layout takes precedence (matching eager import semantics).  If
    it is absent, the file's ``axis_order`` metadata is used.  When neither is
    available the axes are ambiguous and the request is refused before reads.
    """
    from panseg.core.streaming import StreamingUnsupportedError

    layout = (explicit_layout or "").strip()
    if layout:
        candidate = layout.upper()
        if len(candidate.replace("-", "")) != len(metadata.shape):
            raise StreamingUnsupportedError(
                task_name,
                f"Data to import has shape {metadata.shape}, incompatible with "
                f"chosen layout {candidate}",
            )
        return candidate

    metadata_order = metadata.axis_order
    if metadata_order is not None and str(metadata_order).strip():
        candidate = str(metadata_order).strip().upper()
        if len(candidate.replace("-", "")) != len(metadata.shape):
            raise StreamingUnsupportedError(
                task_name,
                f"dataset axis_order {candidate!r} is incompatible with shape "
                f"{metadata.shape}",
            )
        return candidate

    raise StreamingUnsupportedError(
        task_name,
        "dataset axes are ambiguous: provide an explicit stack layout or a "
        "dataset axis_order attribute",
    )


def _chunk_shape_bytes(chunk_shape: Sequence[int], dtype: np.dtype) -> int:
    return math.prod(int(size) for size in chunk_shape) * int(np.dtype(dtype).itemsize)


def fit_chunk_shape(
    shape: Sequence[int],
    initial_chunks: Sequence[int],
    dtype: np.dtype,
    max_bytes: int,
) -> tuple[int, ...]:
    """Fit a chunk shape within ``max_bytes`` by splitting large axes.

    The initial chunks are clamped to the dataset shape.  Splitting halves the
    largest splittable chunk dimension until the decoded chunk fits.  If even
    one element is larger than ``max_bytes`` the one-element shape is returned
    so the caller's admission check can report the refusal.
    """
    dtype = np.dtype(dtype)
    chunks = [
        max(1, min(int(size), int(chunk))) for size, chunk in zip(shape, initial_chunks)
    ]
    limit = max(int(max_bytes), 1)
    while _chunk_shape_bytes(chunks, dtype) > limit:
        splittable = [index for index, chunk in enumerate(chunks) if chunk > 1]
        if not splittable:
            break
        index = max(
            splittable, key=lambda item: (chunks[item], int(shape[item]), -item)
        )
        chunks[index] = max(1, chunks[index] // 2)
    return tuple(chunks)


def plan_contiguous_read_chunks(
    shape: Sequence[int],
    dtype: np.dtype,
    *,
    budget_bytes: int | None = None,
) -> tuple[int, ...]:
    """Plan bounded Dask blocks for a contiguous dataset.

    Contiguous data can be read with arbitrary slices, so the block grid is
    split at least in half along each non-singleton axis (guaranteeing bounded
    requests instead of one whole-array read) and further split to fit the
    host budget.
    """
    shape = tuple(int(size) for size in shape)
    if budget_bytes is None:
        from panseg.core.streaming import host_memory_budget

        budget_bytes = host_memory_budget()
    initial = tuple(max(1, (size + 1) // 2) for size in shape)
    return fit_chunk_shape(shape, initial, np.dtype(dtype), budget_bytes)


def chunk_shape_bytes(chunk_shape: Sequence[int], dtype: np.dtype) -> int:
    """Decoded byte size of a chunk/block shape."""
    return _chunk_shape_bytes(chunk_shape, dtype)


def iter_chunk_regions(
    shape: Sequence[int], chunk_shape: Sequence[int]
) -> Iterable[tuple[slice, ...]]:
    """Yield contiguous output regions aligned to ``chunk_shape``."""
    shape = tuple(int(size) for size in shape)
    chunk_shape = tuple(max(1, int(chunk)) for chunk in chunk_shape)
    axis_regions = []
    for extent, chunk in zip(shape, chunk_shape):
        axis_regions.append(
            [
                slice(start, min(start + chunk, extent))
                for start in range(0, extent, chunk)
            ]
        )
    for region in itertools.product(*axis_regions):
        yield tuple(region)


def build_lazy_blocks(
    shape: Sequence[int],
    dtype: np.dtype,
    chunks: Sequence[int] | tuple[tuple[int, ...], ...],
    block_factory: Callable[[tuple[slice, ...]], Any],
) -> da.Array:
    """Build a Dask array from a grid of region-reading delayed blocks.

    ``block_factory`` receives each region selection and must return a Dask
    delayed object whose task is top-level picklable (path/key/selection only,
    never a live format handle).
    """
    shape = tuple(int(size) for size in shape)
    dtype = np.dtype(dtype)
    normalized = da.core.normalize_chunks(chunks, shape=shape, dtype=dtype)
    axis_bounds = []
    for lengths in normalized:
        bounds = []
        start = 0
        for length in lengths:
            bounds.append((start, start + length))
            start += length
        axis_bounds.append(bounds)

    ndim = len(shape)

    def _build(axis: int, prefix: tuple[tuple[int, int], ...]):
        if axis == ndim:
            selection = tuple(slice(start, stop) for start, stop in prefix)
            block_shape = tuple(stop - start for start, stop in prefix)
            delayed = block_factory(selection)
            return da.from_delayed(delayed, shape=block_shape, dtype=dtype)
        return [_build(axis + 1, prefix + (bounds,)) for bounds in axis_bounds[axis]]

    return da.block(_build(0, ()))


def delayed_region_reader(
    reader: Callable[..., np.ndarray],
    *args: Any,
) -> Callable[[tuple[slice, ...]], Any]:
    """Create a block factory calling a picklable top-level region reader."""

    def _factory(selection: tuple[slice, ...]):
        return dask.delayed(reader)(*args, selection)

    return _factory


def check_reader_working_set(
    task_name: str, reader: FormatReader, *, context: str | None = None
) -> None:
    """Run the shared budget check against a reader's declared working set."""
    from panseg.core.streaming import check_working_set

    check_working_set(task_name, reader.working_set(), context=context)


__all__ = [
    "DEFAULT_CHUNK_TARGET_BYTES",
    "DatasetMetadata",
    "FormatReader",
    "FormatWriter",
    "ReaderSpec",
    "WriterSpec",
    "build_lazy_blocks",
    "check_reader_working_set",
    "chunk_shape_bytes",
    "create_streaming_writer",
    "delayed_region_reader",
    "fit_chunk_shape",
    "get_streaming_reader_spec",
    "get_streaming_writer_spec",
    "iter_chunk_regions",
    "open_streaming_reader",
    "plan_contiguous_read_chunks",
    "register_streaming_reader",
    "register_streaming_writer",
    "resolve_axis_layout",
    "streaming_export_formats",
    "streaming_reader_extensions",
]
