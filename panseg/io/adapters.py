"""Format adapter seam for streaming import and export.

Streaming entry points resolve a format reader or writer adapter through this
module instead of calling the eager load/save path.  A reader exposes metadata
without reading pixels, reads requested regions through the format-specific
path, and manages its storage handles.  A writer owns chunk selection, private
staging, metadata encoding and publication.  Future format tickets (OME-Zarr,
TIFF) add readers and writers through :func:`register_streaming_reader` and
:func:`register_streaming_writer` without changing task dispatch or the shared
import/export orchestration.

Reader registration matches the longest registered suffix of the path name, so
compound suffixes such as ``.ome.zarr`` and ``.zarr`` route independently
regardless of registration order.  Writer factories receive the shared
destination contract built by the export orchestration (see
:class:`DestinationMetadata`), including semantic/image type and resolved
format-specific extras such as the OME-Zarr ``label_name``.

This module deliberately has no dependency on ``panseg.core.image`` so format
implementations can use it without import cycles.
"""

from __future__ import annotations

import importlib
import itertools
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import dask
import dask.array as da
import numpy as np

from panseg.io.voxelsize import VoxelSize

if TYPE_CHECKING:
    from panseg.core.streaming import WorkingSet

DEFAULT_CHUNK_TARGET_BYTES = 8 * 1024 * 1024
_URI_SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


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
    is_label: bool = False
    label_metadata: Mapping[str, Any] | None = None
    acquisition_metadata: Mapping[str, Any] | None = None
    ngff_version: str | None = None
    multiscale_levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(size) for size in self.shape))
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        if self.axis_order is not None:
            object.__setattr__(self, "axis_order", str(self.axis_order))
        object.__setattr__(self, "is_label", bool(self.is_label))
        if self.label_metadata is not None:
            object.__setattr__(self, "label_metadata", dict(self.label_metadata))
        if self.acquisition_metadata is not None:
            object.__setattr__(
                self, "acquisition_metadata", dict(self.acquisition_metadata)
            )
        object.__setattr__(
            self,
            "multiscale_levels",
            tuple(str(level) for level in self.multiscale_levels or ()),
        )

    @property
    def ndim(self) -> int:
        return len(self.shape)


@dataclass(frozen=True)
class DestinationMetadata:
    """Format-independent metadata for one streaming export destination.

    The shared export orchestration builds this once after resolving the target
    path and format-specific extras, then passes its fields to the registered
    writer factory as keyword arguments.  Keeping the contract explicit lets
    writers encode labels, semantic roles and format options without reaching
    back into ``panseg.core.image``.

    Attributes:
        path: Final destination path (files or store directories).
        key: Dataset/store key requested by the caller, or None.
        shape: Output dataset shape in storage order.
        dtype: Output dataset dtype.
        voxel_size: Physical calibration to encode in the output.
        axis_order: Output axis layout string (for example ``"TZYX"``).
        t_spacing: Time spacing in ``t_spacing_unit``, or None when unknown.
        t_spacing_unit: Time spacing unit.
        semantic_type: Semantic type value (for example ``"segmentation"``).
        image_type: Image type value (``"image"`` or ``"labels"``).
        label_name: Resolved label group/name for label destinations, if any.
        format_extras: Resolved format-specific options, for example
            ``{"label_name": "segmentation"}`` for an OME-Zarr label.
    """

    path: Path
    key: str | None
    shape: tuple[int, ...]
    dtype: np.dtype
    voxel_size: VoxelSize | None = None
    axis_order: str | None = None
    t_spacing: float | None = None
    t_spacing_unit: str = "s"
    semantic_type: str | None = None
    image_type: str | None = None
    label_name: str | None = None
    format_extras: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "shape", tuple(int(size) for size in self.shape))
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        if self.axis_order is not None:
            object.__setattr__(self, "axis_order", str(self.axis_order))
        extras = dict(self.format_extras or {})
        if self.label_name is not None and "label_name" not in extras:
            extras["label_name"] = self.label_name
        object.__setattr__(self, "format_extras", extras)
        if self.label_name is None and extras.get("label_name") is not None:
            object.__setattr__(self, "label_name", str(extras["label_name"]))

    def as_writer_kwargs(self) -> dict[str, Any]:
        """Keyword arguments passed to registered writer factories."""
        return {
            "path": self.path,
            "key": self.key,
            "shape": self.shape,
            "dtype": self.dtype,
            "voxel_size": self.voxel_size,
            "axis_order": self.axis_order,
            "t_spacing": self.t_spacing,
            "t_spacing_unit": self.t_spacing_unit,
            "semantic_type": self.semantic_type,
            "image_type": self.image_type,
            "label_name": self.label_name,
            "format_extras": dict(self.format_extras),
        }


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

    def validate_import_slicing(
        self, resolved_layout: str, slicing: str | None
    ) -> None:
        """Validate a stack-layout slice against format operation constraints.

        Most readers accept any metadata-valid slicing.  Readers whose decode
        geometry only qualifies for certain operations (for example a
        whole-plane compressed TIFF strip) override this metadata-only hook to
        refuse ineligible operations before graph construction or pixel reads.
        """
        return None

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
    unpublished staging and is safe to call on every failure path.  Using the
    writer as a context manager calls :meth:`open` on entry and
    :meth:`commit`/:meth:`abort` on exit, aborting if commit itself fails.
    """

    path: Path
    key: str | None
    shape: tuple[int, ...]
    dtype: np.dtype
    chunk_shape: tuple[int, ...]
    destination: DestinationMetadata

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
        try:
            self.open()
        except BaseException:
            self.abort()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                self.commit()
            else:
                self.abort()
        except BaseException:
            self.abort()
            raise
        else:
            # Commit publishes the output; abort is a safe no-op after a clean
            # commit and lets writers retry best-effort post-publish cleanup.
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
_BUILTIN_MODULES = (
    "panseg.io.h5",
    "panseg.io.ome_zarr_writer",
    "panseg.io.tiff_streaming",
    "panseg.io.zarr_streaming",
)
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
    """Register a streaming reader for one or more file extensions.

    Extensions may be compound suffixes such as ``.ome.zarr`` and
    ``.zarr``; dispatch picks the longest matching registered suffix of the
    path name, so registration order does not matter.
    """
    spec = ReaderSpec(
        name=str(name), extensions=_normalize_extensions(extensions), factory=factory
    )
    previous = _READER_SPECS.get(spec.name)
    if previous is not None:
        for extension in previous.extensions:
            if _READER_EXTENSIONS.get(extension) is previous:
                del _READER_EXTENSIONS[extension]
    _READER_SPECS[spec.name] = spec
    for extension in spec.extensions:
        _READER_EXTENSIONS[extension] = spec


def register_streaming_writer(
    name: str,
    factory: WriterFactory,
    *,
    formats: Sequence[str] | None = None,
) -> None:
    """Register a streaming writer for one or more export_format names.

    Writer factories are called with the keyword arguments from
    :meth:`DestinationMetadata.as_writer_kwargs`, including semantic/image
    type, resolved ``label_name`` and ``format_extras``.
    """
    spec = WriterSpec(name=str(name), factory=factory)
    previous = _WRITER_SPECS.get(spec.name.lower())
    if previous is not None:
        for existing_format, existing_spec in list(_WRITER_SPECS.items()):
            if existing_spec is previous:
                del _WRITER_SPECS[existing_format]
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
    """Resolve the registered reader spec by longest matching path suffix.

    Matching is on the path's base name against the registered suffixes from
    longest to shortest, so ``foo.ome.zarr`` prefers a reader registered for
    ``.ome.zarr`` over one registered for ``.zarr``.
    """
    _ensure_builtin_adapters()
    name = Path(path).name.lower()
    for extension in sorted(_READER_EXTENSIONS, key=len, reverse=True):
        if name.endswith(extension):
            return _READER_EXTENSIONS[extension]
    return None


def get_streaming_writer_spec(export_format: str) -> WriterSpec | None:
    """Resolve the registered writer spec for an export format name."""
    _ensure_builtin_adapters()
    return _WRITER_SPECS.get(str(export_format).lower())


def validate_local_streaming_path(path: Path | str, task_name: str) -> None:
    """Refuse remote URI-like streaming paths before ``Path`` normalizes them.

    ``Path('https://example.com/input.zarr')`` collapses the double slash to
    ``https:/...``; checking the raw argument keeps the original URL in the
    refusal reason.
    """
    from panseg.core.streaming import StreamingUnsupportedError

    raw = str(path)
    if _URI_SCHEME_PATTERN.match(raw):
        raise StreamingUnsupportedError(
            task_name,
            f"path '{raw}' is not a local path; streaming input supports local "
            "files and directory stores only (remote URLs such as http://, "
            "https:// and s3:// are not supported)",
        )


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
    validate_local_streaming_path(path, task_name)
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
    with :meth:`FormatWriter.open` after admission succeeds.  The shared
    destination contract is forwarded to the registered factory as keyword
    arguments (see :meth:`DestinationMetadata.as_writer_kwargs`).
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
    *,
    source_block_shape: Sequence[int] | None = None,
) -> da.Array:
    """Build a Dask array from a grid of region-reading delayed blocks.

    ``block_factory`` receives each region selection and must return a Dask
    delayed object whose task is top-level picklable (path/key/selection only,
    never a live format handle).  ``source_block_shape`` records the physical
    storage chunk/shard extent so downstream admission checks can refuse a
    coarse physical block even when the Dask read chunks were overridden to
    plane-aligned slices.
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

    result = da.block(_build(0, ()))
    # Explicit provenance marker for the streaming source contract: every
    # block is an independent bounded region read from a seekable backing
    # store, never a derived lazy expression that recomputes upstream work.
    result._panseg_seekable_source = "materialized-region-reader"
    if source_block_shape is not None:
        result._panseg_source_block_shape = tuple(
            int(size) for size in source_block_shape
        )
    return result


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
    "DestinationMetadata",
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
    "validate_local_streaming_path",
]
