"""Layout-qualified streaming TIFF reading and tiled OME-TIFF export.

The reader admits the first storage-eligible series of a single local TIFF
after inspecting metadata only.  Raw contiguous layouts read through a
read-only memory map on every delayed block.  Eligible tiled and stripped
layouts read through tifffile's Zarr view, whose physical chunk is the actual
tile or strip decode unit.  A layout is admitted only when that decode unit
fits the host budget and each requested operation has reasonable read
amplification.  A compressed strip covering a whole plane qualifies for plane
or timepoint reads but refuses sub-plane requests before any file read.

Delayed block tasks reopen the file by path and series index and never capture
a live TiffFile, memory map, or Zarr store, so graphs are picklable and safe
after the reader closes.

The writer exports a fresh tiled single-file OME-TIFF (BigTIFF when the
padded tiled storage plus metadata estimate requires it).  It preallocates the
tiled file in a private sibling staging file, accepts sequential tile writes in
ordered tile order, and publishes only after a successful complete commit.
Staging creation failures clean up any parent directories created for the
destination.  There is no ImageJ streaming output, append, or in-place update.
"""

from __future__ import annotations

import math
import os
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import dask.array as da
import numpy as np
import tifffile
import zarr
from dask.array.core import normalize_chunks

from panseg.io.adapters import (
    DEFAULT_CHUNK_TARGET_BYTES,
    DatasetMetadata,
    DestinationMetadata,
    FormatReader,
    FormatWriter,
    build_lazy_blocks,
    chunk_shape_bytes,
    delayed_region_reader,
    iter_chunk_regions,
    plan_contiguous_read_chunks,
    register_streaming_reader,
    register_streaming_writer,
    validate_local_streaming_path,
)
from panseg.io.tiff import (
    SUPPORTED_OME_TIFF_LAYOUTS,
    TIFF_EXTENSIONS,
    build_ome_tiff_metadata,
    check_ome_single_file,
    read_ome_time_spacing,
    read_tiff_voxel_size,
)
from panseg.io.voxelsize import VoxelSize

if TYPE_CHECKING:
    from panseg.core.streaming import WorkingSet

# Simple TIFF compression codes whose lossless decoders are part of the
# tested streaming support surface.  Other codecs (JPEG, JPEG2000, LERC,
# CCITT, WebP, ZSTD, LZMA, ...) stay outside streaming support and are
# refused from page metadata before any segment is read.
_SUPPORTED_TIFF_COMPRESSIONS = frozenset(
    {
        1,  # NONE
        5,  # LZW
        8,  # ADOBE_DEFLATE / zlib
        32946,  # DEFLATE
        32773,  # PACKBITS
    }
)

# Horizontal differencing predictor (2) is supported for integer data; the
# floating-point/other predictors require optional external codecs.
_SUPPORTED_TIFF_PREDICTORS = frozenset({1, 2})

# Grayscale photometric interpretations (MINISWHITE, MINISBLACK).
_SUPPORTED_TIFF_PHOTOMETRICS = frozenset({0, 1})

# Upper bound on decoded storage bytes per requested selection byte.
MAX_READ_AMPLIFICATION = 16

# Classic TIFF cannot address more than 4 GiB; exports whose conservative
# on-disk estimate reaches this bound use BigTIFF.  Kept as module constants so
# tests can lower the threshold or exercise the classic limit directly.
CLASSIC_TIFF_MAX_BYTES = 4 * 1024 * 1024 * 1024 - 1
BIGTIFF_THRESHOLD_BYTES = CLASSIC_TIFF_MAX_BYTES

# Conservative classic-TIFF metadata reserve included in the BigTIFF estimate:
# fixed header/OME-XML/IFD reserve, per-page IFD reserve, and per-tile offset /
# byte-count table reserve.
_BIGTIFF_FIXED_OVERHEAD_BYTES = 64 * 1024
_BIGTIFF_PER_PAGE_OVERHEAD_BYTES = 16 * 1024
_BIGTIFF_PER_TILE_OVERHEAD_BYTES = 64

# Tiled TIFF tile dimensions must be multiples of 16.
_MIN_TILE = 16
_MAX_TILE = 256


def _streaming_unsupported(task_name: str, reason: str):
    from panseg.core.streaming import StreamingUnsupportedError

    return StreamingUnsupportedError(task_name, reason)


def _squeezed_indices(shape: Sequence[int]) -> tuple[int, ...]:
    return tuple(index for index, size in enumerate(shape) if size == 1)


def _squeeze_axes(values: Sequence[Any], dropped: Sequence[int]) -> tuple[Any, ...]:
    dropped_set = set(dropped)
    return tuple(
        value for index, value in enumerate(values) if index not in dropped_set
    )


def _expand_selection(
    selection: tuple[slice | int, ...],
    raw_ndim: int,
    dropped: Sequence[int],
) -> tuple[slice | int, ...]:
    """Insert integer 0 for squeezed singleton storage axes."""
    if len(selection) > raw_ndim:
        raise IndexError(
            f"selection has {len(selection)} axes for TIFF series with {raw_ndim}"
        )
    padded = tuple(selection) + (slice(None),) * (raw_ndim - len(selection))
    dropped_set = set(dropped)
    expanded: list[slice | int] = []
    metadata_index = 0
    for raw_axis in range(raw_ndim):
        if raw_axis in dropped_set:
            expanded.append(0)
        else:
            expanded.append(padded[metadata_index])
            metadata_index += 1
    return tuple(expanded)


def _copy_native_byte_order(values: Any) -> np.ndarray:
    """Copy values into an owned array with native byte order."""
    result = np.array(values, copy=True)
    native_dtype = result.dtype.newbyteorder("=")
    if result.dtype != native_dtype:
        result = result.astype(native_dtype, copy=False)
    return result


def read_tiff_memmap_region(
    path: str, series_index: int, selection: tuple[slice | int, ...]
) -> np.ndarray:
    """Read one region of a raw contiguous TIFF through a fresh memory map.

    Module-level so the Dask delayed task is picklable and contains no live
    handle.  The memory map is opened read-only per call, the requested region
    is copied into an owned native-byte-order array matching the declared
    metadata dtype, and the mapping is closed before return.
    """
    array: Any = tifffile.memmap(path, series=series_index, level=0, mode="r")
    try:
        result = _copy_native_byte_order(array[selection])
    finally:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            try:
                mapping.close()
            except Exception:  # noqa: BLE001
                pass
    return result


def read_tiff_zarr_region(
    path: str, series_index: int, selection: tuple[slice | int, ...]
) -> np.ndarray:
    """Read one region through tifffile's Zarr view, reopening the file."""
    with tifffile.TiffFile(path) as tiff:
        store = tiff.aszarr(series=series_index, level=0, maxworkers=1)
        try:
            array = zarr.open(store, mode="r")
            if not isinstance(array, zarr.Array):
                raise ValueError("TIFF Zarr view did not produce a Zarr array")
            return _copy_native_byte_order(array[selection])
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass


def read_tiff_block(
    path: str,
    series_index: int,
    raw_ndim: int,
    dropped_axes: tuple[int, ...],
    backend: str,
    selection: tuple[slice | int, ...],
) -> np.ndarray:
    """Delayed block reader mapping squeezed-axis selections to storage axes."""
    storage_selection = _expand_selection(selection, raw_ndim, dropped_axes)
    if backend == "memmap":
        return read_tiff_memmap_region(path, series_index, storage_selection)
    return read_tiff_zarr_region(path, series_index, storage_selection)


def _validate_series_geometry(
    base_series: Any, series_index: int
) -> tuple[str | None, dict[str, Any]]:
    """Validate one series' page geometry/codecs; return refusal reason or info."""
    keyframe = base_series.keyframe
    if keyframe is None:
        return f"series {series_index} has no keyframe", {}
    if base_series.dtype is None:
        return f"series {series_index} has no supported dtype", {}
    if getattr(base_series, "transform", None) is not None:
        return f"series {series_index} requires an unsupported TIFF transform", {}
    if getattr(base_series, "is_multifile", False):
        return f"series {series_index} is a multi-file TIFF series", {}
    if getattr(keyframe, "is_virtual", False):
        return f"series {series_index} uses a virtual TIFF page layout", {}
    if len(keyframe.shape) != 2:
        return (
            f"series {series_index} page shape {tuple(keyframe.shape)} is not a "
            "2D grayscale page layout",
            {},
        )
    if int(keyframe.samplesperpixel) != 1:
        return (
            f"series {series_index} has {int(keyframe.samplesperpixel)} samples "
            "per pixel; streaming TIFF supports grayscale pages with one sample",
            {},
        )
    if int(keyframe.photometric) not in _SUPPORTED_TIFF_PHOTOMETRICS:
        return (
            f"series {series_index} has unsupported photometric "
            f"{int(keyframe.photometric)}; only grayscale TIFF layouts stream",
            {},
        )
    if int(keyframe.planarconfig) not in (1, 2):
        return (
            f"series {series_index} has invalid planar configuration "
            f"{int(keyframe.planarconfig)}",
            {},
        )
    if int(keyframe.fillorder) != 1:
        return (
            f"series {series_index} has unsupported fill order "
            f"{int(keyframe.fillorder)}",
            {},
        )
    if getattr(keyframe, "is_subsampled", False):
        return f"series {series_index} uses unsupported TIFF subsampling", {}
    compression = int(keyframe.compression)
    if compression not in _SUPPORTED_TIFF_COMPRESSIONS:
        return (
            f"series {series_index} uses unsupported TIFF compression/filter "
            f"{compression}; supported codecs are uncompressed, LZW, "
            "Deflate/zlib and PackBits",
            {},
        )
    predictor = int(keyframe.predictor)
    if predictor not in _SUPPORTED_TIFF_PREDICTORS:
        return (
            f"series {series_index} uses unsupported TIFF predictor {predictor}",
            {},
        )
    expected_bits = int(base_series.dtype.itemsize) * 8
    if int(keyframe.bitspersample) != expected_bits:
        return (
            f"series {series_index} has unsupported packed sample width "
            f"{int(keyframe.bitspersample)} for dtype {base_series.dtype}",
            {},
        )

    pages = base_series.pages
    if not pages:
        return f"series {series_index} has no pages", {}
    keyframes: dict[int, Any] = {}
    for page in pages:
        if page is None or page.keyframe is None:
            return f"series {series_index} has an incomplete page", {}
        page_keyframe = page.keyframe
        keyframes[id(page_keyframe)] = page_keyframe

    reference = keyframe
    for candidate in keyframes.values():
        if (
            tuple(candidate.shape) != tuple(reference.shape)
            or candidate.dtype != reference.dtype
            or tuple(candidate.chunks) != tuple(reference.chunks)
            or bool(candidate.is_tiled) != bool(reference.is_tiled)
            or int(candidate.compression) != int(reference.compression)
            or int(candidate.predictor) != int(reference.predictor)
            or int(candidate.photometric) != int(reference.photometric)
            or int(candidate.samplesperpixel) != int(reference.samplesperpixel)
            or int(candidate.planarconfig) != int(reference.planarconfig)
        ):
            return (
                f"series {series_index} has non-uniform page geometry or "
                "compression between frames",
                {},
            )

    chunks = tuple(int(size) for size in reference.chunks)
    if (
        len(chunks) != 2
        or any(size <= 0 for size in chunks)
        or any(int(size) <= 0 for size in base_series.shape)
    ):
        return (
            f"series {series_index} has invalid tile/strip geometry {chunks}",
            {},
        )

    is_tiled = bool(reference.is_tiled)
    if not is_tiled and int(reference.rowsperstrip) <= 0:
        return f"series {series_index} has no strip or tile geometry", {}

    memmap = (
        base_series.dataoffset is not None
        and bool(reference.is_memmappable)
        and int(reference.compression) == 1
    )
    return None, {
        "keyframe": reference,
        "compression": compression,
        "is_tiled": is_tiled,
        "chunks": chunks,
        "memmap": memmap,
        "series": base_series,
    }


class TiffStreamingReader(FormatReader):
    """Streaming TIFF reader admitted by actual layout geometry.

    Metadata is read and the winning series and storage backend are selected
    in a short-lived ``TiffFile`` context that is closed before construction
    returns.  Region reads and delayed blocks reopen the file by path and
    series index.

    A compressed strip that covers a whole plane accepts whole-plane and
    timepoint operations; ``read_region`` refuses sub-plane selections before
    any read and ``lazy_array`` refuses read chunks that split a plane.  Dask
    slicing of an already-built lazy array decodes the intersecting whole
    planes and applies the slice to the decoded block.
    """

    def __init__(
        self,
        path: Path | str,
        key: str | None = None,
        *,
        task_name: str = "TIFF streaming reader",
        layout: str | None = None,
    ):
        from panseg.core.streaming import WorkingSet, host_memory_budget

        validate_local_streaming_path(path, task_name)
        self.path = Path(path)
        self.key = None if key == "" else key
        self.task_name = task_name
        if self.path.suffix.lower() not in {
            extension if extension.startswith(".") else "." + extension
            for extension in TIFF_EXTENSIONS
        }:
            raise _streaming_unsupported(
                task_name,
                f"file '{self.path.name}' is not a TIFF file "
                f"(supported extensions: {TIFF_EXTENSIONS})",
            )
        if not self.path.exists():
            raise _streaming_unsupported(task_name, f"TIFF file not found: {self.path}")
        if not self.path.is_file():
            raise _streaming_unsupported(
                task_name, f"'{self.path}' is not a local TIFF file"
            )

        budget = host_memory_budget()
        try:
            check_ome_single_file(self.path)
        except ValueError as error:
            raise _streaming_unsupported(task_name, str(error)) from error
        except Exception as error:  # noqa: BLE001
            raise _streaming_unsupported(
                task_name,
                f"cannot read TIFF metadata from '{self.path.name}': {error}",
            ) from error

        selected: dict[str, Any] | None = None
        reasons: list[str] = []
        try:
            with tifffile.TiffFile(self.path) as tiff:
                if not tiff.series:
                    raise _streaming_unsupported(
                        task_name,
                        f"TIFF file '{self.path.name}' has no image series",
                    )
                for series_index, series in enumerate(tiff.series):
                    try:
                        base_series = series.levels[0]
                    except Exception as error:  # noqa: BLE001
                        reasons.append(
                            f"series {series_index}: cannot resolve base level "
                            f"({error})"
                        )
                        continue
                    refusal, info = _validate_series_geometry(base_series, series_index)
                    if refusal is not None:
                        reasons.append(refusal)
                        continue

                    dtype = np.dtype(base_series.dtype)
                    if dtype.kind not in "biufc":
                        reasons.append(
                            f"series {series_index}: unsupported dtype {dtype}; "
                            "numeric image dtypes are required"
                        )
                        continue

                    if info["memmap"]:
                        raw_shape = tuple(int(size) for size in base_series.shape)
                        dropped = _squeezed_indices(raw_shape)
                        metadata_shape = _squeeze_axes(raw_shape, dropped)
                        if not metadata_shape or any(
                            size <= 0 for size in metadata_shape
                        ):
                            reasons.append(
                                f"series {series_index}: shape {raw_shape} must "
                                "have positive extents"
                            )
                            continue
                        read_block_shape = plan_contiguous_read_chunks(
                            metadata_shape, dtype, budget_bytes=budget
                        )
                        block_bytes = chunk_shape_bytes(read_block_shape, dtype)
                        if block_bytes > budget:
                            reasons.append(
                                f"series {series_index}: the smallest contiguous "
                                f"TIFF read block needs {block_bytes} bytes "
                                f"(block shape {read_block_shape}), which exceeds "
                                f"the host memory budget of {budget} bytes"
                            )
                            continue
                        selected = {
                            "series_index": series_index,
                            "raw_shape": raw_shape,
                            "metadata_shape": metadata_shape,
                            "dropped": dropped,
                            "dtype": dtype,
                            "backend": "memmap",
                            "storage_layout": "contiguous",
                            "chunks": None,
                            "metadata_chunks": None,
                            "read_chunk_shape": read_block_shape,
                            "working_bytes": block_bytes,
                            "unit_name": "TIFF contiguous read block",
                            "compression": info["compression"],
                            "is_tiled": False,
                            "is_plane_only": False,
                            "series_axes": tuple(str(ax) for ax in series.axes)
                            if tiff.ome_metadata is not None
                            else None,
                            "has_ome": tiff.ome_metadata is not None,
                        }
                        break

                    # tifffile Zarr view (tiled or stripped layout).
                    try:
                        store = tiff.aszarr(series=series_index, level=0, maxworkers=1)
                        try:
                            zarr_array = zarr.open(store, mode="r")
                            if not isinstance(zarr_array, zarr.Array):
                                raise ValueError(
                                    "TIFF Zarr view did not produce a Zarr array"
                                )
                            raw_shape = tuple(int(size) for size in zarr_array.shape)
                            raw_chunks = tuple(int(size) for size in zarr_array.chunks)
                        finally:
                            close = getattr(store, "close", None)
                            if close is not None:
                                close()
                    except Exception as error:  # noqa: BLE001
                        reasons.append(
                            f"series {series_index}: cannot create tifffile Zarr "
                            f"view ({error})"
                        )
                        continue

                    if len(raw_shape) != len(base_series.shape) or any(
                        int(size) <= 0 for size in raw_chunks
                    ):
                        reasons.append(
                            f"series {series_index}: invalid Zarr view geometry "
                            f"shape {raw_shape} chunks {raw_chunks}"
                        )
                        continue
                    dropped = _squeezed_indices(raw_shape)
                    metadata_shape = _squeeze_axes(raw_shape, dropped)
                    metadata_chunks = _squeeze_axes(raw_chunks, dropped)
                    if (
                        not metadata_shape
                        or len(metadata_chunks) != len(metadata_shape)
                        or any(size <= 0 for size in metadata_shape)
                    ):
                        reasons.append(
                            f"series {series_index}: shape {raw_shape} must have "
                            "positive extents"
                        )
                        continue
                    decode_bytes = chunk_shape_bytes(raw_chunks, dtype)
                    if decode_bytes > budget:
                        kind = "tile" if info["is_tiled"] else "strip"
                        reasons.append(
                            f"series {series_index}: decoded TIFF {kind} needs "
                            f"{decode_bytes} bytes (chunk shape "
                            f"{metadata_chunks}), which exceeds the host memory "
                            f"budget of {budget} bytes"
                        )
                        continue
                    keyframe = info["keyframe"]
                    plane_only = (
                        not info["is_tiled"]
                        and int(info["compression"]) != 1
                        and int(info["chunks"][0]) >= int(keyframe.shape[0])
                    )
                    read_chunk_shape = tuple(
                        max(1, min(int(size), int(chunk)))
                        for size, chunk in zip(metadata_shape, metadata_chunks)
                    )
                    kind = "tile" if info["is_tiled"] else "strip"
                    selected = {
                        "series_index": series_index,
                        "raw_shape": raw_shape,
                        "metadata_shape": metadata_shape,
                        "dropped": dropped,
                        "dtype": dtype,
                        "backend": "zarr",
                        "storage_layout": "tiled" if info["is_tiled"] else "stripped",
                        "chunks": raw_chunks,
                        "metadata_chunks": tuple(int(x) for x in metadata_chunks),
                        "read_chunk_shape": read_chunk_shape,
                        "working_bytes": decode_bytes,
                        "unit_name": f"TIFF decoded {kind}",
                        "compression": info["compression"],
                        "is_tiled": info["is_tiled"],
                        "is_plane_only": plane_only,
                        "series_axes": tuple(str(ax) for ax in series.axes)
                        if tiff.ome_metadata is not None
                        else None,
                        "has_ome": tiff.ome_metadata is not None,
                    }
                    break
        except tifffile.TiffFileError as error:
            raise _streaming_unsupported(
                task_name,
                f"cannot read TIFF metadata from '{self.path.name}': {error}",
            ) from error

        if selected is None:
            detail = "; ".join(reasons) if reasons else "no image series found"
            raise _streaming_unsupported(
                task_name,
                f"no eligible streaming TIFF series in '{self.path.name}': {detail}",
            )

        self.series_index = int(selected["series_index"])
        self._raw_shape = tuple(selected["raw_shape"])
        self._dropped_axes = tuple(selected["dropped"])
        self._backend = str(selected["backend"])
        self.storage_layout = str(selected["storage_layout"])
        self._metadata_chunks = selected["metadata_chunks"]
        self._chunks = selected["chunks"]
        self._read_chunk_shape = tuple(int(x) for x in selected["read_chunk_shape"])
        self.compression = int(selected["compression"])
        self.is_tiled = bool(selected["is_tiled"])
        self.is_plane_only = bool(selected["is_plane_only"])
        self._working_bytes = int(selected["working_bytes"])
        self._working_set = WorkingSet(
            unit_name=str(selected["unit_name"]),
            decoded_input=self._working_bytes,
        )
        self._budget = budget
        metadata_shape = tuple(selected["metadata_shape"])

        axis_order: str | None = None
        if selected["has_ome"]:
            series_axes = selected["series_axes"]
            raw_axes = list(series_axes) if series_axes is not None else []
            if len(raw_axes) == len(self._raw_shape) and all(
                axis in "TCZYX" for axis in raw_axes
            ):
                squeezed_axes = _squeeze_axes(raw_axes, self._dropped_axes)
                if len(squeezed_axes) == len(metadata_shape):
                    axis_order = "".join(str(axis) for axis in squeezed_axes)
        if axis_order is not None and len(axis_order) != len(metadata_shape):
            axis_order = None

        try:
            voxel_size = read_tiff_voxel_size(self.path)
            t_spacing, t_unit = read_ome_time_spacing(self.path)
        except Exception as error:  # noqa: BLE001
            raise _streaming_unsupported(
                task_name,
                f"cannot read TIFF metadata in '{self.path.name}': {error}",
            ) from error

        self.metadata = DatasetMetadata(
            shape=metadata_shape,
            dtype=np.dtype(selected["dtype"]),
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_unit=t_unit,
        )
        if layout is not None:
            self.layout = self.resolve_layout(layout, task_name=task_name)
        elif axis_order:
            self.layout = self.resolve_layout(None, task_name=task_name)
        else:
            self.layout = None

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def uses_memmap(self) -> bool:
        return self._backend == "memmap"

    @property
    def storage_chunk_shape(self) -> tuple[int, ...] | None:
        return self._metadata_chunks

    @property
    def read_chunk_shape(self) -> tuple[int, ...]:
        return self._read_chunk_shape

    def working_set(self) -> WorkingSet:
        return self._working_set

    def _normalize_selection(
        self, selection: tuple[slice | int, ...]
    ) -> tuple[slice | int, ...]:
        if not isinstance(selection, tuple):
            selection = (selection,)
        return tuple(selection) + (slice(None),) * (
            len(self.metadata.shape) - len(selection)
        )

    def _selection_lengths(
        self, selection: tuple[slice | int, ...]
    ) -> list[int] | None:
        lengths: list[int] = []
        for entry, extent in zip(selection, self.metadata.shape):
            if isinstance(entry, slice):
                start, stop, step = entry.indices(extent)
                lengths.append(len(range(start, stop, step)))
            elif isinstance(entry, (int, np.integer)):
                value = int(entry)
                if value < 0:
                    value += extent
                if not 0 <= value < extent:
                    return None
                lengths.append(1)
            else:
                return None
        return lengths

    def _covers_full_extent(self, selection: tuple[slice | int, ...]) -> bool:
        for entry, extent in zip(selection, self.metadata.shape):
            if not isinstance(entry, slice):
                return False
            start, stop, step = entry.indices(extent)
            if step != 1 or start != 0 or stop != extent:
                return False
        return True

    def _covers_full_plane(self, selection: tuple[slice | int, ...]) -> bool:
        ndim = len(self.metadata.shape)
        for axis in (ndim - 2, ndim - 1):
            entry = selection[axis]
            extent = self.metadata.shape[axis]
            if isinstance(entry, slice):
                start, stop, step = entry.indices(extent)
                if len(range(start, stop, step)) != extent:
                    return False
            elif isinstance(entry, (int, np.integer)):
                value = int(entry)
                if value < 0:
                    value += extent
                if not 0 <= value < extent or extent != 1:
                    return False
            else:
                return False
        return True

    def validate_import_slicing(
        self, resolved_layout: str, slicing: str | None
    ) -> None:
        if not self.is_plane_only or slicing is None:
            return
        from panseg.core.image import _parse_slicing

        entries = _parse_slicing(slicing)
        ndim = len(self.metadata.shape)
        if len(entries) > ndim:
            return
        for axis in (ndim - 2, ndim - 1):
            if axis >= len(entries):
                continue
            entry = entries[axis]
            extent = self.metadata.shape[axis]
            if isinstance(entry, int):
                if extent != 1:
                    raise _streaming_unsupported(
                        self.task_name,
                        f"TIFF '{self.path.name}' stores each compressed strip "
                        "as a whole plane; slicing a spatial axis to an index is "
                        "a sub-plane read and is not supported in streaming mode",
                    )
            elif isinstance(entry, slice):
                start, stop, step = entry.indices(extent)
                if len(range(start, stop, step)) != extent:
                    raise _streaming_unsupported(
                        self.task_name,
                        f"TIFF '{self.path.name}' stores each compressed strip "
                        "as a whole plane; spatial slicing is a sub-plane read "
                        "and is not supported in streaming mode, select whole "
                        "planes or timepoints instead",
                    )

    def _decoded_bytes_for_selection(self, selection: tuple[slice | int, ...]) -> int:
        chunks = self._metadata_chunks
        if chunks is None:
            return 0
        footprint = 1
        for axis, (entry, extent, chunk) in enumerate(
            zip(selection, self.metadata.shape, chunks)
        ):
            if isinstance(entry, slice):
                start, stop, step = entry.indices(extent)
                count = len(range(start, stop, step))
                if count == 0:
                    continue
                last = start + (count - 1) * step
                low_index = min(start, last) // chunk
                high_index = max(start, last) // chunk
            elif isinstance(entry, (int, np.integer)):
                value = int(entry)
                if value < 0:
                    value += extent
                if not 0 <= value < extent:
                    continue
                low_index = high_index = value // chunk
            else:
                continue
            # In-bounds bytes of every touched storage chunk: an edge tile or
            # strip extending past the dataset has only its in-bounds extent
            # counted, so unavoidable padded edge decodes are not treated as
            # excessive amplification.
            low_start = low_index * chunk
            high_stop = min((high_index + 1) * chunk, extent)
            footprint *= max(0, high_stop - low_start)
        return int(footprint) * self.metadata.dtype.itemsize

    def read_region(self, selection: tuple[slice | int, ...]) -> np.ndarray:
        from panseg.core.streaming import host_memory_budget

        selection = self._normalize_selection(selection)
        budget = host_memory_budget()
        self._budget = budget
        if self._working_bytes > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"{self._working_set.unit_name} of '{self.path.name}' needs "
                f"{self._working_bytes} bytes, which exceeds the host memory "
                f"budget of {budget} bytes",
            )
        lengths = self._selection_lengths(selection)
        requested = (
            max(1, int(np.prod(lengths)) * self.metadata.dtype.itemsize)
            if lengths is not None
            else 1
        )
        if requested > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"requested TIFF read region of '{self.path.name}' needs "
                f"{requested} bytes, which exceeds the host memory budget of "
                f"{budget} bytes",
            )
        if self._backend == "zarr":
            if self.is_plane_only and not self._covers_full_plane(selection):
                raise _streaming_unsupported(
                    self.task_name,
                    f"TIFF '{self.path.name}' stores each compressed strip as a "
                    "whole plane; sub-plane reads are not supported in streaming "
                    "mode, request whole planes or timepoints instead",
                )
            decoded = self._decoded_bytes_for_selection(selection)
            if (
                lengths is not None
                and not self._covers_full_extent(selection)
                and decoded > requested * MAX_READ_AMPLIFICATION
            ):
                raise _streaming_unsupported(
                    self.task_name,
                    f"requested TIFF read region of '{self.path.name}' would "
                    f"decode {decoded} bytes for {requested} requested bytes "
                    f"(amplification exceeds {MAX_READ_AMPLIFICATION}x); request "
                    "tile- or strip-aligned regions instead",
                )
        storage_selection = _expand_selection(
            selection, len(self._raw_shape), self._dropped_axes
        )
        if self._backend == "memmap":
            return read_tiff_memmap_region(
                str(self.path), self.series_index, storage_selection
            )
        return read_tiff_zarr_region(
            str(self.path), self.series_index, storage_selection
        )

    def _validate_lazy_chunks(self, chunks) -> None:
        from panseg.core.streaming import host_memory_budget

        try:
            normalized = normalize_chunks(
                chunks, shape=self.metadata.shape, dtype=self.metadata.dtype
            )
        except (TypeError, ValueError) as error:
            raise _streaming_unsupported(
                self.task_name,
                f"invalid TIFF read chunks {chunks!r} for shape "
                f"{self.metadata.shape}: {error}",
            ) from error
        budget = host_memory_budget()
        self._budget = budget
        if self._working_bytes > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"{self._working_set.unit_name} of '{self.path.name}' needs "
                f"{self._working_bytes} bytes, which exceeds the host memory "
                f"budget of {budget} bytes",
            )
        max_block_shape = tuple(max(lengths) for lengths in normalized)
        block_bytes = chunk_shape_bytes(max_block_shape, self.metadata.dtype)
        if block_bytes > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"requested TIFF read block of '{self.path.name}' needs "
                f"{block_bytes} bytes (block shape {max_block_shape}), which "
                f"exceeds the host memory budget of {budget} bytes",
            )

        if self._backend != "zarr":
            return

        ndim = len(self.metadata.shape)
        if self.is_plane_only:
            for axis in (ndim - 2, ndim - 1):
                if len(normalized[axis]) > 1:
                    raise _streaming_unsupported(
                        self.task_name,
                        f"requested TIFF read chunks {chunks!r} split the spatial "
                        f"plane on axis {axis}; compressed whole-plane strips "
                        "only support plane or timepoint reads in streaming mode",
                    )

        metadata_chunks = self._metadata_chunks
        assert metadata_chunks is not None
        boundary_label = "tile" if self.storage_layout == "tiled" else "strip"
        for axis, (lengths, boundary) in enumerate(zip(normalized, metadata_chunks)):
            start = 0
            for length in lengths:
                stop = start + length
                if start // boundary != (stop - 1) // boundary:
                    raise _streaming_unsupported(
                        self.task_name,
                        f"requested TIFF read chunk override {chunks!r} spans "
                        f"multiple storage {boundary_label}s on axis {axis}: "
                        f"block [{start}, {stop}) crosses {boundary_label} size "
                        f"{boundary}; read blocks must stay within storage "
                        f"{boundary_label} shape {metadata_chunks}",
                    )
                start = stop

        # Each aligned block intersects one storage tile/strip.  Refuse block
        # plans whose decoded storage unit is unreasonably larger than a
        # block request.
        unique_lengths = []
        for lengths in normalized:
            nominal = max(lengths)
            effective = list(lengths)
            if len(effective) > 1 and effective[-1] < nominal:
                # A truncated trailing block lands on an edge tile/strip; the
                # decode unit is unavoidable there and is budget-checked above.
                effective = effective[:-1]
            unique_lengths.append(sorted(set(effective)))
        for candidate in np.ndindex(*[len(values) for values in unique_lengths]):
            block_shape = tuple(
                unique_lengths[axis][index] for axis, index in enumerate(candidate)
            )
            requested = chunk_shape_bytes(block_shape, self.metadata.dtype)
            if (
                tuple(block_shape) != tuple(self.metadata.shape)
                and self._working_bytes > requested * MAX_READ_AMPLIFICATION
            ):
                raise _streaming_unsupported(
                    self.task_name,
                    f"requested TIFF read chunks {chunks!r} would decode "
                    f"{self._working_bytes} bytes for {max(requested, 1)} "
                    f"requested bytes per block (amplification exceeds "
                    f"{MAX_READ_AMPLIFICATION}x); request tile- or strip-aligned "
                    "blocks instead",
                )

    def lazy_array(
        self, *, chunks: tuple[int, ...] | Sequence[int] | None = None
    ) -> da.Array:
        chosen_chunks = self._read_chunk_shape if chunks is None else chunks
        self._validate_lazy_chunks(chosen_chunks)
        return build_lazy_blocks(
            self.metadata.shape,
            self.metadata.dtype,
            chosen_chunks,
            delayed_region_reader(
                read_tiff_block,
                str(self.path),
                self.series_index,
                len(self._raw_shape),
                self._dropped_axes,
                self._backend,
            ),
        )

    def close(self) -> None:
        # Every operation opens and closes its own short-lived handle.
        return None


def _create_staging_file(directory: Path, target_name: str) -> Path:
    """Create an exclusive empty staging file with normal umask permissions."""
    while True:
        candidate = directory / f".{target_name}.{secrets.token_hex(8)}.staging"
        try:
            fd = os.open(candidate, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        try:
            os.close(fd)
        except BaseException:
            try:
                candidate.unlink()
            except OSError:
                pass
            raise
        return candidate


def _fresh_destination_error(task_name: str, path: Path) -> Exception:
    return _streaming_unsupported(
        task_name,
        f"streaming export requires a fresh destination; '{path}' already exists",
    )


def _tile_dimension(extent: int) -> int:
    if extent < _MIN_TILE:
        return _MIN_TILE
    limit = min(int(extent), _MAX_TILE)
    value = _MIN_TILE
    while value * 2 <= limit:
        value *= 2
    return value


def _plan_tile_shape(
    shape: Sequence[int], dtype: np.dtype, budget_bytes: int
) -> tuple[int, int]:
    tile_h = _tile_dimension(shape[-2])
    tile_w = _tile_dimension(shape[-1])
    target_bytes = max(1, min(max(budget_bytes // 2, 1), DEFAULT_CHUNK_TARGET_BYTES))
    while chunk_shape_bytes((tile_h, tile_w), dtype) > target_bytes and (
        tile_h > _MIN_TILE or tile_w > _MIN_TILE
    ):
        if tile_h >= tile_w and tile_h > _MIN_TILE:
            tile_h //= 2
        elif tile_w > _MIN_TILE:
            tile_w //= 2
        else:
            tile_h //= 2
    return tile_h, tile_w


def _estimate_tiff_file_bytes(
    page_count: int, tiles_per_page: int, tile_bytes: int
) -> int:
    """Conservative on-disk byte estimate including padding and metadata."""
    padded_storage_bytes = page_count * tiles_per_page * tile_bytes
    metadata_bytes = _BIGTIFF_FIXED_OVERHEAD_BYTES + page_count * (
        _BIGTIFF_PER_PAGE_OVERHEAD_BYTES
        + tiles_per_page * _BIGTIFF_PER_TILE_OVERHEAD_BYTES
    )
    return padded_storage_bytes + metadata_bytes


def _region_key(
    selection: Sequence[slice | int], shape: Sequence[int]
) -> tuple[tuple[int, int], ...]:
    key = []
    for entry, extent in zip(selection, shape):
        if not isinstance(entry, slice):
            raise ValueError("TIFF streaming writes require slice selections")
        start, stop, step = entry.indices(extent)
        if step != 1:
            raise ValueError("TIFF streaming writes require contiguous selections")
        key.append((start, stop))
    return tuple(key)


class TiffStreamingWriter(FormatWriter):
    """Streaming tiled single-file OME-TIFF writer with private staging.

    Construction validates metadata and the fresh destination without
    touching the filesystem and plans a budget-bounded tile.  ``open`` creates
    a private sibling staging file and preallocates its tiled OME-TIFF
    directory/data layout; ``write_region`` writes complete padded tiles in
    ordered tile order; ``commit`` publishes atomically without replacing an
    existing destination; ``abort`` removes unpublished staging and is safe
    after a successful commit.
    """

    def __init__(
        self,
        path: Path | str,
        key: str | None = None,
        *,
        shape: Sequence[int],
        dtype: np.dtype | str,
        voxel_size: VoxelSize | None = None,
        axis_order: str | None = None,
        t_spacing: float | None = None,
        t_spacing_unit: str = "s",
        semantic_type: str | None = None,
        image_type: str | None = None,
        label_name: str | None = None,
        format_extras: Mapping[str, Any] | None = None,
        task_name: str = "TIFF streaming writer",
        tile_shape: Sequence[int] | None = None,
        force_bigtiff: bool = False,
    ):
        from panseg.core.streaming import WorkingSet, host_memory_budget

        self.path = Path(path)
        self.task_name = task_name
        if self.path.exists() or self.path.is_symlink():
            raise _fresh_destination_error(task_name, self.path)

        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        if any(size <= 0 for size in self.shape):
            raise _streaming_unsupported(
                task_name,
                f"TIFF dataset shape {self.shape} must have positive extents",
            )
        if self.dtype.kind not in "biufc":
            raise _streaming_unsupported(
                task_name,
                f"TIFF export dtype {self.dtype} is not a numeric image dtype",
            )
        if axis_order is None or not str(axis_order).strip():
            raise _streaming_unsupported(
                task_name,
                "Axis order is required for streaming TIFF export",
            )
        self.axis_order = str(axis_order).strip().upper()
        if self.axis_order not in SUPPORTED_OME_TIFF_LAYOUTS:
            raise _streaming_unsupported(
                task_name,
                f"layout {self.axis_order!r} is not a supported OME-TIFF layout; "
                f"supported layouts: {', '.join(SUPPORTED_OME_TIFF_LAYOUTS)}",
            )
        if len(self.axis_order) != len(self.shape):
            raise _streaming_unsupported(
                task_name,
                f"axis order {self.axis_order!r} does not match dataset shape "
                f"{self.shape}",
            )
        if (
            voxel_size is not None
            and voxel_size.voxels_size is not None
            and len(voxel_size.voxels_size) != 3
        ):
            raise _streaming_unsupported(
                task_name,
                "Voxel size must have 3 elements (z, y, x)",
            )
        if t_spacing is not None and t_spacing <= 0:
            raise _streaming_unsupported(task_name, "Time spacing must be positive")

        self.key = key
        self.voxel_size = voxel_size
        self.t_spacing = t_spacing
        self.t_spacing_unit = t_spacing_unit
        self.semantic_type = semantic_type
        self.image_type = image_type
        self.label_name = label_name
        self.format_extras = dict(format_extras or {})
        self.destination = DestinationMetadata(
            path=self.path,
            key=self.key,
            shape=self.shape,
            dtype=self.dtype,
            voxel_size=voxel_size,
            axis_order=self.axis_order,
            t_spacing=t_spacing,
            t_spacing_unit=t_spacing_unit,
            semantic_type=semantic_type,
            image_type=image_type,
            label_name=label_name,
            format_extras=self.format_extras,
        )

        budget = host_memory_budget()
        if tile_shape is not None:
            tiles = tuple(int(size) for size in tile_shape)
            if (
                len(tiles) != 2
                or any(size <= 0 for size in tiles)
                or any(size % _MIN_TILE for size in tiles)
            ):
                raise _streaming_unsupported(
                    task_name,
                    f"tile_shape {tuple(tile_shape)} must contain two positive "
                    "multiples of 16",
                )
        else:
            tiles = _plan_tile_shape(self.shape, self.dtype, budget)
        self.tile_shape: tuple[int, int] = (tiles[0], tiles[1])
        self._tile_h, self._tile_w = self.tile_shape
        self.chunk_shape = (1,) * (len(self.shape) - 2) + self.tile_shape
        tile_bytes = chunk_shape_bytes(self.tile_shape, self.dtype)
        self._tile_bytes = tile_bytes
        self._working_set = WorkingSet(
            unit_name="TIFF tile write block",
            decoded_input=tile_bytes,
            output_buffers=tile_bytes,
        )
        if self._working_set.total_bytes > budget:
            raise _streaming_unsupported(
                task_name,
                f"TIFF tile write block needs "
                f"{self._working_set.total_bytes} bytes (tile shape "
                f"{self.tile_shape}), which exceeds the host memory budget of "
                f"{budget} bytes",
            )
        if self.format_extras.get("force_bigtiff"):
            force_bigtiff = True
        n_tiles_y = math.ceil(self.shape[-2] / tiles[0])
        n_tiles_x = math.ceil(self.shape[-1] / tiles[1])
        self._tiles_per_page = n_tiles_y * n_tiles_x
        self._page_count = math.prod(self.shape[:-2]) if len(self.shape) > 2 else 1
        self._total_tiles = self._page_count * self._tiles_per_page
        self.estimated_file_bytes = _estimate_tiff_file_bytes(
            self._page_count, self._tiles_per_page, tile_bytes
        )
        classic_size_limit = min(BIGTIFF_THRESHOLD_BYTES, CLASSIC_TIFF_MAX_BYTES)
        self.use_bigtiff = bool(
            force_bigtiff or self.estimated_file_bytes > classic_size_limit
        )

        self._file: Any = None
        self._staging_path: Path | None = None
        self._created_dirs: list[Path] = []
        self._published = False
        self._tile_offsets: tuple[tuple[int, ...], ...] = ()
        self._regions_iter: Any = None
        self._expected_region: tuple[slice, ...] | None = None
        self._written_count = 0

    def working_set(self) -> WorkingSet:
        return self._working_set

    @property
    def is_open(self) -> bool:
        return self._file is not None

    @property
    def is_published(self) -> bool:
        return self._published

    @property
    def staging_path(self) -> Path | None:
        return self._staging_path

    def open(self) -> None:
        if self._file is not None:
            return
        if self._published:
            raise RuntimeError("Streaming writer has already published its output")

        missing_dirs = []
        current = self.path.parent
        while not current.exists() and current != current.parent:
            missing_dirs.append(current)
            current = current.parent
        self._created_dirs = missing_dirs
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._staging_path = _create_staging_file(self.path.parent, self.path.name)
            voxel_size = self.voxel_size if self.voxel_size is not None else VoxelSize()
            metadata, resolution = build_ome_tiff_metadata(
                self.axis_order,
                voxel_size,
                self.t_spacing,
                self.t_spacing_unit,
            )
            with tifffile.TiffWriter(
                self._staging_path, bigtiff=self.use_bigtiff, ome=True
            ) as writer:
                writer.write(
                    data=None,
                    shape=self.shape,
                    dtype=self.dtype,
                    tile=self.tile_shape,
                    photometric="minisblack",
                    metadata=metadata,
                    resolution=resolution,
                )
            with tifffile.TiffFile(self._staging_path) as tiff:
                if len(tiff.series) != 1:
                    raise RuntimeError(
                        "preallocated tiled OME-TIFF did not produce one series"
                    )
                pages = tiff.series[0].pages
                if len(pages) != self._page_count:
                    raise RuntimeError(
                        "preallocated tiled OME-TIFF page count mismatch"
                    )
                offsets = []
                for page in pages:
                    if page is None:
                        raise RuntimeError(
                            "preallocated tiled OME-TIFF has a missing page"
                        )
                    page_offsets = tuple(int(o) for o in page.dataoffsets)
                    page_counts = tuple(int(c) for c in page.databytecounts)
                    if (
                        len(page_offsets) != self._tiles_per_page
                        or len(page_counts) != self._tiles_per_page
                        or any(count != self._tile_bytes for count in page_counts)
                    ):
                        raise RuntimeError(
                            "preallocated tiled OME-TIFF tile layout mismatch"
                        )
                    offsets.append(page_offsets)
                self._tile_offsets = tuple(offsets)
            self._file = open(self._staging_path, "r+b")
            self._regions_iter = iter(iter_chunk_regions(self.shape, self.chunk_shape))
            self._expected_region = next(self._regions_iter, None)
            self._written_count = 0
        except BaseException:
            self.abort()
            raise

    def write_region(self, selection: tuple[slice, ...], block: np.ndarray) -> None:
        if self._file is None:
            raise RuntimeError("Streaming writer is not open")
        if not isinstance(selection, tuple) or len(selection) != len(self.shape):
            raise ValueError(
                f"Write selection {selection!r} does not match dataset ndim "
                f"{len(self.shape)}"
            )
        expected = self._expected_region
        if expected is None:
            raise ValueError("All tiled TIFF regions have already been written")
        expected_key = _region_key(expected, self.shape)
        actual_key = _region_key(selection, self.shape)
        if actual_key != expected_key:
            raise ValueError(
                f"Streaming tiled TIFF writes must follow ordered tile order; "
                f"expected {expected!r}, got {selection!r}"
            )
        expected_shape = tuple(stop - start for start, stop in actual_key)
        block = np.asarray(block)
        if block.shape != expected_shape:
            raise ValueError(
                f"Write block shape {block.shape} does not match region "
                f"{selection} ({expected_shape})"
            )
        if block.dtype != self.dtype:
            raise ValueError(
                f"Write block dtype {block.dtype} does not match writer dtype "
                f"{self.dtype}"
            )

        leading_key = actual_key[:-2]
        if len(self.shape) > 2:
            leading_shape = self.shape[:-2]
            page_index = int(
                np.ravel_multi_index(
                    tuple(start for start, _stop in leading_key), leading_shape
                )
            )
        else:
            page_index = 0
        y_start, _y_stop = actual_key[len(actual_key) - 2]
        x_start, _x_stop = actual_key[len(actual_key) - 1]
        tile_y = y_start // self._tile_h
        tile_x = x_start // self._tile_w
        n_tiles_x = math.ceil(cast(tuple[int, ...], self.shape)[-1] / self._tile_w)
        strile_index = tile_y * n_tiles_x + tile_x
        offset = self._tile_offsets[page_index][strile_index]

        block_h = expected_shape[len(expected_shape) - 2]
        block_w = expected_shape[len(expected_shape) - 1]
        if (block_h, block_w) == self.tile_shape:
            payload = np.ascontiguousarray(block).tobytes()
        else:
            padded = np.zeros(self.tile_shape, dtype=self.dtype)
            padded[:block_h, :block_w] = block
            payload = padded.tobytes()
        self._file.seek(offset)
        written = self._file.write(payload)
        if written != len(payload):
            raise OSError(
                f"short write to staged TIFF tile: {written} of {len(payload)} bytes"
            )
        self._written_count += 1
        self._expected_region = next(self._regions_iter, None)

    def _discard_staging(self) -> None:
        if self._staging_path is None:
            return
        try:
            self._staging_path.unlink()
        except FileNotFoundError:
            self._staging_path = None
        except OSError:
            return
        else:
            self._staging_path = None

    def commit(self) -> None:
        if self._published:
            return
        if self._file is None or self._staging_path is None:
            raise RuntimeError("Streaming writer has not been opened")
        try:
            self._file.flush()
        finally:
            self._file.close()
            self._file = None
        if self.path.exists() or self.path.is_symlink():
            self.abort()
            raise _fresh_destination_error(self.task_name, self.path)
        if self._written_count != self._total_tiles:
            self.abort()
            raise RuntimeError(
                f"staged tiled TIFF is incomplete: wrote {self._written_count} "
                f"of {self._total_tiles} tiles"
            )
        try:
            os.link(self._staging_path, self.path)
        except FileExistsError as error:
            self.abort()
            raise _fresh_destination_error(self.task_name, self.path) from error
        except OSError:
            self.abort()
            raise
        self._published = True
        self._created_dirs = []
        self._discard_staging()

    def abort(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except Exception:  # noqa: BLE001
                pass
            self._file = None
        self._discard_staging()
        for directory in self._created_dirs:
            try:
                directory.rmdir()
            except OSError:
                pass
        self._created_dirs = []


# Intuitive aliases.
TiffReader = TiffStreamingReader
TiffWriter = TiffStreamingWriter
TIFFStreamingReader = TiffStreamingReader
TIFFStreamingWriter = TiffStreamingWriter

register_streaming_reader("tiff", TIFF_EXTENSIONS, TiffStreamingReader)
register_streaming_writer("tiff", TiffStreamingWriter, formats=("tiff",))
