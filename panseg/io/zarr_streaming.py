"""Streaming readers for OME-Zarr and legacy native Zarr stores.

OME-Zarr (NGFF 0.4 and 0.5) and native Zarr input use the shared adapter seam
in :mod:`panseg.io.adapters`: opening resolves metadata without reading pixel
data, lazy blocks translate requested regions into chunk-aligned reads through
a module-level delayed task that reopens the store by path and array path, and
the decoded storage unit (chunk or shard) is admitted against the shared host
memory budget before any read.

OME-Zarr streaming resolves the selected image or label group and always reads
its base resolution (level 0); additional pyramid levels do not prevent import
and are not streamed themselves.  NGFF 0.5 arrays that declare Zarr
``dimension_names`` must agree with the multiscales axes in length and order;
mismatches are refused before reads (the eager OME-Zarr readers do not validate
``dimension_names``).  Legacy native Zarr streaming is included because the
existing key resolver and shared Zarr array reader cover it with little extra
code; there is no native Zarr streaming export.

Budget admission for lazy reads is fixed when :meth:`lazy_array` validates the
block plan (and is rechecked on every direct :meth:`read_region` call against
the current host budget).  The module-level delayed block task reopens the
store by path and does not re-run budget admission at compute time, so lowered
budgets after graph construction do not retroactively refuse already-admitted
lazy graphs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
import zarr
from clearscale import OmeZarrGroup

from panseg.io.adapters import (
    DatasetMetadata,
    FormatReader,
    build_lazy_blocks,
    chunk_shape_bytes,
    delayed_region_reader,
    register_streaming_reader,
    validate_local_streaming_path,
)
from panseg.io.ome_zarr import (
    _resolve_image_group_path,
    has_ngff_metadata,
    read_ome_zarr_axis_order,
    read_ome_zarr_time_spacing,
    read_ome_zarr_voxel_size,
)
from panseg.io.zarr import (
    _find_input_key,
    read_zarr_axis_order,
    read_zarr_time_spacing,
    read_zarr_voxel_size,
)

if TYPE_CHECKING:
    from panseg.core.streaming import WorkingSet

_SUPPORTED_NGFF_VERSIONS = ("0.4", "0.5")


def _streaming_unsupported(task_name: str, reason: str):
    from panseg.core.streaming import StreamingUnsupportedError

    return StreamingUnsupportedError(task_name, reason)


def _validate_local_zarr_store(path: Path | str, task_name: str) -> None:
    validate_local_streaming_path(path, task_name)
    local_path = Path(path)
    if not local_path.exists():
        raise _streaming_unsupported(task_name, f"Zarr store not found: {local_path}")
    if not local_path.is_dir():
        raise _streaming_unsupported(
            task_name,
            f"'{local_path}' is not a local Zarr directory store",
        )


def _validate_array_metadata(
    shape: Sequence[int], dtype: np.dtype, array_name: str, task_name: str
) -> None:
    if len(shape) == 0:
        raise _streaming_unsupported(
            task_name,
            f"Zarr array '{array_name}' is scalar; image datasets need at "
            "least one axis",
        )
    if any(int(size) <= 0 for size in shape):
        raise _streaming_unsupported(
            task_name,
            f"Zarr array '{array_name}' shape {tuple(shape)} must have positive "
            "extents",
        )
    if dtype.kind not in "biufc":
        raise _streaming_unsupported(
            task_name,
            f"Zarr array '{array_name}' has unsupported dtype {dtype}; numeric "
            "image dtypes are required",
        )


def _validate_dimension_names(
    base_array: zarr.Array,
    multiscale: Any,
    *,
    path: Path,
    group_path: str,
    base_level: str,
    task_name: str,
) -> None:
    """Refuse an NGFF array whose ``dimension_names`` disagree with its axes."""
    metadata = getattr(base_array, "metadata", None)
    dimension_names = getattr(metadata, "dimension_names", None)
    if dimension_names is None:
        return
    declared = tuple(str(name) for name in dimension_names)
    expected = tuple(str(axis) for axis in multiscale.axes)
    if declared == expected:
        return
    raise _streaming_unsupported(
        task_name,
        f"NGFF dimension_names {declared} on base level '{base_level}' of "
        f"'{group_path or '(store root)'}' in '{path.name}' do not match the "
        f"multiscales axes {expected} (length and order must agree)",
    )


def read_zarr_region(
    path: str, array_path: str, selection: tuple[slice | int, ...]
) -> np.ndarray:
    """Read one bounded region from a Zarr array by reopening the store.

    This module-level function is the Dask delayed read task.  It takes only
    plain picklable arguments (path, array path, selection) and opens a fresh
    read-only array view per block, so lazy graphs never capture a live store
    handle and delayed reads stay safe across scheduling and processes.  Budget
    admission is fixed when :meth:`_ZarrStreamingReader.lazy_array` validates
    the block plan; this task intentionally does not recheck the budget at
    compute time.
    """
    array = zarr.open_array(store=path, mode="r", path=array_path)
    if not isinstance(array, zarr.Array):
        raise ValueError(f"'{array_path}' is not a zarr.Array.")
    return np.asarray(array[selection])


class _ZarrStreamingReader(FormatReader):
    """Shared bounded reader implementation for Zarr-backed stores."""

    def __init__(
        self,
        *,
        path: Path,
        key: str | None,
        metadata: DatasetMetadata,
        array_path: str,
        storage_chunk_shape: tuple[int, ...],
        shard_shape: tuple[int, ...] | None,
        layout: str | None,
        task_name: str,
        format_label: str,
        group_label: str,
    ):
        from panseg.core.streaming import WorkingSet, host_memory_budget

        self.path = Path(path)
        self.key = key
        self.task_name = task_name
        self._format_label = format_label
        self._group_label = group_label
        self._array_path = array_path
        self.metadata = metadata
        self._storage_chunk_shape = tuple(int(size) for size in storage_chunk_shape)
        self._shard_shape = (
            None if shard_shape is None else tuple(int(size) for size in shard_shape)
        )
        self.storage_layout = "sharded" if self._shard_shape is not None else "chunked"
        # A read block must stay within the physical storage unit: the shard
        # for sharded arrays, the chunk otherwise.
        self._read_boundary_shape = (
            self._shard_shape
            if self._shard_shape is not None
            else self._storage_chunk_shape
        )
        self._read_chunk_shape = tuple(
            max(1, min(int(size), int(chunk)))
            for size, chunk in zip(metadata.shape, self._storage_chunk_shape)
        )

        budget = host_memory_budget()
        self._budget = budget
        decoded_chunk_bytes = chunk_shape_bytes(
            self._storage_chunk_shape, metadata.dtype
        )
        if decoded_chunk_bytes > budget:
            raise _streaming_unsupported(
                task_name,
                f"decoded {format_label} storage chunk of '{group_label}' needs "
                f"{decoded_chunk_bytes} bytes (chunk shape "
                f"{self._storage_chunk_shape}), which exceeds the host memory "
                f"budget of {budget} bytes",
            )
        if self._shard_shape is not None:
            decoded_shard_bytes = chunk_shape_bytes(self._shard_shape, metadata.dtype)
            if decoded_shard_bytes > budget:
                raise _streaming_unsupported(
                    task_name,
                    f"decoded {format_label} storage shard of '{group_label}' "
                    f"needs {decoded_shard_bytes} bytes (shard shape "
                    f"{self._shard_shape}, inner chunk shape "
                    f"{self._storage_chunk_shape}), which exceeds the host "
                    f"memory budget of {budget} bytes",
                )
            self._working_set = WorkingSet(
                unit_name=f"{format_label} decoded storage shard",
                decoded_input=decoded_shard_bytes,
            )
        else:
            self._working_set = WorkingSet(
                unit_name=f"{format_label} decoded storage chunk",
                decoded_input=decoded_chunk_bytes,
            )

        if layout is not None:
            self.layout = self.resolve_layout(layout, task_name=task_name)
        elif metadata.axis_order:
            self.layout = self.resolve_layout(None, task_name=task_name)
        else:
            self.layout = None

    @property
    def storage_chunk_shape(self) -> tuple[int, ...]:
        return self._storage_chunk_shape

    @property
    def shard_shape(self) -> tuple[int, ...] | None:
        return self._shard_shape

    @property
    def is_sharded(self) -> bool:
        return self._shard_shape is not None

    @property
    def read_chunk_shape(self) -> tuple[int, ...]:
        return self._read_chunk_shape

    @property
    def array_path(self) -> str:
        return self._array_path

    def working_set(self) -> WorkingSet:
        return self._working_set

    def _selection_bytes(self, selection: tuple[slice | int, ...]) -> int:
        lengths = []
        entries = selection
        for entry, extent in zip(entries, self.metadata.shape):
            if isinstance(entry, slice):
                start, stop, step = entry.indices(extent)
                lengths.append(len(range(start, stop, step)))
            elif isinstance(entry, (int, np.integer)):
                value = int(entry)
                if value < 0:
                    value += extent
                if not 0 <= value < extent:
                    # Let the actual read raise the concrete IndexError.
                    return 0
                lengths.append(1)
            else:
                return 0
        lengths.extend(self.metadata.shape[len(entries) :])
        return int(np.prod(lengths)) * self.metadata.dtype.itemsize

    def read_region(self, selection: tuple[slice | int, ...]) -> np.ndarray:
        if not isinstance(selection, tuple):
            selection = (selection,)
        from panseg.core.streaming import host_memory_budget

        budget = host_memory_budget()
        working_set_bytes = self._working_set.total_bytes
        if working_set_bytes > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"{self._working_set.unit_name} of '{self.path.name}' needs "
                f"{working_set_bytes} bytes, which exceeds the host memory "
                f"budget of {budget} bytes",
            )
        required = max(self._selection_bytes(selection), 1)
        if required > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"requested {self._format_label} read region of "
                f"'{self.path.name}' needs {required} bytes, which exceeds "
                f"the host memory budget of {budget} bytes",
            )
        return read_zarr_region(str(self.path), self._array_path, selection)

    def _validate_lazy_chunks(self, chunks) -> None:
        from panseg.core.streaming import host_memory_budget

        try:
            normalized = da.core.normalize_chunks(
                chunks, shape=self.metadata.shape, dtype=self.metadata.dtype
            )
        except (TypeError, ValueError) as error:
            raise _streaming_unsupported(
                self.task_name,
                f"invalid {self._format_label} read chunks {chunks!r} for shape "
                f"{self.metadata.shape}: {error}",
            ) from error
        budget = host_memory_budget()
        self._budget = budget
        unit_bytes = self._working_set.total_bytes
        if unit_bytes > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"{self._working_set.unit_name} of '{self.path.name}' needs "
                f"{unit_bytes} bytes, which exceeds the host memory budget of "
                f"{budget} bytes",
            )
        max_block_shape = tuple(max(lengths) for lengths in normalized)
        block_bytes = chunk_shape_bytes(max_block_shape, self.metadata.dtype)
        if block_bytes > budget:
            raise _streaming_unsupported(
                self.task_name,
                f"requested {self._format_label} read block of "
                f"'{self.path.name}' needs {block_bytes} bytes (block shape "
                f"{max_block_shape}), which exceeds the host memory budget of "
                f"{budget} bytes",
            )
        boundary_label = (
            "storage shard" if self._shard_shape is not None else "storage chunk"
        )
        for axis, (lengths, boundary) in enumerate(
            zip(normalized, self._read_boundary_shape)
        ):
            start = 0
            for length in lengths:
                stop = start + length
                if start // boundary != (stop - 1) // boundary:
                    raise _streaming_unsupported(
                        self.task_name,
                        f"requested {self._format_label} read chunk override "
                        f"{chunks!r} spans multiple {boundary_label}s on axis "
                        f"{axis}: block [{start}, {stop}) crosses "
                        f"{boundary_label} size {boundary}; read blocks must "
                        f"stay within {boundary_label} shape "
                        f"{self._read_boundary_shape}",
                    )
                start = stop

    def lazy_array(
        self, *, chunks: tuple[int, ...] | Sequence[int] | None = None
    ) -> da.Array:
        """Build the lazy block graph after validating the current budget.

        Budget admission is fixed here: the delayed read tasks do not recheck
        the host budget when the graph is later computed.
        """
        chosen_chunks = self._read_chunk_shape if chunks is None else chunks
        self._validate_lazy_chunks(chosen_chunks)
        return build_lazy_blocks(
            self.metadata.shape,
            self.metadata.dtype,
            chosen_chunks,
            delayed_region_reader(read_zarr_region, str(self.path), self._array_path),
            source_block_shape=self._read_boundary_shape,
        )

    def close(self) -> None:
        # Every operation opens and closes its own short-lived array view.
        return None


class OMEZarrStreamingReader(_ZarrStreamingReader):
    """Streaming reader for local OME-Zarr (NGFF 0.4 and 0.5) stores.

    The selected image or label group is resolved from the NGFF metadata and
    its base resolution (first multiscale dataset) is read.  Extra multiscale
    levels are reported in metadata but never prevent import or get streamed.
    """

    def __init__(
        self,
        path: Path | str,
        key: str | None = None,
        *,
        task_name: str = "OME-Zarr streaming reader",
        layout: str | None = None,
    ):
        _validate_local_zarr_store(path, task_name)
        path = Path(path)
        try:
            root, group_path = _resolve_image_group_path(path, key)
        except Exception as error:
            raise _streaming_unsupported(
                task_name,
                f"cannot resolve OME-Zarr image or label group in "
                f"'{path.name}': {error}",
            ) from error
        image_group = root[group_path] if group_path else root
        try:
            group_metadata = OmeZarrGroup.from_group(image_group)
        except Exception as error:
            raise _streaming_unsupported(
                task_name,
                f"invalid OME-Zarr metadata in '{path.name}': {error}",
            ) from error
        multiscales = group_metadata.multiscales
        if not multiscales:
            detail = ""
            if group_metadata.invalid_objects:
                detail = "; ".join(
                    str(item.error) for item in group_metadata.invalid_objects
                )
            raise _streaming_unsupported(
                task_name,
                f"'{path.name}' has no valid OME-Zarr multiscale metadata"
                + (f": {detail}" if detail else ""),
            )
        version = group_metadata.version
        if version not in _SUPPORTED_NGFF_VERSIONS:
            raise _streaming_unsupported(
                task_name,
                f"OME-Zarr version {version!r} in '{path.name}' is not supported "
                "in streaming mode; supported NGFF versions: "
                + ", ".join(_SUPPORTED_NGFF_VERSIONS),
            )

        multiscale = multiscales[0]
        multiscale_levels = tuple(str(level) for level in multiscale)
        base_level = next(iter(multiscale))
        try:
            base_array = image_group[base_level]
        except Exception as error:
            raise _streaming_unsupported(
                task_name,
                f"cannot open base level '{base_level}' of OME-Zarr image group "
                f"'{group_path or '(store root)'}' in '{path.name}': {error}",
            ) from error
        if not isinstance(base_array, zarr.Array):
            raise _streaming_unsupported(
                task_name,
                f"OME-Zarr base level '{base_level}' in '{path.name}' is not a "
                "Zarr array",
            )
        _validate_dimension_names(
            base_array,
            multiscale,
            path=path,
            group_path=group_path,
            base_level=str(base_level),
            task_name=task_name,
        )

        resolved_key = group_path or None
        try:
            axis_order = read_ome_zarr_axis_order(path, resolved_key)
            voxel_size = read_ome_zarr_voxel_size(path, resolved_key)
            t_spacing, t_unit = read_ome_zarr_time_spacing(path, resolved_key)
        except Exception as error:
            raise _streaming_unsupported(
                task_name,
                f"cannot read OME-Zarr metadata in '{path.name}': {error}",
            ) from error

        shape = tuple(int(size) for size in base_array.shape)
        dtype = np.dtype(base_array.dtype)
        _validate_array_metadata(shape, dtype, group_path or "(store root)", task_name)
        storage_chunk_shape = _array_chunk_shape(base_array, shape, task_name)
        shard_shape = _array_shard_shape(base_array, task_name)
        array_path = f"{group_path}/{base_level}" if group_path else str(base_level)

        attrs: dict[str, Any] = dict(image_group.attrs)
        ome_value = attrs.get("ome")
        ome_attrs: Mapping[str, Any] = (
            dict(ome_value) if isinstance(ome_value, Mapping) else attrs
        )
        raw_multiscales = ome_attrs.get("multiscales")
        raw_multiscale = (
            raw_multiscales[0]
            if isinstance(raw_multiscales, list)
            and raw_multiscales
            and isinstance(raw_multiscales[0], Mapping)
            else None
        )
        raw_label = ome_attrs.get("image-label")
        label_metadata = dict(raw_label) if isinstance(raw_label, Mapping) else None
        image_label = multiscale.ome.image_label
        is_label = image_label is not None
        label_source = None
        if image_label is not None and image_label.source is not None:
            label_source = str(image_label.source.path)
        acquisition_metadata = None
        if isinstance(raw_multiscale, Mapping):
            raw_acquisition = raw_multiscale.get("metadata")
            if isinstance(raw_acquisition, Mapping):
                acquisition_metadata = dict(raw_acquisition)

        metadata = DatasetMetadata(
            shape=shape,
            dtype=dtype,
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_unit=t_unit,
            is_label=is_label,
            label_metadata=label_metadata,
            acquisition_metadata=acquisition_metadata,
            ngff_version=version,
            multiscale_levels=multiscale_levels,
        )
        super().__init__(
            path=path,
            key=resolved_key,
            metadata=metadata,
            array_path=array_path,
            storage_chunk_shape=storage_chunk_shape,
            shard_shape=shard_shape,
            layout=layout,
            task_name=task_name,
            format_label="OME-Zarr",
            group_label=f"{path.name}:{group_path or '(store root)'}",
        )
        self.group_path = group_path
        self.base_level = str(base_level)
        self.multiscale_levels = multiscale_levels
        self.ngff_version = version
        self.is_label = is_label
        self.label_metadata = label_metadata
        self.label_source = label_source
        self.acquisition_metadata = acquisition_metadata
        self.multiscale_metadata = (
            dict(raw_multiscale) if isinstance(raw_multiscale, Mapping) else None
        )
        self.ngff_metadata = dict(ome_attrs)


class NativeZarrStreamingReader(_ZarrStreamingReader):
    """Streaming reader for legacy PanSeg-native Zarr stores."""

    def __init__(
        self,
        path: Path | str,
        key: str | None = None,
        *,
        task_name: str = "Zarr streaming reader",
        layout: str | None = None,
    ):
        _validate_local_zarr_store(path, task_name)
        path = Path(path)
        if not key:
            key = None
        try:
            root = zarr.open_group(store=str(path), mode="r")
            resolved_key = key if key is not None else _find_input_key(root)
            dataset = root[resolved_key]
        except Exception as error:
            raise _streaming_unsupported(
                task_name,
                f"cannot resolve Zarr array in '{path.name}': {error}",
            ) from error
        if not isinstance(dataset, zarr.Array):
            raise _streaming_unsupported(
                task_name,
                f"Zarr key '{resolved_key}' in '{path.name}' is not a Zarr array",
            )

        shape = tuple(int(size) for size in dataset.shape)
        dtype = np.dtype(dataset.dtype)
        _validate_array_metadata(shape, dtype, resolved_key, task_name)
        try:
            axis_order = read_zarr_axis_order(path, resolved_key)
            voxel_size = read_zarr_voxel_size(path, resolved_key)
            t_spacing, t_unit = read_zarr_time_spacing(path, resolved_key)
        except Exception as error:
            raise _streaming_unsupported(
                task_name,
                f"cannot read Zarr metadata in '{path.name}': {error}",
            ) from error

        storage_chunk_shape = _array_chunk_shape(dataset, shape, task_name)
        shard_shape = _array_shard_shape(dataset, task_name)
        metadata = DatasetMetadata(
            shape=shape,
            dtype=dtype,
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_unit=t_unit,
        )
        super().__init__(
            path=path,
            key=resolved_key,
            metadata=metadata,
            array_path=resolved_key,
            storage_chunk_shape=storage_chunk_shape,
            shard_shape=shard_shape,
            layout=layout,
            task_name=task_name,
            format_label="Zarr",
            group_label=f"{path.name}:{resolved_key}",
        )


def _array_chunk_shape(
    array: zarr.Array, shape: tuple[int, ...], task_name: str
) -> tuple[int, ...]:
    chunks = getattr(array, "chunks", None)
    if chunks is None:
        raise _streaming_unsupported(
            task_name,
            f"Zarr array '{array.name}' has no chunk geometry and cannot stream",
        )
    chunk_shape = tuple(int(size) for size in chunks)
    if len(chunk_shape) != len(shape) or any(size <= 0 for size in chunk_shape):
        raise _streaming_unsupported(
            task_name,
            f"Zarr array '{array.name}' has invalid chunk shape {chunk_shape} "
            f"for shape {shape}",
        )
    return chunk_shape


def _array_shard_shape(array: zarr.Array, task_name: str) -> tuple[int, ...] | None:
    shards = getattr(array, "shards", None)
    if shards is None:
        return None
    shard_shape = tuple(int(size) for size in shards)
    if any(size <= 0 for size in shard_shape):
        raise _streaming_unsupported(
            task_name,
            f"Zarr array '{array.name}' has invalid shard shape {shard_shape}",
        )
    return shard_shape


def _open_zarr_streaming_reader(
    path: Path | str,
    key: str | None = None,
    *,
    task_name: str = "Zarr streaming reader",
    layout: str | None = None,
) -> FormatReader:
    """Route ``.zarr`` stores to the OME-Zarr reader when NGFF metadata exists.

    Detection uses :func:`has_ngff_metadata`, which also recognises malformed
    NGFF metadata markers so invalid OME-Zarr stores are refused by the
    OME-Zarr reader instead of falling through to the native Zarr reader.
    """
    validate_local_streaming_path(path, task_name)
    path = Path(path)
    if has_ngff_metadata(path):
        return OMEZarrStreamingReader(path, key, task_name=task_name, layout=layout)
    return NativeZarrStreamingReader(path, key, task_name=task_name, layout=layout)


# Intuitive shorter aliases.
OMEZarrReader = OMEZarrStreamingReader
ZarrReader = NativeZarrStreamingReader

register_streaming_reader("ome_zarr", [".ome.zarr"], OMEZarrStreamingReader)
register_streaming_reader("zarr", [".zarr"], _open_zarr_streaming_reader)
