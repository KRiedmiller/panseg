from __future__ import annotations

import os
import secrets
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import dask.array as da
import h5py
import numpy as np

if TYPE_CHECKING:
    from panseg.core.streaming import WorkingSet

from panseg.io.adapters import (
    DEFAULT_CHUNK_TARGET_BYTES,
    DatasetMetadata,
    DestinationMetadata,
    FormatReader,
    FormatWriter,
    build_lazy_blocks,
    chunk_shape_bytes,
    delayed_region_reader,
    fit_chunk_shape,
    plan_contiguous_read_chunks,
    register_streaming_reader,
    register_streaming_writer,
)
from panseg.io.voxelsize import VoxelSize

# allowed h5 keys
H5_EXTENSIONS = [".hdf", ".h5", ".hd5", "hdf5"]
H5_KEYS = ["raw", "prediction", "segmentation", "labels"]

# Built-in lossless HDF5 filters accepted for streaming chunked reads.  SZIP,
# scale-offset and external/plugin filters stay outside streaming support so
# an unsupported pipeline is refused before any chunks are decoded.
_ALLOWED_H5_FILTER_IDS = frozenset(
    {
        int(h5py.h5z.FILTER_DEFLATE),
        int(h5py.h5z.FILTER_SHUFFLE),
        int(h5py.h5z.FILTER_FLETCHER32),
        int(h5py.h5z.FILTER_LZF),
    }
)


def _dataset_metadata_attrs(
    voxel_size: VoxelSize | None,
    axis_order: str | None,
    t_spacing: float | None,
    t_spacing_unit: str,
) -> dict:
    """Dataset attrs written by every PanSeg HDF5 export (eager and streaming)."""
    attrs = {}
    if voxel_size is not None and voxel_size.voxels_size is not None:
        attrs["element_size_um"] = voxel_size.voxels_size
    if axis_order is not None:
        attrs["axis_order"] = axis_order
        if "T" in axis_order and t_spacing is not None:
            attrs["t_spacing"] = t_spacing
            attrs["t_spacing_unit"] = t_spacing_unit
    return attrs


def _apply_dataset_metadata_attrs(
    dataset: h5py.Dataset,
    voxel_size: VoxelSize | None,
    axis_order: str | None,
    t_spacing: float | None,
    t_spacing_unit: str,
) -> None:
    for name, value in _dataset_metadata_attrs(
        voxel_size, axis_order, t_spacing, t_spacing_unit
    ).items():
        dataset.attrs[name] = value


def _voxel_size_from_attrs(attrs, path: Path) -> VoxelSize:
    voxel_size = attrs.get("element_size_um", None)
    if voxel_size is None:
        warnings.warn(f"Voxel size not found in {path}.")
        return VoxelSize()
    if hasattr(voxel_size, "tolist"):
        voxel_size = voxel_size.tolist()
    return VoxelSize(voxels_size=voxel_size)


def _time_spacing_from_attrs(attrs) -> tuple[float | None, str]:
    t_spacing = attrs.get("t_spacing", None)
    t_unit = str(attrs.get("t_spacing_unit", "s"))
    if t_spacing is None:
        return None, "s"
    return float(t_spacing), t_unit


def _axis_order_from_attrs(attrs) -> str | None:
    axis_order = attrs.get("axis_order", None)
    if axis_order is None:
        return None
    if isinstance(axis_order, bytes):
        return axis_order.decode("ascii")
    return str(axis_order)


def _h5_dataset_filters(dataset: h5py.Dataset) -> list[tuple[int, str]]:
    creation = dataset.id.get_create_plist()
    filters = []
    for index in range(creation.get_nfilters()):
        filter_id, _flags, _cd_values, name = creation.get_filter(index)
        if isinstance(name, bytes):
            name = name.decode("ascii", "replace")
        filters.append((int(filter_id), str(name)))
    return filters


def _create_staging_file(directory: Path, target_name: str) -> Path:
    """Create an exclusive empty staging file with normal umask permissions."""
    while True:
        candidate = directory / f".{target_name}.{secrets.token_hex(8)}.staging"
        try:
            # O_CREAT with mode 0666 lets the kernel apply the process umask
            # atomically, without mutating process-wide umask state.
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


def read_h5_region(
    path: str, key: str, selection: tuple[slice | int, ...]
) -> np.ndarray:
    """Read one bounded region from an HDF5 dataset by reopening it.

    This is a module-level function used as the Dask delayed read task.  It
    takes only plain picklable arguments (path, key, selection) and opens a
    fresh read-only handle per block, so no live dataset handle is captured in
    lazy graphs and reads stay safe across scheduling and processes.
    """
    with h5py.File(path, "r") as h5_file:
        dataset = h5_file[key]
        if not isinstance(dataset, h5py.Dataset):
            raise ValueError(f"'{key}' is not a h5py.Dataset.")
        return np.asarray(dataset[selection])


def _validate_h5_file(path: Path) -> None:
    assert path.suffix.lower() in H5_EXTENSIONS, (
        f"File extension not supported. Supported extensions: {H5_EXTENSIONS}"
    )
    assert path.exists(), f"File not found: {path}"


def _find_input_key(h5_file) -> str:
    """
    returns the first matching key in H5_KEYS or if only one dataset is found
    the key to that dataset
    """
    found_datasets = []

    def visitor_func(name, node):
        if isinstance(node, h5py.Dataset):
            found_datasets.append(name)

    h5_file.visititems(visitor_func)

    if not found_datasets:
        raise RuntimeError(f"No datasets found in '{h5_file.filename}'")

    if len(found_datasets) == 1:
        return found_datasets[0]
    else:
        for h5_key in H5_KEYS:
            if h5_key in found_datasets:
                return h5_key

        raise RuntimeError(
            f"Ambiguous datasets '{found_datasets}' in {h5_file.filename}. "
            f"panseg expects only one dataset to be present in input H5."
        )


def _get_h5_dataset(f: h5py.File, key: Optional[str] = None) -> h5py.Dataset:
    if key is None:
        key = _find_input_key(f)

    ds = f[key]
    if not isinstance(ds, h5py.Dataset):
        raise ValueError(f"'{key}' is not a h5py.Dataset.")

    return ds


def load_h5(
    path: Path,
    key: Optional[str] = None,
    slices: Optional[slice] = None,
) -> np.ndarray:
    """
    Load a dataset from a h5 file and returns some meta info about it.

    Args:
        path (Path): Path to the h5file
        key (Optional[str], optional): Optional, key of the dataset in the h5 file. Defaults to None.
        slices (Optional[slice], optional): Optional, slice to load. Defaults to None.

    Returns:
        np.ndarray: dataset as numpy array
    """

    assert path.suffix.lower() in H5_EXTENSIONS, (
        f"File extension not supported. Supported extensions: {H5_EXTENSIONS}"
    )
    assert path.exists(), f"File not found: {path}"

    with h5py.File(path, "r") as f:
        data = _get_h5_dataset(f, key)
        data = data[...] if slices is None else data[slices]

    return data


def read_h5_shape(path: Path, key: Optional[str] = None) -> tuple[int, ...]:
    """
    Load a dataset from a h5 file and returns some meta info about it.

    Args:
        path (Path): Path to the h5file
        key (Optional[str], optional): Optional, key of the dataset in the h5 file. Defaults to None.

    Returns:
        tuple[int]: shape of the dataset
    """
    with h5py.File(path, "r") as f:
        data = _get_h5_dataset(f, key)
        shape = data.shape

    return shape


def read_h5_axis_order(path: Path, key: Optional[str] = None) -> Optional[str]:
    """
    Read the axis_order attribute of a dataset written by PanSeg, e.g. "TZYX".

    Args:
        path (Path): Path to the h5file
        key (Optional[str], optional): Optional, key of the dataset in the h5 file. Defaults to None.

    Returns:
        str | None: axis order string, or None when the attribute is absent
            (older files)
    """
    with h5py.File(path, "r") as f:
        data = _get_h5_dataset(f, key)
        return _axis_order_from_attrs(data.attrs)


def read_h5_voxel_size(
    path: Path,
    key: Optional[str] = None,
) -> VoxelSize:
    """
    Load the voxel size from a h5 file.

    Args:
        path (Path): path to the h5 file
        key (Optional[str], optional): key of the dataset in the h5 file. Defaults to None.

    Returns:
        VoxelSize: voxel size of the dataset
    """
    with h5py.File(path, "r") as f:
        data = _get_h5_dataset(f, key)
        return _voxel_size_from_attrs(data.attrs, path)


def read_h5_time_spacing(
    path: Path, key: Optional[str] = None
) -> tuple[Optional[float], str]:
    """
    Read the time spacing attrs of a dataset written by PanSeg.

    The attrs are written when the exported axis order carries a time axis
    and the spacing is known. Returns (None, "s") when the attrs are absent
    (older files, unknown spacing, or no time axis).

    Args:
        path (Path): Path to the h5file
        key (Optional[str], optional): Optional, key of the dataset in the h5 file. Defaults to None.

    Returns:
        tuple: (time spacing value or None, unit string)
    """
    with h5py.File(path, "r") as f:
        data = _get_h5_dataset(f, key)
        return _time_spacing_from_attrs(data.attrs)


def create_h5(
    path: Path,
    stack: np.ndarray,
    key: str,
    voxel_size: Optional[VoxelSize] = None,
    mode: str = "a",
    axis_order: Optional[str] = None,
    t_spacing: Optional[float] = None,
    t_spacing_unit: str = "s",
) -> None:
    """
    Create a dataset inside a h5 file from a numpy array.

    Args:
        path (Path): path to the h5 file
        stack (np.ndarray): numpy array to save as dataset in the h5 file.
        key (str): key of the dataset in the h5 file.
        voxel_size (VoxelSize): voxel size of the dataset.
        mode (str): mode to open the h5 file ['w', 'a'].
        axis_order (Optional[str]): layout string of the stack (e.g. "TZYX"),
            written as the dataset attr ``axis_order``. Written on every
            PanSeg export; old readers ignore it.
        t_spacing (Optional[float]): time spacing between timepoints in
            seconds, written as the dataset attr ``t_spacing`` when the axis
            order carries a time axis. None (unknown) writes no time attrs.
        t_spacing_unit (str): unit of the time spacing, written as the
            dataset attr ``t_spacing_unit``.

    """

    if key is None:
        raise ValueError("Key is required to create a dataset in a h5 file.")

    if key == "":
        raise ValueError("Key cannot be empty to create a dataset in a h5 file.")

    with h5py.File(path, mode) as f:
        if key in f:
            del f[key]
        dataset = f.create_dataset(key, data=stack, compression="gzip")
        # save voxel_size, axis order and timing attrs
        _apply_dataset_metadata_attrs(
            dataset,
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_spacing_unit=t_spacing_unit,
        )


def list_h5_keys(path: Path) -> list[str]:
    """
    List all keys in a h5 file

    Args:
        path (Path): path to the h5 file (Path object)

    Returns:
        keys (list[str]): A list of keys in the h5 file.

    """
    _validate_h5_file(path)

    def _recursive_find_keys(f, base="/"):
        _list_keys = []
        for key, dataset in f.items():
            if isinstance(dataset, h5py.Group):
                new_base = f"{base}{key}/"
                _list_keys += _recursive_find_keys(dataset, new_base)

            elif isinstance(dataset, h5py.Dataset):
                _list_keys.append(f"{base}{key}")
        return _list_keys

    with h5py.File(path, "r") as h5_f:
        return _recursive_find_keys(h5_f)


def del_h5_key(path: Path, key: str, mode: str = "a") -> None:
    """
    helper function to delete a dataset from a h5file

    Args:
        path (Path): path to the h5 file (Path object)
        key (str): key of the dataset to delete
        mode (str): mode to open the h5 file ['r', 'r+']

    """
    _validate_h5_file(path)
    with h5py.File(path, mode) as f:
        if key in f:
            del f[key]
            f.close()


def rename_h5_key(path: Path, old_key: str, new_key: str, mode="r+") -> None:
    """
    Rename the 'old_key' dataset to 'new_key'

    Args:
        path (Path): path to the h5 file (Path object)
        old_key (str): old key name
        new_key (str): new key name
        mode (str): mode to open the h5 file ['r', 'r+']

    """
    _validate_h5_file(path)
    with h5py.File(path, mode) as f:
        if old_key in f:
            f[new_key] = f[old_key]
            del f[old_key]
            f.close()


class H5StreamingReader(FormatReader):
    """HDF5 streaming reader adapter.

    Metadata is read in one short-lived handle and the handle is closed before
    this object is returned.  Region reads (including every delayed Dask block)
    reopen the file and dataset by path and key through :func:`read_h5_region`;
    no live HDF5 dataset handle is captured in a lazy graph.
    """

    def __init__(
        self,
        path: Path | str,
        key: str | None = None,
        *,
        task_name: str = "HDF5 streaming reader",
        layout: str | None = None,
    ):
        from panseg.core.streaming import (
            StreamingUnsupportedError,
            WorkingSet,
            host_memory_budget,
        )

        self.path = Path(path)
        self.task_name = task_name
        if self.path.suffix.lower() not in {
            extension if extension.startswith(".") else "." + extension
            for extension in H5_EXTENSIONS
        }:
            raise StreamingUnsupportedError(
                task_name,
                f"file '{self.path.name}' is not an HDF5 file "
                f"(supported extensions: {H5_EXTENSIONS})",
            )
        if not self.path.exists():
            raise StreamingUnsupportedError(
                task_name, f"HDF5 file not found: {self.path}"
            )

        budget = host_memory_budget()
        with h5py.File(self.path, "r") as h5_file:
            try:
                dataset = _get_h5_dataset(h5_file, key)
            except (KeyError, ValueError, RuntimeError) as error:
                raise StreamingUnsupportedError(
                    task_name, f"cannot open HDF5 dataset: {error}"
                ) from error

            creation = dataset.id.get_create_plist()
            storage_layout_id = creation.get_layout()
            filters = _h5_dataset_filters(dataset)
            for filter_id, filter_name in filters:
                if filter_id not in _ALLOWED_H5_FILTER_IDS or not h5py.h5z.filter_avail(
                    filter_id
                ):
                    label = filter_name or f"id {filter_id}"
                    raise StreamingUnsupportedError(
                        task_name,
                        f"HDF5 dataset '{dataset.name}' uses unsupported filter "
                        f"{label!r}; streaming supports only the built-in "
                        "gzip/deflate, shuffle, fletcher32 and lzf filters",
                    )
            if dataset.is_virtual:
                raise StreamingUnsupportedError(
                    task_name,
                    f"HDF5 dataset '{dataset.name}' is a virtual dataset; "
                    "virtual layouts are not supported in streaming mode",
                )
            if storage_layout_id not in (
                h5py.h5d.CONTIGUOUS,
                h5py.h5d.CHUNKED,
            ):
                raise StreamingUnsupportedError(
                    task_name,
                    f"HDF5 dataset '{dataset.name}' has an unsupported storage "
                    "layout; only contiguous and chunked datasets stream",
                )

            shape = tuple(int(size) for size in dataset.shape)
            dtype = np.dtype(dataset.dtype)
            if len(shape) == 0:
                raise StreamingUnsupportedError(
                    task_name,
                    f"HDF5 dataset '{dataset.name}' is scalar; image datasets "
                    "need at least one axis",
                )
            if any(size <= 0 for size in shape):
                raise StreamingUnsupportedError(
                    task_name,
                    f"HDF5 dataset '{dataset.name}' shape {shape} must have "
                    "positive extents",
                )
            if dtype.kind not in "biufc":
                raise StreamingUnsupportedError(
                    task_name,
                    f"HDF5 dataset '{dataset.name}' has unsupported dtype "
                    f"{dtype}; numeric image dtypes are required",
                )
            maxshape = dataset.maxshape
            if maxshape is not None and any(
                maximum is None or maximum != size
                for maximum, size in zip(maxshape, shape)
            ):
                raise StreamingUnsupportedError(
                    task_name,
                    f"HDF5 dataset '{dataset.name}' is resizable (maxshape "
                    f"{maxshape}); streaming supports fixed-shape datasets only",
                )

            attrs = dataset.attrs
            axis_order = _axis_order_from_attrs(attrs)
            voxel_size = _voxel_size_from_attrs(attrs, self.path)
            t_spacing, t_unit = _time_spacing_from_attrs(attrs)
            self.key = dataset.name.lstrip("/")
            self._storage_chunk_shape: tuple[int, ...] | None = None
            self._filters = tuple(filters)

            if storage_layout_id == h5py.h5d.CHUNKED:
                storage_chunks = tuple(int(size) for size in dataset.chunks)
                decoded_chunk_bytes = chunk_shape_bytes(storage_chunks, dtype)
                if decoded_chunk_bytes > budget:
                    raise StreamingUnsupportedError(
                        task_name,
                        f"decoded HDF5 storage chunk of '{dataset.name}' needs "
                        f"{decoded_chunk_bytes} bytes (chunk shape "
                        f"{storage_chunks}), which exceeds the host memory "
                        f"budget of {budget} bytes",
                    )
                self.storage_layout = "chunked"
                self._storage_chunk_shape = storage_chunks
                self._read_chunk_shape = tuple(
                    max(1, min(size, chunk))
                    for size, chunk in zip(shape, storage_chunks)
                )
                # The admission working unit is the decoded storage chunk.
                self._working_set = WorkingSet(
                    unit_name="HDF5 decoded storage chunk",
                    decoded_input=decoded_chunk_bytes,
                )
            else:
                self.storage_layout = "contiguous"
                self._storage_chunk_shape = None
                self._read_chunk_shape = plan_contiguous_read_chunks(
                    shape, dtype, budget_bytes=budget
                )
                read_block_bytes = chunk_shape_bytes(self._read_chunk_shape, dtype)
                if read_block_bytes > budget:
                    raise StreamingUnsupportedError(
                        task_name,
                        f"the smallest contiguous HDF5 read block of "
                        f"'{dataset.name}' needs {read_block_bytes} bytes "
                        f"(block shape {self._read_chunk_shape}), which exceeds "
                        f"the host memory budget of {budget} bytes",
                    )
                self._working_set = WorkingSet(
                    unit_name="HDF5 contiguous read block",
                    decoded_input=read_block_bytes,
                )

        self._budget = budget
        self.metadata = DatasetMetadata(
            shape=shape,
            dtype=dtype,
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
    def is_chunked(self) -> bool:
        return self.storage_layout == "chunked"

    @property
    def storage_chunk_shape(self) -> tuple[int, ...] | None:
        return self._storage_chunk_shape

    @property
    def read_chunk_shape(self) -> tuple[int, ...]:
        return self._read_chunk_shape

    @property
    def filters(self) -> tuple[tuple[int, str], ...]:
        return self._filters

    def working_set(self) -> WorkingSet:
        return self._working_set

    def read_region(self, selection: tuple[slice | int, ...]) -> np.ndarray:
        if not isinstance(selection, tuple):
            selection = (selection,)
        key = self.key
        if key is None:
            raise RuntimeError("HDF5 reader has no resolved dataset key")
        return read_h5_region(str(self.path), key, selection)

    def _validate_lazy_chunks(self, chunks) -> None:
        from panseg.core.streaming import StreamingUnsupportedError

        try:
            normalized = da.core.normalize_chunks(
                chunks, shape=self.metadata.shape, dtype=self.metadata.dtype
            )
        except (TypeError, ValueError) as error:
            raise StreamingUnsupportedError(
                self.task_name,
                f"invalid HDF5 read chunks {chunks!r} for shape "
                f"{self.metadata.shape}: {error}",
            ) from error
        max_block_shape = tuple(max(lengths) for lengths in normalized)
        block_bytes = chunk_shape_bytes(max_block_shape, self.metadata.dtype)
        if block_bytes > self._budget:
            raise StreamingUnsupportedError(
                self.task_name,
                f"requested HDF5 read block of '{self.path.name}' needs "
                f"{block_bytes} bytes (block shape {max_block_shape}), which "
                f"exceeds the host memory budget of {self._budget} bytes",
            )
        if self._storage_chunk_shape is not None:
            for axis, (lengths, storage_chunk) in enumerate(
                zip(normalized, self._storage_chunk_shape)
            ):
                start = 0
                for length in lengths:
                    stop = start + length
                    if start // storage_chunk != (stop - 1) // storage_chunk:
                        raise StreamingUnsupportedError(
                            self.task_name,
                            f"requested HDF5 read chunk override {chunks!r} "
                            f"spans multiple storage chunks on axis {axis}: "
                            f"block [{start}, {stop}) crosses storage chunk "
                            f"size {storage_chunk}; read blocks must stay "
                            f"within storage chunk shape "
                            f"{self._storage_chunk_shape}",
                        )
                    start = stop

    def lazy_array(
        self, *, chunks: tuple[int, ...] | Sequence[int] | None = None
    ) -> da.Array:
        key = self.key
        if key is None:
            raise RuntimeError("HDF5 reader has no resolved dataset key")
        chosen_chunks = self._read_chunk_shape if chunks is None else chunks
        self._validate_lazy_chunks(chosen_chunks)
        lazy = build_lazy_blocks(
            self.metadata.shape,
            self.metadata.dtype,
            chosen_chunks,
            delayed_region_reader(read_h5_region, str(self.path), key),
            source_block_shape=self._storage_chunk_shape,
        )
        if self._storage_chunk_shape is None:
            # Contiguous datasets have no hidden physical storage chunk: a
            # region read touches only the requested selection.  Attach an
            # explicit plane-aligned marker so provenance validation can
            # distinguish a known contiguous reader from a chunked reader
            # whose runtime storage metadata was dropped by a direct Dask
            # transpose/flip/stack outside the core helpers.
            lazy._panseg_source_block_shape = tuple(
                1 if index < lazy.ndim - 2 else int(size)
                for index, size in enumerate(lazy.shape)
            )
        return lazy

    def close(self) -> None:
        # Every operation opens and closes its own short-lived handle.
        return None


class H5StreamingWriter(FormatWriter):
    """HDF5 streaming writer adapter with private staged publication.

    Construction validates the fresh destination and plans chunks without
    touching the filesystem.  ``open`` creates a private temporary HDF5 file
    and a single chunked dataset; ``write_region`` writes bounded blocks into
    that one writer; ``commit`` links the complete staged file into place;
    ``abort`` closes the handle and removes the staging file; it is also safe
    after a successful commit and retries any cleanup the commit could not
    finish without touching the published destination.
    """

    def __init__(
        self,
        path: Path | str,
        key: str | None,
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
        task_name: str = "HDF5 streaming writer",
        chunk_shape: Sequence[int] | None = None,
    ):
        from panseg.core.streaming import (
            StreamingUnsupportedError,
            WorkingSet,
            host_memory_budget,
        )

        self.path = Path(path)
        self.task_name = task_name
        if self.path.exists() or self.path.is_symlink():
            raise StreamingUnsupportedError(
                task_name,
                f"streaming export requires a fresh destination; "
                f"'{self.path}' already exists",
            )
        if key is None or not str(key).strip("/"):
            raise StreamingUnsupportedError(task_name, "Key is required for h5 format")
        self._key = str(key).strip("/")
        self.key = self._key
        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        if any(size <= 0 for size in self.shape):
            raise StreamingUnsupportedError(
                task_name,
                f"HDF5 dataset shape {self.shape} must have positive extents",
            )
        if self.dtype.kind not in "biufc":
            raise StreamingUnsupportedError(
                task_name,
                f"HDF5 export dtype {self.dtype} is not a numeric image dtype",
            )
        self.voxel_size = voxel_size
        self.axis_order = axis_order
        self.t_spacing = t_spacing
        self.t_spacing_unit = t_spacing_unit
        self.semantic_type = semantic_type
        self.image_type = image_type
        self.format_extras = dict(format_extras or {})
        self.label_name = (
            label_name
            if label_name is not None
            else self.format_extras.get("label_name")
        )
        if self.label_name is not None and "label_name" not in self.format_extras:
            self.format_extras["label_name"] = self.label_name
        self.destination = DestinationMetadata(
            path=self.path,
            key=self.key,
            shape=self.shape,
            dtype=self.dtype,
            voxel_size=voxel_size,
            axis_order=axis_order,
            t_spacing=t_spacing,
            t_spacing_unit=t_spacing_unit,
            semantic_type=semantic_type,
            image_type=image_type,
            label_name=self.label_name,
            format_extras=self.format_extras,
        )

        budget = host_memory_budget()
        target_bytes = max(1, min(max(budget // 2, 1), DEFAULT_CHUNK_TARGET_BYTES))
        initial_chunks = (
            tuple(max(1, (size + 1) // 2) for size in self.shape)
            if chunk_shape is None
            else chunk_shape
        )
        self.chunk_shape = fit_chunk_shape(
            self.shape, initial_chunks, self.dtype, target_bytes
        )
        chunk_bytes = chunk_shape_bytes(self.chunk_shape, self.dtype)
        self._working_set = WorkingSet(
            unit_name="HDF5 write block",
            decoded_input=chunk_bytes,
            output_buffers=chunk_bytes,
        )
        if self._working_set.total_bytes > budget:
            raise StreamingUnsupportedError(
                task_name,
                f"HDF5 write block needs {self._working_set.total_bytes} bytes "
                f"(block shape {self.chunk_shape}), which exceeds the host "
                f"memory budget of {budget} bytes",
            )

        self._file: h5py.File | None = None
        self._dataset: h5py.Dataset | None = None
        self._staging_path: Path | None = None
        self._created_dirs: list[Path] = []
        self._published = False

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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._created_dirs = missing_dirs
        self._staging_path = _create_staging_file(self.path.parent, self.path.name)
        try:
            h5_file = h5py.File(self._staging_path, "w")
            self._file = h5_file
            parts = self._key.split("/")
            group = h5_file
            for part in parts[:-1]:
                group = group.require_group(part)
            dataset = group.create_dataset(
                parts[-1],
                shape=self.shape,
                dtype=self.dtype,
                chunks=self.chunk_shape,
                compression="gzip",
            )
            self._dataset = dataset
            _apply_dataset_metadata_attrs(
                dataset,
                voxel_size=self.voxel_size,
                axis_order=self.axis_order,
                t_spacing=self.t_spacing,
                t_spacing_unit=self.t_spacing_unit,
            )
        except BaseException:
            self.abort()
            raise

    def write_region(self, selection: tuple[slice, ...], block: np.ndarray) -> None:
        if self._dataset is None:
            raise RuntimeError("Streaming writer is not open")
        block = np.asarray(block)
        expected_shape = tuple(
            len(range(*entry.indices(size))) if isinstance(entry, slice) else 1
            for entry, size in zip(selection, self.shape)
        )
        if block.shape != expected_shape:
            raise ValueError(
                f"Write block shape {block.shape} does not match region "
                f"{selection} ({expected_shape})"
            )
        self._dataset[selection] = block

    def _discard_staging(self) -> None:
        """Remove the extra staging link when possible, keeping it tracked on error."""
        if self._staging_path is None:
            return
        try:
            self._staging_path.unlink()
        except FileNotFoundError:
            self._staging_path = None
        except OSError:
            # Keep the path tracked so a later abort/cleanup can retry; the
            # published destination is a separate hard link and stays intact.
            return
        else:
            self._staging_path = None

    def commit(self) -> None:
        if self._published:
            return
        if self._file is None or self._staging_path is None:
            raise RuntimeError("Streaming writer has not been opened")
        self._file.close()
        self._file = None
        self._dataset = None
        try:
            os.link(self._staging_path, self.path)
        except FileExistsError as error:
            from panseg.core.streaming import StreamingUnsupportedError

            raise StreamingUnsupportedError(
                self.task_name,
                f"streaming export requires a fresh destination; "
                f"'{self.path}' already exists",
            ) from error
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
        self._dataset = None
        self._discard_staging()
        for directory in self._created_dirs:
            try:
                directory.rmdir()
            except OSError:
                pass
        self._created_dirs = []


# Intuitive shorter aliases for later registries/tests.
H5Reader = H5StreamingReader
H5Writer = H5StreamingWriter


register_streaming_reader("h5", H5_EXTENSIONS, H5StreamingReader)
register_streaming_writer("h5", H5StreamingWriter, formats=("h5",))
