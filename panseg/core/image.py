import logging
import math
import re
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Self, Sequence, TypeGuard
from uuid import UUID, uuid4

import dask
import dask.array as da
import h5py
import numpy as np
from napari.layers import Image, Labels
from napari.types import LayerDataTuple
from pydantic import BaseModel, model_validator

import panseg.functionals.dataprocessing as dp
from panseg.core.runtime_resources import (
    RuntimeResources,
    collect_attached_runtime_resources,
    runtime_resources_for,
)
from panseg.core.streaming import (
    StreamingUnsupportedError,
    WorkingSet,
    _mark_streaming_unet_output,
    check_working_set,
    is_streaming,
    is_streaming_unet_output,
)
from panseg.functionals.dataprocessing.spatial_resampling import SpatialResamplePlan
from panseg.io.adapters import (
    DestinationMetadata,
    FormatReader,
    FormatWriter,
    create_streaming_writer,
    iter_chunk_regions,
    open_streaming_reader,
    resolve_axis_layout,
    validate_local_streaming_path,
)
from panseg.io.h5 import H5_EXTENSIONS, create_h5, read_h5_time_spacing
from panseg.io.io import natural_sort_key, smart_load_with_vs
from panseg.io.mesh import create_mesh
from panseg.io.pil import PIL_EXTENSIONS
from panseg.io.tiff import (
    TIFF_EXTENSIONS,
    check_ome_single_file,
    create_tiff,
    read_ome_time_spacing,
    read_tiff_series_shape,
    read_tiff_voxel_size,
)
from panseg.io.voxelsize import VoxelSize
from panseg.io.zarr import ZARR_EXTENSIONS, create_zarr, read_zarr_time_spacing

logger = logging.getLogger(__name__)
last_warning = 0.0

# The default image_name of import_image: in the multi-file branch it is
# the "not provided" sentinel, and the result is named after the first
# sorted stem instead.
_DEFAULT_IMAGE_NAME = "image"

ArrayLike = np.ndarray | da.Array


def _is_lazy_array(data) -> TypeGuard[da.Array]:
    return isinstance(data, da.Array)


_RUNTIME_ATTR_PREFIX = "_panseg_"


def _runtime_array_attr_names(array: ArrayLike) -> list[str]:
    """Names of non-serialized runtime attributes attached to a Dask array."""
    attrs = getattr(array, "__dict__", None)
    if not isinstance(attrs, dict):
        return []
    return sorted(name for name in attrs if name.startswith(_RUNTIME_ATTR_PREFIX))


def _inherit_array_runtime_attrs(
    source: ArrayLike,
    target: ArrayLike,
    *,
    block_shape_transform: Callable[[tuple[int, ...]], tuple[int, ...] | None]
    | None = None,
) -> ArrayLike:
    """Carry non-serialized runtime attributes across derived lazy arrays.

    Runtime resources keep backing stores and staged intermediates alive for
    lazy graphs; the seekable-source marker states the reader provenance
    contract, and the source-block-shape marker records the physical storage
    chunk/shard extent so admission checks survive view transformations.
    Unknown ``_panseg_*`` runtime attributes (for example ticket 25's dropped
    chunk spans) are copied unchanged so independently added streaming
    metadata composes across core helpers.  None of these attributes ever
    enters image properties or serialized workflow metadata.
    """
    if not (_is_lazy_array(source) and _is_lazy_array(target)):
        return target
    for name in _runtime_array_attr_names(source):
        value = getattr(source, name)
        if name == "_panseg_runtime_resources":
            if value is not None:
                target._panseg_runtime_resources = list(value)
            continue
        if name == "_panseg_source_block_shape":
            if value is None:
                target._panseg_source_block_shape = None
                continue
            try:
                marker = tuple(int(size) for size in value)
            except (TypeError, ValueError):
                target._panseg_source_block_shape = None
                continue
            transformed = (
                block_shape_transform(marker)
                if block_shape_transform is not None
                else marker
            )
            if transformed is None:
                target._panseg_source_block_shape = None
            else:
                target._panseg_source_block_shape = tuple(
                    int(size) for size in transformed
                )
            continue
        setattr(target, name, value)
    if is_streaming_unet_output(source):
        _mark_streaming_unet_output(target)
    return target


def _moveaxis(data: ArrayLike, source: int, destination: int) -> ArrayLike:
    """Move an axis without computing lazy arrays."""
    if _is_lazy_array(data):
        ndim = data.ndim
        normalized_source = source if source >= 0 else source + ndim
        normalized_destination = destination if destination >= 0 else destination + ndim
        moved = da.moveaxis(data, normalized_source, normalized_destination)

        def _transform(marker: tuple[int, ...]) -> tuple[int, ...] | None:
            if len(marker) != ndim:
                return None
            values = list(marker)
            values.insert(normalized_destination, values.pop(normalized_source))
            return tuple(values)

        return _inherit_array_runtime_attrs(
            data, moved, block_shape_transform=_transform
        )
    return np.moveaxis(data, source, destination)


# Runtime-only metadata on a lazy view recording the maximal chunk spans of
# axes removed by integer indexing (``_take_axis``). Dask still materializes
# those chunks whole, so lazy admission metadata multiplies them back in.
_SOURCE_DROPPED_CHUNK_SPANS_ATTR = "_panseg_source_dropped_chunk_spans"


def _source_dropped_chunk_spans(data: ArrayLike) -> tuple[int, ...]:
    """Maximal chunk spans of axes dropped from a lazy source view."""
    if not _is_lazy_array(data):
        return ()
    spans = getattr(data, _SOURCE_DROPPED_CHUNK_SPANS_ATTR, ())
    return tuple(int(span) for span in spans)


def _take_axis(data: ArrayLike, index: int, axis: int) -> ArrayLike:
    """Select one index along an axis without computing lazy arrays."""
    if _is_lazy_array(data):
        ndim = data.ndim
        normalized_axis = axis if axis >= 0 else axis + ndim
        key: list[slice | int] = [slice(None)] * ndim
        key[normalized_axis] = index
        selected = data[tuple(key)]

        def _transform(marker: tuple[int, ...]) -> tuple[int, ...] | None:
            if len(marker) != ndim:
                return None
            if marker[normalized_axis] != 1:
                # Selecting one index still decodes the whole physical storage
                # block on that axis (for example a padded singleton-Z Zarr
                # chunk with extent 2), so the reduced rank cannot represent
                # the storage geometry; conservatively drop the marker.
                return None
            return marker[:normalized_axis] + marker[normalized_axis + 1 :]

        _inherit_array_runtime_attrs(data, selected, block_shape_transform=_transform)
        # Ticket 25 compatibility: record the maximal chunk spans of axes
        # removed by integer indexing so lazy admission can multiply them back.
        # Include the physical storage block extent because padded storage can
        # exceed the visible Dask chunk extent (e.g. a singleton-Z Zarr chunk).
        dropped_spans = list(getattr(data, "_panseg_source_dropped_chunk_spans", ()))
        axis_chunks = data.chunks[normalized_axis]
        marker_extent = 0
        raw_marker = getattr(data, "_panseg_source_block_shape", None)
        if raw_marker is not None:
            try:
                marker = tuple(int(size) for size in raw_marker)
            except (TypeError, ValueError):
                marker = ()
            if len(marker) == ndim and marker[normalized_axis] > 0:
                marker_extent = int(marker[normalized_axis])
        if axis_chunks or marker_extent:
            axis_span = int(max(axis_chunks)) if axis_chunks else 0
            dropped_spans.append(max(axis_span, marker_extent))
        if dropped_spans:
            selected._panseg_source_dropped_chunk_spans = tuple(dropped_spans)
        return selected
    return np.take(data, index, axis=axis)


def _slice_axis(data: ArrayLike, index: slice, axis: int) -> ArrayLike:
    """Slice one axis without computing lazy arrays, keeping runtime metadata."""
    if _is_lazy_array(data):
        ndim = data.ndim
        normalized_axis = axis if axis >= 0 else axis + ndim
        key: list[slice | int] = [slice(None)] * ndim
        key[normalized_axis] = index
        sliced = data[tuple(key)]
        return _inherit_array_runtime_attrs(data, sliced)
    key = [slice(None)] * data.ndim
    key[axis] = index
    return data[tuple(key)]


def _stacked_source_block_shape(
    arrays: Sequence[ArrayLike],
    stacked_ndim: int,
    axis: int,
) -> tuple[int, ...] | None:
    """Reconstruct the physical storage block shape of a stacked lazy array.

    A new stack axis contributes an independent block extent of 1.  If only
    some inputs carry physical storage metadata (for example a marked HDF5
    array merged with an unmarked array), any marker is malformed, or marked
    inputs disagree, return ``None`` so admission conservatively refuses to
    trust unknown geometry.
    """
    block_attrs = [hasattr(array, "_panseg_source_block_shape") for array in arrays]
    if not any(block_attrs):
        return None
    if not all(block_attrs):
        return None
    input_rank = stacked_ndim - 1
    parsed_markers: list[tuple[int, ...]] = []
    for array in arrays:
        raw = getattr(array, "_panseg_source_block_shape")
        if raw is None:
            return None
        try:
            marker = tuple(int(size) for size in raw)
        except (TypeError, ValueError):
            return None
        if len(marker) != input_rank:
            return None
        parsed_markers.append(marker)
    if not parsed_markers:
        return None
    combined = parsed_markers[0]
    if any(marker != combined for marker in parsed_markers[1:]):
        return None
    stack_axis = axis if axis >= 0 else axis + stacked_ndim
    if not 0 <= stack_axis < stacked_ndim:
        return None
    return combined[:stack_axis] + (1,) + combined[stack_axis:]


def _stack_arrays(arrays: Sequence[ArrayLike], axis: int) -> ArrayLike:
    """Stack arrays, keeping Dask-backed data lazy."""
    arrays = list(arrays)
    if any(_is_lazy_array(array) for array in arrays):
        stacked = da.stack(arrays, axis=axis)
        resources = collect_attached_runtime_resources(arrays)
        if resources:
            # Keep the non-owning raw resource reference on the lazy view;
            # PanSegImage constructs the owning RuntimeResources collection.
            stacked._panseg_runtime_resources = resources
        if arrays and all(
            hasattr(array, "_panseg_seekable_source") for array in arrays
        ):
            stacked._panseg_seekable_source = getattr(
                arrays[0], "_panseg_seekable_source"
            )
        if any(hasattr(array, "_panseg_source_block_shape") for array in arrays):
            stacked._panseg_source_block_shape = _stacked_source_block_shape(
                arrays, stacked.ndim, axis
            )
        span_attrs = [
            hasattr(array, "_panseg_source_dropped_chunk_spans") for array in arrays
        ]
        if any(span_attrs) and all(span_attrs):
            first_spans = tuple(
                getattr(arrays[0], "_panseg_source_dropped_chunk_spans")
            )
            if all(
                tuple(getattr(array, "_panseg_source_dropped_chunk_spans"))
                == first_spans
                for array in arrays[1:]
            ):
                stacked._panseg_source_dropped_chunk_spans = first_spans
        handled = {
            "_panseg_runtime_resources",
            "_panseg_seekable_source",
            "_panseg_source_block_shape",
            "_panseg_source_dropped_chunk_spans",
        }
        common_names = [
            name
            for name in _runtime_array_attr_names(arrays[0])
            if name not in handled
            and all(name in _runtime_array_attr_names(array) for array in arrays[1:])
        ]
        for name in common_names:
            setattr(stacked, name, getattr(arrays[0], name))
        if arrays and all(is_streaming_unet_output(array) for array in arrays):
            _mark_streaming_unet_output(stacked)
        return stacked
    return np.stack(arrays, axis=axis)


def _transpose_array(data: ArrayLike, axes: Sequence[int]) -> ArrayLike:
    """Transpose an array without computing lazy data."""
    if _is_lazy_array(data):
        ndim = data.ndim
        normalized_axes = tuple(
            int(axis) if int(axis) >= 0 else int(axis) + ndim for axis in axes
        )
        transposed = da.transpose(data, axes=normalized_axes)

        def _transform(marker: tuple[int, ...]) -> tuple[int, ...] | None:
            if len(marker) != ndim or len(normalized_axes) != ndim:
                return None
            return tuple(marker[axis] for axis in normalized_axes)

        return _inherit_array_runtime_attrs(
            data, transposed, block_shape_transform=_transform
        )
    return np.transpose(data, axes=tuple(int(axis) for axis in axes))


def _flip_array(data: ArrayLike, axes: Sequence[int]) -> ArrayLike:
    """Flip axes without computing lazy data."""
    axes = tuple(int(axis) for axis in axes)
    if not axes:
        return data
    if _is_lazy_array(data):
        flipped = da.flip(data, axis=axes)
        return _inherit_array_runtime_attrs(data, flipped)
    return np.flip(data, axis=axes)


# Conversion factors from source time units to the canonical unit, seconds.
_TIME_UNITS_TO_SECONDS = {
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "us": 1e-6,
    "\u00b5s": 1e-6,  # µs (micro sign)
    "\u03bcs": 1e-6,  # µs (Greek small letter mu)
    "microsecond": 1e-6,
    "microseconds": 1e-6,
    "min": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}

# Canonical time units offered in the UIs, ordered from the shortest to the
# longest duration. A curated subset of the keys of _TIME_UNITS_TO_SECONDS:
# the aliases stay for parsing, the UIs only offer one spelling per unit.
TIME_UNIT_CHOICES = ("µs", "ms", "s", "min", "h")


class SemanticType(Enum):
    """
    Enum class for image types.

    Attributes:
        RAW (str): Reserved for raw images (e.g. microscopy images)
        PREDICTION (str): Reserved for model prediction
        SEGMENTATION (str): Reserved for segmentation masks
    """

    RAW = "raw"
    PREDICTION = "prediction"
    SEGMENTATION = "segmentation"


class ImageType(Enum):
    """
    Enum class for image types.

    Attributes:
        IMAGE (str): Image data
        LABEL (str): Label data
    """

    IMAGE = "image"
    LABEL = "labels"

    @classmethod
    def to_choices(cls) -> list[str]:
        return [member.value for member in cls]


class ImageDimensionality(Enum):
    """
    Enum class for the spatial dimensionality of an image.

    Dimensionality is spatial only: it never counts the time or channel
    axes. Time presence is the orthogonal ``is_timeseries`` property.

    Attributes:
        TWO (str): 2D images
        THREE (str): 3D images
    """

    TWO = "2D"
    THREE = "3D"


class ImageLayout(Enum):
    """
    Enum class for image layout.
    Axis available are:
    - T: Time
    - C: Channel
    - Z: Depth
    - Y: Height
    - X: Width

    Every layout is a projection of the canonical order T-C-Z-Y-X: only the
    present axes, in that relative order. The layout string alone carries the
    axes; axis indices, spatial dimensionality, and time presence are derived
    from it by projection and never stored.

    Attributes:
        YX (str): 2D image with X and Y axis
        CYX (str): 2D image with Channel, X and Y axis
        ZYX (str): 3D image with Z, X and Y axis
        CZYX (str): 3D image with Channel, Z, X and Y axis
        ZCYX (str): 3D image with Z, Channel, X and
        TYX (str): 2D timeseries with Time, X and Y axis
        TCYX (str): 2D timeseries with Time, Channel, X and Y axis
        TZYX (str): 3D timeseries with Time, Z, X and Y axis
        TCZYX (str): 3D timeseries with Time, Channel, Z, X and Y axis
    """

    YX = "YX"
    CYX = "CYX"
    ZYX = "ZYX"
    CZYX = "CZYX"
    ZCYX = "ZCYX"  # This is not supported, should be converted to CZYX during import
    TYX = "TYX"
    TCYX = "TCYX"
    TZYX = "TZYX"
    TCZYX = "TCZYX"

    @classmethod
    def to_choices(cls) -> list[str]:
        return [il.value for il in cls]

    @property
    def spatial_axes(self) -> str:
        """The spatial projection of the layout, i.e. the axes without T and C."""
        return self.value.replace("T", "").replace("C", "")

    @property
    def spatial_axis_indices(self) -> tuple[int, ...]:
        """Indices of the spatial axes in the layout, in Z, Y, X order."""
        return tuple(self.value.index(axis) for axis in self.spatial_axes)

    def axis_index(self, axis: str) -> int | None:
        """Index of the given axis in the layout, or None if absent."""
        if axis in self.value:
            return self.value.index(axis)
        return None

    @property
    def is_timeseries(self) -> bool:
        """True if the layout carries a time axis."""
        return "T" in self.value

    @property
    def dimensionality(self) -> ImageDimensionality:
        """Spatial dimensionality, independent of the time and channel axes."""
        if "Z" in self.value:
            return ImageDimensionality.THREE
        return ImageDimensionality.TWO

    @property
    def channel_axis(self) -> int | None:
        """Index of the channel axis in the layout, or None if absent."""
        if "C" in self.value:
            return self.value.index("C")
        return None

    @property
    def time_axis(self) -> int | None:
        """Index of the time axis in the layout, or None if absent."""
        if "T" in self.value:
            return self.value.index("T")
        return None


class ImageProperties(BaseModel):
    """
    Basic properties of an image.

    Attributes:
        name (str): Name of the image
        semantic_type (SemanticType): Semantic type of the image
        voxel_size (VoxelSize): Voxel size of the image
        image_layout (ImageLayout): Image layout of the image
        original_voxel_size (VoxelSize): Original voxel size of the image
        source_file_name (str | None): Name of the source file
        t_spacing (float | None): Time spacing between timepoints.
            None means the source carried no timing metadata.
        t_unit (str): Unit of the time spacing. Normalized to "s" at
            construction; other units (ms, µs, min, h) are converted to
            seconds.
    """

    name: str
    semantic_type: SemanticType
    voxel_size: VoxelSize
    image_layout: ImageLayout
    original_voxel_size: VoxelSize
    source_file_name: str | None = None
    t_spacing: float | None = None
    t_unit: str = "s"

    @model_validator(mode="after")
    def _normalize_time_spacing(self) -> "ImageProperties":
        factor = _TIME_UNITS_TO_SECONDS.get(self.t_unit.lower())
        if factor is None:
            raise ValueError(
                f"Time unit {self.t_unit!r} not recognized, should be one of "
                "s, ms, µs (us), min or h (hour)"
            )
        if self.t_spacing is not None:
            if self.t_spacing <= 0:
                raise ValueError("Time spacing must be positive")
            self.t_spacing = self.t_spacing * factor
        self.t_unit = "s"
        return self

    @property
    def dimensionality(self) -> ImageDimensionality:
        return self.image_layout.dimensionality

    @property
    def image_type(self) -> ImageType:
        if self.semantic_type in (SemanticType.RAW, SemanticType.PREDICTION):
            return ImageType.IMAGE
        elif self.semantic_type == SemanticType.SEGMENTATION:
            return ImageType.LABEL
        else:
            raise ValueError(f"Semantic type {self.semantic_type} not recognized")

    @property
    def channel_axis(self) -> int | None:
        return self.image_layout.channel_axis

    @property
    def time_axis(self) -> int | None:
        return self.image_layout.time_axis

    @property
    def is_timeseries(self) -> bool:
        return self.image_layout.is_timeseries

    def interpolation_order(self, image_default: int = 1) -> int:
        if self.image_type == ImageType.LABEL:
            return 0
        elif self.image_type == ImageType.IMAGE:
            return image_default
        else:
            raise ValueError(f"Image type {self.image_type} not recognized")


def merge_compatibility_error(
    first: "PanSegImage", second: "PanSegImage"
) -> str | None:
    """Return the merge refusal message for two images, or None if compatible."""
    if not all(
        (
            first.semantic_type == second.semantic_type,
            first.voxel_size == second.voxel_size,
            first.dimensionality == second.dimensionality,
            first.is_timeseries == second.is_timeseries,
            first.properties.t_spacing == second.properties.t_spacing,
        )
    ):
        return "Images can't be merged, not compatible!"
    return None


class PanSegImage:
    """Image class represents an image with its metadata and data.

    Data may be a NumPy ndarray (eager) or a Dask array (lazy). Construction and
    metadata inspection never compute pixel data; lazy data can be accessed
    without evaluation through ``lazy_data``. Explicit pixel access goes through
    ``materialize_data``; legacy eager callers keep using ``get_data`` which
    rejects lazy data instead of materializing a whole image.
    """

    _data: ArrayLike
    _properties: ImageProperties

    def __init__(self, data: ArrayLike, properties: ImageProperties):
        self._properties = properties
        # Capture array-attached runtime resources before axis/squeeze views
        # may drop the lazy view's metadata attribute.
        attached_resources = collect_attached_runtime_resources((data,))
        data, properties = self._check_shape(data, properties)
        data = self._check_ndim(data)

        self._data = data
        self._properties = properties
        self._check_labels_have_no_channels()
        self._id = uuid4()
        # Runtime-only resource leases and the declared storage decode unit
        # stay off the serialized properties and out of task parameters.
        self._runtime_resources = RuntimeResources()
        for resource in attached_resources:
            self._runtime_resources.attach(resource)
        self._storage_decode_bytes = 0

    def derive_new(self, data: ArrayLike, name: str, **kwargs) -> "PanSegImage":
        """
        Derive a new image from the current image.

        The new image will have the same properties as the original image, except for the name and the properties passed as kwargs.

        args:
            data (ArrayLike): New data
            name (str): New name
            **kwargs: other properties to change

        Returns:
            PanSegImage: New image
        """

        # Dump every key, including None-valued ones: a derived image may
        # explicitly set a property to None (e.g. t_spacing on a timepoint),
        # and dropping the key here would reject the kwarg below.
        property_dict = self._properties.model_dump()

        if name == self.name:
            raise ValueError("New derived name should be different from the original")

        property_dict["name"] = name

        for key, value in kwargs.items():
            if key in property_dict:
                property_dict[key] = value
            else:
                raise ValueError(
                    f"Property {key} not recognized, should be one of {property_dict.keys()}"
                )

        new_properties = ImageProperties(**property_dict)
        derived = PanSegImage(data, new_properties)
        derived._runtime_resources.extend(self._runtime_resources)
        derived._storage_decode_bytes = self._storage_decode_bytes
        return derived

    def set_t_spacing(self, t_spacing: float | None, t_unit: str = "s") -> None:
        """Replace the time spacing of this image, in place.

        Rebuilds the properties through the validated ImageProperties
        constructor, so the unit is normalized to seconds and the
        spacing checked for positivity - unlike a raw attribute
        assignment on the properties. The frame-by-frame loop uses it
        to stamp the inputs' shared spacing onto the split timepoints
        (a timepoint is not a timeseries and carries no spacing of its
        own; see split_timepoints), so task bodies preserve it through
        derive_new and property tasks can override it.

        Args:
            t_spacing (float | None): new time spacing in the given
                unit, or None to mark it unknown.
            t_unit (str): unit of t_spacing (s, ms, µs/us, min or h).
        """
        properties = self._properties.model_dump()
        properties["t_spacing"] = t_spacing
        properties["t_unit"] = t_unit
        self._properties = ImageProperties(**properties)

    @classmethod
    def from_napari_layer(cls, layer: Image | Labels) -> "PanSegImage":
        """
        Load a PanSegImage from a napari layer.

        Args:
            layer (Image | Labels): Napari layer to load
        """

        metadata = layer.metadata

        if "semantic_type" not in metadata:
            raise ValueError("Semantic type not found in metadata")

        semantic_type = SemanticType(metadata["semantic_type"])

        if isinstance(layer, Image):
            image_type = ImageType.IMAGE
        elif isinstance(layer, Labels):
            image_type = ImageType.LABEL

        if "original_voxel_size" not in metadata:
            raise ValueError("Original voxel size not found in metadata")

        original_voxel_size = VoxelSize(**metadata["original_voxel_size"])

        if "image_layout" not in metadata:
            raise ValueError("Image layout not found in metadata")

        image_layout = ImageLayout(metadata["image_layout"])

        if "voxel_size" not in metadata:
            raise ValueError("Voxel size not found in metadata")
        new_voxel_size = VoxelSize(**metadata["voxel_size"])

        source_file_name = metadata.get("source_file_name", None)

        # Old layers lack the time spacing metadata: it defaults to unknown.
        t_spacing = metadata.get("t_spacing", None)
        t_unit = metadata.get("t_unit", "s")

        # Loading from napari layer, the id needs to be present in the metadata
        # If not present, the layer is corrupted
        if "id" in metadata:
            id = metadata["id"]
        else:
            raise ValueError("ID not found in metadata")

        properties = ImageProperties(
            name=layer.name,
            semantic_type=semantic_type,
            voxel_size=new_voxel_size,
            image_layout=image_layout,
            original_voxel_size=original_voxel_size,
            source_file_name=source_file_name,
            t_spacing=t_spacing,
            t_unit=t_unit,
        )

        if image_type != properties.image_type:
            raise ValueError(
                f"Image type {image_type} does not match semantic type {properties.semantic_type}"
            )

        ps_image = cls(layer.data, properties)  # type: ignore
        ps_image._id = id
        layer_resources = runtime_resources_for(layer)
        if layer_resources is not None:
            ps_image._runtime_resources.extend(layer_resources)
        storage_decode_bytes = getattr(layer, "_panseg_storage_decode_bytes", 0)
        try:
            ps_image._storage_decode_bytes = int(storage_decode_bytes or 0)
        except (TypeError, ValueError):
            ps_image._storage_decode_bytes = 0
        return ps_image

    def split_channels(self) -> list["PanSegImage"]:
        if not self.is_multichannel:
            return [self]
        assert self.channel_axis is not None, "No channel axis known!"

        # The split image keeps every axis except C.
        prefix = "T" if self.is_timeseries else ""
        new_image_layout = ImageLayout(prefix + self.image_layout.spatial_axes)

        images = []
        for ch in range(self.shape[self.channel_axis]):
            if self.is_lazy:
                channel_data = _take_axis(self._data, ch, self.channel_axis)
            else:
                channel_data = self.get_data(channel=ch)
            images.append(
                self.derive_new(
                    data=channel_data,
                    name=self.name + f"_{ch}",
                    image_layout=new_image_layout,
                )
            )
        return images

    def timepoint_view(self, t_index: int) -> "PanSegImage":
        """Return one timepoint as a still-image view without computing data.

        The T axis is dropped from the layout (TZYX->ZYX, TYX->YX,
        TCZYX->CZYX, TCYX->CYX), and the selected slice is taken through the
        array without materializing lazy Dask data. The name follows the
        split_timepoints convention (``f"{name}_t{t_index}"``). A timepoint
        is not a timeseries and carries no time spacing; callers that need
        the parent spacing stamp it through ``set_t_spacing``.
        """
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
        new_image_layout = ImageLayout(self.image_layout.value.replace("T", ""))
        return self.derive_new(
            data=_take_axis(self._data, t_index, self.time_axis),
            name=self.name + f"_t{t_index}",
            image_layout=new_image_layout,
            t_spacing=None,
        )

    def split_timepoints(self) -> list["PanSegImage"]:
        """Split a timeseries into single-timepoint images, one per timepoint.

        Mirrors split_channels: each timepoint is a derive_new of this image
        with the T axis dropped from the layout (TZYX->ZYX, TYX->YX,
        TCZYX->CZYX, TCYX->CYX), the time slice as data and the name
        f"{name}_t{i}" (the channel naming convention). A timepoint is not a
        timeseries: it carries no time spacing (t_spacing None, t_unit the
        canonical "s"), so the caller restacks with restack_timepoints to
        stamp the parent spacing back on.

        A still image returns itself as the only timepoint.
        """
        if not self.is_timeseries:
            return [self]
        assert self.time_axis is not None, "No time axis known!"
        return [
            self.timepoint_view(t_index)
            for t_index in range(self.shape[self.time_axis])
        ]

    def merge_with(self, image: "PanSegImage"):
        """Merge two images along the channel dimension."""
        compatibility_error = merge_compatibility_error(self, image)
        if compatibility_error is not None:
            raise ValueError(compatibility_error)

        images = self.split_channels()
        images.extend(image.split_channels())

        prefix = "T" if self.is_timeseries else ""
        new_image_layout = ImageLayout(prefix + "C" + self.image_layout.spatial_axes)

        new_props = ImageProperties(
            name=self.name + "_merged",
            semantic_type=self.semantic_type,
            voxel_size=self.voxel_size,
            image_layout=new_image_layout,
            original_voxel_size=self.original_voxel_size,
            source_file_name=self.source_file_name,
            t_spacing=self.properties.t_spacing,
        )

        stack_axis = 1 if self.is_timeseries else 0
        data = _stack_arrays([im.lazy_data for im in images], axis=stack_axis)
        merged = PanSegImage(data, new_props)
        merged._runtime_resources.extend(self._runtime_resources)
        merged._runtime_resources.extend(image._runtime_resources)
        merged._storage_decode_bytes = max(
            self._storage_decode_bytes, image._storage_decode_bytes
        )
        return merged

    def to_napari_layer_tuple(self) -> LayerDataTuple:
        """
        Prepare the image to be loaded as a napari layer.

        The data stays in its underlying representation (NumPy or Dask) without
        normalization, copying or computation; all metadata is stored in the
        layer metadata.

        Returns:
            LayerDataTuple: Tuple containing the underlying data, metadata, and type of the image.
        """
        # Dump the model properties to a dictionary
        metadata = self._properties.model_dump()

        # Preserve the ID in the metadata
        metadata["id"] = self.id

        # Create the LayerDataTuple
        layer_data_tuple = (
            self.lazy_data,
            {
                "name": self.name,
                "scale": self.scale,
                "units": self.units,
                "axis_labels": [ax.lower() for ax in self.image_layout.value],
                "metadata": metadata,
            },
            self.image_type.value,
        )

        return LayerDataTuple(layer_data_tuple)

    def to_h5(
        self, path: Path | str, key: str | None, mode: Literal["a", "w", "w-"] = "a"
    ) -> None:
        """Save the image with all metadata to an h5 file.

        Args:
            path (Path): Path to the h5 file
            key (str): Key to save the data in the h5 file
            mode (str): Mode to open the h5 file ['a', 'w', 'w-']
        """

        if isinstance(path, str):
            path = Path(path)

        if path.suffix.lower() not in H5_EXTENSIONS:
            raise ValueError(
                f"File format {path.suffix} not supported, should be one of {H5_EXTENSIONS}"
            )

        key = key if key is not None else self.name

        data = self.get_data()
        voxel_size = self.voxel_size
        metadata = self.properties.model_dump_json()

        with h5py.File(path, mode=mode) as f:
            f.create_dataset(key, data=data)
            if voxel_size.voxels_size is not None:
                f[key].attrs["element_size_um"] = voxel_size.voxels_size
            f[key].attrs["panseg_image_metadata_json"] = metadata
            f[key].attrs["axis_order"] = self.image_layout.value
            if self.is_timeseries and self.properties.t_spacing is not None:
                f[key].attrs["t_spacing"] = self.properties.t_spacing
                f[key].attrs["t_spacing_unit"] = self.properties.t_unit

    @classmethod
    def from_h5(cls, path: Path | str, key: str) -> "PanSegImage":
        """Build an instance of PanSegImage from an h5 file."""

        if isinstance(path, str):
            path = Path(path)

        if not path.exists():
            raise ValueError(f"File {path} not found")

        with h5py.File(path, "r") as f:
            if key not in f:
                raise ValueError(f"Key {key} not found in the h5 file")

            data: np.ndarray = f[key][...]  # type: ignore
            metadata = f[key].attrs.get("panseg_image_metadata_json", None)

        if metadata is None:
            raise ValueError("PanSeg metadata not found in the h5 file")

        properties = ImageProperties.model_validate_json(metadata)
        return cls(data, properties)

    def _check_ndim(self, data: ArrayLike) -> ArrayLike:
        expected_ndim = len(self.image_layout.value)
        if data.ndim != expected_ndim:
            raise ValueError(
                f"Data has shape {data.shape} but should have {expected_ndim} dimensions for layout {self.image_layout}"
            )

        return data

    def _check_shape(
        self, data: ArrayLike, properties: ImageProperties
    ) -> tuple[ArrayLike, ImageProperties]:
        if self.image_layout == ImageLayout.ZCYX:
            logger.warning(
                "Image layout is ZCYX but should have been converted to CZYX. PanSeg is doing this now."
            )
            properties.image_layout = ImageLayout.CZYX
            data = _moveaxis(data, 0, 1)
            return self._check_shape(data, properties)

        # Singleton squeeze rule: drop every length-1 axis except Y and X,
        # the layout is the projection onto what remains.
        layout = self.image_layout
        axes = layout.value
        drop_idx = [
            i
            for i, (ax, n) in enumerate(zip(axes, data.shape))
            if ax not in "YX" and n == 1
        ]
        if not drop_idx:
            return data, properties

        dropped_axes = [ax for i, ax in enumerate(axes) if i in drop_idx]
        remaining_axes = "".join(ax for i, ax in enumerate(axes) if i not in drop_idx)
        dropped_words = {
            "T": "timepoint",
            "C": "channel",
            "Z": "z slice",
        }
        dropped = " and ".join(dropped_words[ax] for ax in dropped_axes)
        logger.warning(
            f"Image layout is {layout.value} but data has only one {dropped}, casting to {remaining_axes}"
        )
        for i in reversed(drop_idx):
            data = _take_axis(data, 0, axis=i)
        properties.image_layout = ImageLayout(remaining_axes)
        if "T" in dropped_axes:
            properties.t_spacing = None
        return data, properties

    def _check_labels_have_no_channels(self) -> None:
        if self.image_type == ImageType.LABEL:
            if self.channel_axis is not None:
                raise ValueError(
                    f"Label images should not have channel axis, but found layout {self.image_layout}"
                )

    @property
    def requires_scaling(self) -> bool:
        """Returns True if the image has a different voxel size."""
        if self.voxel_size != self.original_voxel_size:
            return True
        return False

    def _get_data_channel_layout(
        self, channel: int | None = None, normalize_01: bool = True
    ) -> np.ndarray:
        """Get the data if the layout is multichannel."""
        if channel is None:
            data = self._data
            if normalize_01:
                assert self.channel_axis is not None
                data = dp.normalize_01_channel_wise(data, self.channel_axis)
            return data

        if channel < 0:
            raise ValueError(f"Channel should be a positive integer, but got {channel}")

        assert self.channel_axis is not None
        if channel > self._data.shape[self.channel_axis]:
            raise ValueError(
                f"Channel {channel} is out of bounds, the image has {self._data.shape[self.channel_axis]} channels"
            )

        data = dp.select_channel(self._data, channel, self.channel_axis)
        if normalize_01:
            data = dp.normalize_01(data)
        return data

    def get_data(
        self, channel: int | None = None, normalize_01: bool = False
    ) -> np.ndarray:
        """Returns the eager NumPy data of the image.

        Lazy (Dask-backed) images reject this accessor instead of silently
        materializing a whole image: use ``lazy_data`` to compose lazy work,
        ``normalize_01_data`` for explicit normalization, or
        ``materialize_data`` to explicitly compute a bounded selection.

        Args:
            channel (int): Channel to load from the image (if the image is
                multichannel). If None, all channels are loaded.
            normalize_01 (bool): Normalize the data between 0 and 1, if the
                image is a Label image, the data is not normalized.
        """
        if self.is_lazy:
            raise ValueError(
                "get_data() cannot materialize a lazy (Dask-backed) PanSegImage. "
                "Use lazy_data for lazy composition, normalize_01_data for "
                "explicit normalization, or materialize_data for an explicit "
                "bounded selection."
            )

        data = self._data
        if self.image_type == ImageType.LABEL:
            return data

        if self.channel_axis is not None:
            data = self._get_data_channel_layout(channel, normalize_01)
        elif normalize_01:
            data = dp.normalize_01(data)
        return data

    def _channel_data(self, channel: int) -> ArrayLike:
        """Select one channel lazily or eagerly with bounds validation."""
        assert self.channel_axis is not None, "No channel axis known!"
        if channel < 0:
            raise ValueError(f"Channel should be a positive integer, but got {channel}")
        n_channels = self._data.shape[self.channel_axis]
        if channel >= n_channels:
            raise ValueError(
                f"Channel {channel} is out of bounds, the image has {n_channels} channels"
            )
        if self.is_lazy:
            return _take_axis(self._data, channel, self.channel_axis)
        return dp.select_channel(self._data, channel, self.channel_axis)

    def normalize_01_data(
        self, channel: int | None = None, eps: float = 1e-12
    ) -> ArrayLike:
        """Explicit normalization operation with PanSeg's existing scope.

        The reduction scope mirrors ``get_data(normalize_01=True)``: a
        multichannel image is normalized channel-wise, an explicitly selected
        channel is normalized globally, and a single-channel image is
        normalized globally. Label images are returned unchanged.

        NumPy-backed data returns a NumPy array. Dask-backed data returns a
        lazy Dask array whose graph retains the small min/max reductions and
        never materializes a transformed full-image copy.

        Args:
            channel (int | None): Optional channel to select before normalization.
            eps (float): Numerical stability term in the denominator.
        """
        if self.image_type == ImageType.LABEL:
            if channel is not None:
                raise ValueError("Label images have no channel axis to select")
            return self._data

        if channel is not None:
            if self.channel_axis is None:
                raise ValueError(f"Image {self.name} has no channel axis")
            data = self._channel_data(channel)
            return dp.normalize_01(data, eps=eps)

        if self.channel_axis is not None:
            return dp.normalize_01_channel_wise(self._data, self.channel_axis, eps=eps)
        return dp.normalize_01(self._data, eps=eps)

    def materialize_data(
        self,
        selection: tuple[slice | int, ...] | None = None,
        *,
        channel: int | None = None,
        normalize_01: bool = False,
    ) -> np.ndarray:
        """Explicitly materialize pixel data as a NumPy array.

        This is the explicit pixel-access seam for code that needs a NumPy
        array (e.g. a legacy kernel). Callers with lazy data should select a
        bounded view and check its working set first. When only ``selection``
        is given on a lazy image, Dask computes just that selection; if
        ``normalize_01`` is requested, the existing reduction scope is used
        without creating a full normalized copy of the unselected region.

        Args:
            selection: Index expression into the data (after optional channel
                selection), or None for the whole current scope.
            channel (int | None): Optional channel to select first.
            normalize_01 (bool): Apply explicit normalization before selection.
        """
        if normalize_01:
            data = self.normalize_01_data(channel=channel)
        elif channel is not None:
            if self.channel_axis is None:
                raise ValueError(f"Image {self.name} has no channel axis")
            data = self._channel_data(channel)
        else:
            data = self._data

        if selection is not None:
            data = data[selection]
        if _is_lazy_array(data):
            return data.compute()
        return data

    @property
    def scale(self) -> tuple[float, ...]:
        """Returns the scale of the image.

        The scale is equal to the voxel size in each spatial dimension, 1.0
        in the time dimension and 1 in the channel dimension. The time axis
        stays in timepoint indices (the napari t axis shows the existing
        timepoints, not elapsed time): the spacing is carried in
        properties.t_spacing and surfaced by the export metadata and the
        input tab info panel.
        """
        if self.image_layout == ImageLayout.ZCYX:
            raise ValueError(
                f"Image layout {self.image_layout} not supported, should have been converted to CZYX"
            )

        axis_scales = {
            "T": 1.0,
            "C": 1.0,
            "Z": self.voxel_size.z,
            "Y": self.voxel_size.y,
            "X": self.voxel_size.x,
        }
        return tuple(axis_scales[ax] for ax in self.image_layout.value)

    @property
    def units(self) -> tuple[str | None, ...]:
        """Returns the units of the image axes.

        The spatial axes carry the voxel size unit when a voxel size is set
        and no unit (i.e. pixels) otherwise. The time and channel axes carry
        no unit.
        """
        spatial_unit = self.voxel_size.unit if self.has_valid_voxel_size() else None
        axis_units = {
            "T": None,
            "C": None,
            "Z": spatial_unit,
            "Y": spatial_unit,
            "X": spatial_unit,
        }
        return tuple(axis_units[ax] for ax in self.image_layout.value)

    @property
    def shape(self) -> tuple[int, ...]:
        """Returns the shape of the image without reading pixels."""
        return self._data.shape

    @property
    def dtype(self) -> np.dtype:
        """Returns the data dtype without reading pixels."""
        return self._data.dtype

    @property
    def lazy_data(self) -> ArrayLike:
        """Return the underlying array without normalization, copying or compute.

        NumPy-backed images return their underlying ndarray and Dask-backed
        images return their underlying Dask array. Streaming-aware tasks and
        the napari layer bridge use this accessor to compose work lazily.
        """
        return self._data

    @property
    def is_lazy(self) -> bool:
        """Returns True if the image is backed by lazy Dask data."""
        return _is_lazy_array(self._data)

    @property
    def runtime_resources(self) -> RuntimeResources:
        """Runtime-only backing-resource leases carried by this image."""
        return self._runtime_resources

    @property
    def storage_decode_bytes(self) -> int:
        """Largest declared storage decode unit for this lazy image, in bytes."""
        return self._storage_decode_bytes

    def attach_runtime_resource(self, owner) -> None:
        """Retain a lease on a live ResourceOwner or release()-able resource."""
        self._runtime_resources.attach(owner)

    def retain_runtime_resources(self) -> RuntimeResources:
        """Return an independent lease collection for a dependent consumer."""
        return self._runtime_resources.copy()

    def release_runtime_resources(self) -> None:
        """Explicitly release runtime resources held by this lazy result.

        Idempotent. After release, lazy tasks that require a released staged
        resource refuse further work; callers use this via the context manager
        ``with result:`` when they are done reading a temporary lazy output.
        """
        self._runtime_resources.release()

    def cancel_runtime_resources(self) -> None:
        """Explicitly cancel runtime resources owned by this lazy result.

        Like :meth:`release_runtime_resources`, but calls a resource's
        ``cancel()`` hook when available so staged intermediates are marked
        cancelled (reads then raise a structured error, never zero labels).
        """
        resources = tuple(self._runtime_resources)
        first_error: BaseException | None = None
        try:
            for resource in resources:
                cancel = getattr(resource, "cancel", None)
                action = (
                    cancel if callable(cancel) else getattr(resource, "release", None)
                )
                if not callable(action):
                    continue
                try:
                    action()
                except BaseException as error:  # noqa: BLE001 - cancel remaining
                    if first_error is None:
                        first_error = error
        finally:
            self._runtime_resources.release()
        if first_error is not None:
            raise first_error

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.release_runtime_resources()

    @property
    def properties(self) -> ImageProperties:
        """Returns the properties of the image."""
        return self._properties

    @property
    def voxel_size(self) -> VoxelSize:
        """Returns the voxel size of the image."""
        return self._properties.voxel_size

    @property
    def original_voxel_size(self) -> VoxelSize:
        return self._properties.original_voxel_size

    @property
    def source_file_name(self) -> str | None:
        return self._properties.source_file_name

    @property
    def name(self) -> str:
        return self._properties.name

    @property
    def id(self) -> UUID:
        return self._id

    @property
    def unique_name(self) -> str:
        return f"{self.name}_{self.id}"

    @property
    def image_type(self) -> ImageType:
        return self._properties.image_type

    @property
    def semantic_type(self) -> SemanticType:
        return self._properties.semantic_type

    @property
    def image_layout(self) -> ImageLayout:
        return self._properties.image_layout

    @property
    def dimensionality(self) -> ImageDimensionality:
        return self._properties.dimensionality

    @property
    def channel_axis(self) -> int | None:
        return self._properties.channel_axis

    @property
    def time_axis(self) -> int | None:
        return self._properties.time_axis

    @property
    def is_multichannel(self) -> bool:
        """Returns True if the image is multichannel, False otherwise."""
        return self.channel_axis is not None

    @property
    def is_timeseries(self) -> bool:
        """Returns True if the image carries a time axis, False otherwise."""
        return self._properties.is_timeseries

    def interpolation_order(self, image_default: int = 1) -> int:
        """Returns the default interpolation order used for the image."""
        return self._properties.interpolation_order(image_default)

    def has_valid_voxel_size(self) -> bool:
        """Returns True if the voxel size is valid (not None), False otherwise."""
        return self.voxel_size.voxels_size is not None

    def has_valid_original_voxel_size(self) -> bool:
        """Returns True if the original voxel size is valid (not None), False otherwise."""
        return self.original_voxel_size.voxels_size is not None


def restack_timepoints(
    timepoints: list[PanSegImage],
    t_spacing: float | None,
    t_unit: str = "s",
    name: str | None = None,
) -> PanSegImage:
    """Restack single-timepoint images into a timeseries along a new outer T axis.

    The inverse of split_timepoints: the timepoints are stacked with
    np.stack along a new leading axis and the layout gains a T prefix
    (ZYX->TZYX, YX->TYX). t_spacing/t_unit are stamped by the caller (they
    are lost in the split) - usually the parent timeseries's spacing.

    Args:
        timepoints (list[PanSegImage]): single-timepoint images; every
            timepoint must be a still image and agree in shape, layout,
            voxel_size, semantic_type and t_spacing (the same checks as
            merge_with).
        t_spacing (float | None): time spacing between the restacked
            timepoints, None if unknown.
        t_unit (str): unit of the time spacing, normalized to seconds.
        name (str | None): name of the restacked image; defaults to the
            first timepoint's name plus "_restacked".
    """
    if not timepoints:
        raise ValueError("Restacking needs at least one timepoint")

    first = timepoints[0]
    for timepoint in timepoints:
        if timepoint.is_timeseries:
            raise ValueError(
                f"Image {timepoint.name} to restack is not a single timepoint "
                f"(layout {timepoint.image_layout})"
            )
    for timepoint in timepoints[1:]:
        if not all(
            (
                timepoint.semantic_type == first.semantic_type,
                timepoint.voxel_size == first.voxel_size,
                timepoint.dimensionality == first.dimensionality,
                timepoint.image_layout == first.image_layout,
                timepoint.shape == first.shape,
                timepoint.properties.t_spacing == first.properties.t_spacing,
            )
        ):
            raise ValueError(
                f"Timepoints {first.name} and {timepoint.name} can't be "
                "restacked, not compatible!"
            )

    if name is None:
        name = first.name + "_restacked"

    new_props = ImageProperties(
        name=name,
        semantic_type=first.semantic_type,
        voxel_size=first.voxel_size,
        image_layout=ImageLayout("T" + first.image_layout.value),
        original_voxel_size=first.original_voxel_size,
        source_file_name=first.source_file_name,
        t_spacing=t_spacing,
        t_unit=t_unit,
    )
    data = _stack_arrays([timepoint.lazy_data for timepoint in timepoints], axis=0)
    restacked = PanSegImage(data, new_props)
    for timepoint in timepoints:
        restacked._runtime_resources.extend(timepoint._runtime_resources)
        restacked._storage_decode_bytes = max(
            restacked._storage_decode_bytes, timepoint._storage_decode_bytes
        )
    return restacked


def _layout_tokens(stack_layout: str) -> list[tuple[str, bool]]:
    """Tokenize a stack layout into (letter, inverted) pairs, in written order.

    A '-' inverts the letter that follows it.
    """
    tokens: list[tuple[str, bool]] = []
    invert_next = False
    for char in stack_layout:
        if char == "-":
            invert_next = True
            continue
        tokens.append((char, invert_next))
        invert_next = False
    return tokens


def stack_sort(stack_layout: str, data, voxel_size):
    """Sort the stack layout, data, and voxelsize

    Makes the image stack layout unique for any number of dimensions.
    """
    # Canonical rank order: T, C, Z, Y, X. T and C are non-spatial axes and
    # do not take part in the voxel size mapping.
    sort_order = [
        ("T", 0),
        ("C", 1),
        ("Z", 2),
        ("Y", 3),
        ("X", 4),
    ]

    tokens = _layout_tokens(stack_layout)
    # ZCXY -> [2,1,4,3]
    invert = [inverted for _, inverted in tokens]
    sort_idxs = []
    sort_idxs_wo_channel = []
    for c, _ in tokens:
        sort_idxs.extend([n for c_sorted, n in sort_order if c == c_sorted])
        sort_idxs_wo_channel.extend(
            [n for c_sorted, n in sort_order if c == c_sorted and c not in "CT"]
        )
    # fill in gaps, like missing channel dimension:
    sort_idxs = np.argsort(sort_idxs)

    data = _flip_array(data, [int(axis) for axis in np.nonzero(invert)[0]])
    data = _transpose_array(data, [int(axis) for axis in sort_idxs])
    stack_layout = stack_layout.replace("-", "")
    stack_layout = "".join([stack_layout[i] for i in sort_idxs])

    # ZCXY -> [1,0,3,2] -> [1,3,2] -> [0,2,1]
    # layout->sort_idxs ->sort_w/o_ch->sorting for voxelsize
    sort_idxs_wo_channel = np.argsort(sort_idxs_wo_channel)
    if len(sort_idxs_wo_channel) == 2:
        sort_idxs_wo_channel = np.insert(sort_idxs_wo_channel + 1, 0, 0)
    if voxel_size.voxels_size is not None:
        new_voxels = np.array(voxel_size.voxels_size)[sort_idxs_wo_channel]
        voxel_size = VoxelSize(voxels_size=tuple(new_voxels))
    return stack_layout, data, voxel_size


# A stack layout optionally carries a slice in brackets after the letters,
# e.g. "txyz[:3,:,:]": the letters order the axes, the slice truncates the
# data before the axes are inverted and reordered.
_STACK_LAYOUT_SPEC_PATTERN = re.compile(
    r"(?P<axes>[-A-Za-z]*)(?:\[(?P<slicing>[^\[\]]*)\])?"
)


def split_stack_layout(stack_layout: str) -> tuple[str, str | None]:
    """Split a stack layout spec into its layout letters and an optional slice.

    The slice, when present, is what sits between the brackets without the
    brackets themselves, e.g. "txyz[:3,:,:]" -> ("txyz", ":3,:,:").

    Raises:
        ValueError: if the spec is not letters optionally followed by a
            bracketed slice, or carries letters outside t, c, z, y, x.
    """
    match = _STACK_LAYOUT_SPEC_PATTERN.fullmatch(stack_layout.strip())
    if match is None:
        raise ValueError(
            f"Stack layout {stack_layout!r} is not understood: expected layout "
            "letters (t, c, z, y, x, each optionally prefixed with '-') with an "
            "optional slice in brackets, e.g. 'txyz[:3,:,:]'."
        )
    axes, slicing = match.group("axes"), match.group("slicing")
    unknown = sorted(
        {char for char in axes if char != "-" and char.upper() not in "TCZYX"}
    )
    if unknown:
        raise ValueError(
            f"Stack layout {stack_layout!r} is not understood: unknown axis "
            f"letter(s) {''.join(unknown)!r}, expected t, c, z, y or x, each "
            "optionally prefixed with '-'."
        )
    return axes, slicing or None


def _parse_slicing(slicing: str) -> list[slice | int]:
    """Parse a slicing string like "0:3, :, :, :50" into numpy index entries."""
    entries: list[slice | int] = []
    for part in slicing.split(","):
        part = part.strip()
        try:
            if ":" in part:
                fields = [field.strip() for field in part.split(":")]
                entries.append(
                    slice(*(int(field) if field else None for field in fields))
                )
            elif part:
                entries.append(int(part))
            else:
                raise ValueError("empty entry")
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Slicing {slicing!r} is not understood: expected one entry per "
                f"axis like '0:3', ':', '10:20:2' or an integer, got {part!r}."
            ) from err
    return entries


def _validate_index_entry(
    entry: slice | int, extent: int, *, axis: str, layout: str
) -> None:
    """Validate one stack-layout slice entry against an axis extent.

    Python slicing silently clamps bounds; stack-layout selections instead
    reject out-of-range and empty selections before any pixel read so a bad
    request never decodes a chunk or returns an empty image. Negative bounds
    follow Python indexing semantics within ``[-extent, extent]``.
    """
    if not isinstance(entry, (slice, int)):
        raise ValueError(
            f"Slicing entry {entry!r} on axis {axis!r} of stack layout "
            f"{layout!r} is not an integer or slice."
        )
    if isinstance(entry, int):
        if not -extent <= entry < extent:
            raise ValueError(
                f"Slice index {entry} on axis {axis!r} of stack layout "
                f"{layout!r} is out of range for extent {extent}"
            )
        return
    if entry.step == 0:
        raise ValueError(
            f"Slicing step 0 on axis {axis!r} of stack layout {layout!r} "
            "is not allowed."
        )
    for bound_name, bound in (("start", entry.start), ("stop", entry.stop)):
        if bound is None:
            continue
        if not isinstance(bound, int):
            raise ValueError(
                f"Slice {bound_name} {bound!r} on axis {axis!r} of stack "
                f"layout {layout!r} is not an integer."
            )
        if bound < -extent or bound > extent:
            raise ValueError(
                f"Slice {bound_name} {bound} on axis {axis!r} of stack layout "
                f"{layout!r} is out of range for extent {extent}"
            )
    start, stop, step = entry.indices(extent)
    if len(range(start, stop, step)) == 0:
        raise ValueError(
            f"Slice entry {entry!r} on axis {axis!r} of stack layout "
            f"{layout!r} selects no elements for extent {extent}."
        )


def validate_stack_layout_slicing(
    stack_layout: str,
    slicing: str,
    shape: Sequence[int],
) -> None:
    """Validate a stack-layout slice spec against the actual data shape."""
    entries = _parse_slicing(slicing)
    tokens = _layout_tokens(stack_layout)
    n_axes = len(tokens)
    if len(entries) > n_axes:
        raise ValueError(
            f"Slicing {slicing!r} has {len(entries)} entries but the stack "
            f"layout {stack_layout!r} has {n_axes} axes."
        )
    if len(shape) != n_axes:
        raise ValueError(
            f"Data to import has shape {tuple(shape)}, incompatible with "
            f"chosen layout {stack_layout.replace('-', '')}"
        )
    for index, entry in enumerate(entries):
        axis_letter, _inverted = tokens[index]
        _validate_index_entry(
            entry,
            int(shape[index]),
            axis=axis_letter.upper(),
            layout=stack_layout,
        )


def crop_to_stack_layout(
    data: ArrayLike, stack_layout: str, slicing: str
) -> tuple[str, ArrayLike]:
    """Crop data along the axes of stack_layout, in the order they are written.

    The entries follow the user-supplied layout, before any axis inversion or
    reordering: entry i applies to axis i of stack_layout. There may be fewer
    entries than axes, the remaining axes are then left untouched. An integer
    entry selects a single index and drops its axis: the letter, and its '-'
    inversion marker, leaves the layout too.

    Returns:
        The (possibly shortened) stack layout and the cropped data.
    """
    entries = _parse_slicing(slicing)
    n_axes = len(_layout_tokens(stack_layout))
    if len(entries) > n_axes:
        raise ValueError(
            f"Slicing {slicing!r} has {len(entries)} entries but the stack "
            f"layout {stack_layout!r} has {n_axes} axes."
        )
    validate_stack_layout_slicing(stack_layout, slicing, data.shape)
    dropped = {i for i, entry in enumerate(entries) if isinstance(entry, int)}
    # Apply entries from the highest axis down so dropped integer axes never
    # shift the indices of earlier entries.  Integer entries go through
    # _take_axis and slices inherit runtime metadata, so physical-storage
    # markers, seekable provenance and ticket-25 dropped spans survive import
    # slicing instead of being lost to direct Dask indexing.
    for axis in range(len(entries) - 1, -1, -1):
        entry = entries[axis]
        if isinstance(entry, int):
            data = _take_axis(data, entry, axis)
        else:
            data = _slice_axis(data, entry, axis)
    if dropped:
        stack_layout = "".join(
            f"{'-' if inverted else ''}{char}"
            for i, (char, inverted) in enumerate(_layout_tokens(stack_layout))
            if i not in dropped
        )

    return stack_layout, data


@dataclass(frozen=True)
class _SequenceImportPlan:
    """Resolved ordered selection of an explicitly grouped file sequence."""

    sorted_paths: tuple[Path, ...]
    selected_paths: tuple[Path, ...]
    per_file_stack_layout: str
    has_explicit_time_slice: bool
    has_time_axis: bool


def _prepare_sequence_import_plan(
    paths: Sequence[Path], stack_layout: str
) -> _SequenceImportPlan:
    """Resolve the spatial per-file layout and time selection of a sequence.

    The layout's ``T`` describes the stacked series, so its spatial remainder
    (and spatial slice entries) apply to every file. A slice entry on the
    time axis selects members from the natural filename order before any file
    is opened: unselected members are never touched for validation or pixels.
    An integer entry or a slice selecting one member yields a single selected
    timepoint, which the stacking path squeezes to a still image.

    This is metadata-only: it parses the layout spec, natural-sorts the path
    names and applies the time selection, without opening or reading any
    file.
    """
    paths = tuple(Path(entry) if isinstance(entry, str) else entry for entry in paths)
    if not paths:
        raise ValueError(
            "Importing a time series needs at least one file, got an empty selection"
        )
    axes, slicing = split_stack_layout(stack_layout.upper())
    tokens = _layout_tokens(axes)
    t_positions = [i for i, (char, _) in enumerate(tokens) if char.upper() == "T"]
    if len(t_positions) > 1:
        raise ValueError(
            f"Stack layout {stack_layout!r} carries the time axis more than once."
        )
    has_time_axis = bool(t_positions)
    entries: list[slice | int] = []
    raw_parts: list[str] = []
    if slicing is not None:
        entries = _parse_slicing(slicing)
        if len(entries) > len(tokens):
            raise ValueError(
                f"Slicing {slicing!r} has {len(entries)} entries but the stack "
                f"layout {axes!r} has {len(tokens)} axes."
            )
        raw_parts = [part.strip() for part in slicing.split(",")]

    has_explicit_time_slice = False
    if has_time_axis:
        t_position = t_positions[0]
        if not any(i != t_position for i in range(len(tokens))):
            raise ValueError(
                f"Stack layout {stack_layout!r} has no spatial axes left without "
                "the time axis: a multi-file import stacks the files along time "
                "and every file needs at least one spatial axis."
            )
        spatial_axes = "".join(
            f"{'-' if inverted else ''}{char}"
            for i, (char, inverted) in enumerate(tokens)
            if i != t_position
        )
        spatial_entry_parts: list[str] = []
        for i, (char, _inverted) in enumerate(tokens):
            if i == t_position:
                continue
            if i >= len(entries):
                break
            spatial_entry_parts.append(raw_parts[i])
        per_file_stack_layout = spatial_axes
        if spatial_entry_parts:
            per_file_stack_layout += f"[{','.join(spatial_entry_parts)}]"
        t_entry = entries[t_position] if t_position < len(entries) else None
        has_explicit_time_slice = t_entry is not None
    else:
        per_file_stack_layout = stack_layout
        t_entry = None

    sorted_paths = tuple(sorted(paths, key=natural_sort_key))
    if t_entry is None:
        selected_paths = sorted_paths
    else:
        _validate_index_entry(
            t_entry, len(sorted_paths), axis="T", layout=stack_layout.upper()
        )
        if isinstance(t_entry, int):
            index = t_entry if t_entry >= 0 else t_entry + len(sorted_paths)
            selected_paths = (sorted_paths[index],)
        else:
            selected_paths = tuple(
                sorted_paths[index]
                for index in range(*t_entry.indices(len(sorted_paths)))
            )
    if not selected_paths:
        raise ValueError(
            "The time selection of the selected files is empty: at least one "
            "timepoint must remain"
        )
    return _SequenceImportPlan(
        sorted_paths=sorted_paths,
        selected_paths=selected_paths,
        per_file_stack_layout=per_file_stack_layout,
        has_explicit_time_slice=has_explicit_time_slice,
        has_time_axis=has_time_axis,
    )


def _strip_stacked_time_axis(stack_layout: str) -> str:
    """Compatibility helper returning the per-file spatial layout spec.

    New code uses :func:`_prepare_sequence_import_plan`, which also returns
    the time selection slice. This helper keeps the older call shape for the
    spatial-only reconciliation.
    """
    plan = _prepare_sequence_import_plan((Path("placeholder"),), stack_layout)
    return plan.per_file_stack_layout


def _normalize_layout_metadata(layout: str | None) -> str | None:
    """Normalize a recorded or requested layout to comparable axis letters."""
    if layout is None:
        return None
    normalized = str(layout).strip().replace("-", "").upper()
    return normalized or None


def _requested_sequence_layout(per_file_stack_layout: str) -> str | None:
    letters, _slicing = split_stack_layout(per_file_stack_layout.upper())
    return _normalize_layout_metadata(letters)


@dataclass(frozen=True)
class _SequenceMemberMetadata:
    path: Path
    shape: tuple[int, ...]
    layout: str
    recorded_layout: str | None
    voxel_size: VoxelSize
    channel_count: int


def _read_eager_member_metadata(
    path: Path, key: str | None, per_file_stack_layout: str
) -> _SequenceMemberMetadata:
    """Read one selected sequence member's metadata without pixel decoding.

    Supports the eager formats PanSeg can import (hdf5, OME/TIFF, native and
    OME-Zarr, PIL) through their metadata-only readers. Shared by eager
    sequence validation so incompatible members are reported before any
    member's pixels are loaded.
    """
    letters, slicing = split_stack_layout(per_file_stack_layout.upper())
    ext = path.suffix.lower()
    if ext in H5_EXTENSIONS:
        from panseg.io.h5 import read_h5_axis_order, read_h5_shape, read_h5_voxel_size

        shape = read_h5_shape(path, key)
        voxel_size = read_h5_voxel_size(path, key)
        axis_order = read_h5_axis_order(path, key)
    elif ext in TIFF_EXTENSIONS:
        check_ome_single_file(path)
        shape = read_tiff_series_shape(path)
        voxel_size = read_tiff_voxel_size(path)
        axis_order = None
    elif ext in ZARR_EXTENSIONS:
        from panseg.io.zarr import (
            read_zarr_axis_order,
            read_zarr_shape,
            read_zarr_voxel_size,
        )

        shape = tuple(int(size) for size in read_zarr_shape(path, key))
        voxel_size = read_zarr_voxel_size(path, key)
        axis_order = read_zarr_axis_order(path, key)
    elif ext in PIL_EXTENSIONS:
        from PIL import Image as PILImage

        with PILImage.open(path) as pil_image:
            shape = (int(pil_image.height), int(pil_image.width))
        voxel_size = VoxelSize()
        axis_order = None
    else:
        raise ValueError(
            f"selected sequence member '{path}' is not in a supported input format"
        )

    if not letters:
        raise ValueError(
            f"selected sequence member '{path}' has shape {shape}, incompatible "
            "with chosen layout"
        )
    layout = letters.upper()
    if len(layout.replace("-", "")) != len(shape):
        raise ValueError(
            f"selected sequence member '{path}' has shape {shape}, incompatible "
            f"with chosen layout {layout}"
        )
    if slicing is not None:
        try:
            validate_stack_layout_slicing(layout, slicing, shape)
        except ValueError as error:
            raise ValueError(f"selected sequence member '{path}': {error}") from error
    return _SequenceMemberMetadata(
        path=path,
        shape=shape,
        layout=layout,
        recorded_layout=_normalize_layout_metadata(axis_order),
        voxel_size=voxel_size,
        channel_count=_layout_channel_count(shape, layout),
    )


def _sequence_member_mismatch(
    first: _SequenceMemberMetadata, member: _SequenceMemberMetadata
) -> tuple[str, object, object] | None:
    fields = [
        ("layout", first.layout, member.layout),
        ("channel count", first.channel_count, member.channel_count),
        ("shape", first.shape, member.shape),
        ("voxel_size", first.voxel_size, member.voxel_size),
    ]
    for field_name, expected, actual in fields:
        if actual != expected:
            return field_name, expected, actual
    return None


def _sequence_mismatch_reason(
    first: _SequenceMemberMetadata,
    member: _SequenceMemberMetadata,
    field_name: str,
    expected: object,
    actual: object,
    members: Sequence[_SequenceMemberMetadata] = (),
) -> str:
    reason = (
        f"selected sequence member '{member.path}' differs in {field_name}: "
        f"got {actual!r}, expected {expected!r} from '{first.path}'"
    )
    if field_name == "channel count" and members:
        reason = (
            "The selected files have different channel counts: "
            + ", ".join(f"{item.path.stem} ({item.channel_count})" for item in members)
            + "; "
            + reason
        )
    return reason


def _validate_eager_sequence_members(
    selected_paths: Sequence[Path],
    key: str | None,
    per_file_stack_layout: str,
) -> None:
    members = [
        _read_eager_member_metadata(path, key, per_file_stack_layout)
        for path in selected_paths
    ]
    requested_layout = _requested_sequence_layout(per_file_stack_layout)
    if requested_layout is not None:
        for member in members:
            if (
                member.recorded_layout is not None
                and member.recorded_layout != requested_layout
            ):
                raise ValueError(
                    f"selected sequence member '{member.path}' differs in layout: "
                    f"recorded layout {member.recorded_layout!r} does not match "
                    f"requested layout {requested_layout!r}"
                )
    first = members[0]
    for member in members[1:]:
        mismatch = _sequence_member_mismatch(first, member)
        if mismatch is None:
            continue
        field_name, expected, actual = mismatch
        reason = _sequence_mismatch_reason(
            first, member, field_name, expected, actual, members
        )
        if field_name == "voxel_size":
            reason += "; timepoints can't be restacked, not compatible!"
        else:
            reason += f"; data is incompatible with chosen layout {first.layout}"
        raise ValueError(reason)


def _import_array_to_images(
    data: ArrayLike,
    *,
    voxel_size: VoxelSize,
    t_spacing: float | None,
    t_unit: str,
    stack_layout: str,
    slicing: str | None,
    image_name: str,
    semantic_type: str,
    source_file_name: str,
) -> PanSegImage | list[PanSegImage]:
    """Shared axis/import logic for eager NumPy and lazy Dask sources.

    Applies the layout length check, inline slicing in the user layout order,
    canonical stack ordering, singleton squeeze/channel split and the existing
    normalization scope without materializing input.  Eager and streaming
    imports both flow through this function so their semantics stay identical.
    """
    global last_warning

    if not len(stack_layout.replace("-", "")) == len(data.shape):
        raise ValueError(
            f"Data to import has shape {data.shape}, incompatible with chosen layout {stack_layout}"
        )

    attached_resources = collect_attached_runtime_resources((data,))

    def make_image(image_data: ArrayLike, properties: ImageProperties) -> PanSegImage:
        image = PanSegImage(image_data, properties)
        for resource in attached_resources:
            image._runtime_resources.attach(resource)
        return image

    original_data_shape = data.shape
    # The slicing follows the user-supplied layout order, so it happens before
    # stack_sort reorders (and inverts) the axes to the canonical T-C-Z-Y-X.
    if slicing is not None:
        stack_layout, data = crop_to_stack_layout(data, stack_layout, slicing)
    stack_layout, data, voxel_size = stack_sort(stack_layout, data, voxel_size)

    images = []
    image_layout = ImageLayout(stack_layout)

    if image_layout in [
        ImageLayout.ZYX,
        ImageLayout.YX,
        ImageLayout.TZYX,
        ImageLayout.TYX,
    ]:
        image_properties = ImageProperties(
            name=image_name,
            semantic_type=SemanticType(semantic_type),
            voxel_size=voxel_size,
            image_layout=image_layout,
            original_voxel_size=voxel_size,
            source_file_name=source_file_name,
            t_spacing=t_spacing if image_layout.is_timeseries else None,
            t_unit=t_unit if image_layout.is_timeseries else "s",
        )
        if image_properties.image_type == ImageType.IMAGE:
            data = dp.normalize_01(data)

        return make_image(data, image_properties)

    elif image_layout is ImageLayout.CYX:
        if (data.shape[0] > min(data.shape) or data.shape[0] > 9) and (
            time.time() - last_warning
        ) > 120:
            last_warning = time.time()
            raise ValueError(
                f"Double check the stack layout and try again!\nData shape {original_data_shape}"
            )

        for ch in range(data.shape[0]):
            image_properties = ImageProperties(
                name=image_name + f"_{ch}",
                semantic_type=SemanticType(semantic_type),
                voxel_size=voxel_size,
                image_layout=ImageLayout.YX,
                original_voxel_size=voxel_size,
                source_file_name=source_file_name,
            )
            images.append(make_image(_take_axis(data, ch, 0), image_properties))

    elif image_layout is ImageLayout.CZYX:
        if (data.shape[0] > min(data.shape) or data.shape[0] > 9) and (
            time.time() - last_warning
        ) > 120:
            last_warning = time.time()
            raise ValueError(
                f"Double check the stack layout and try again!\nData shape {original_data_shape}"
            )

        for ch in range(data.shape[0]):
            image_properties = ImageProperties(
                name=image_name + f"_{ch}",
                semantic_type=SemanticType(semantic_type),
                voxel_size=voxel_size,
                image_layout=ImageLayout.ZYX,
                original_voxel_size=voxel_size,
                source_file_name=source_file_name,
            )
            images.append(make_image(_take_axis(data, ch, 0), image_properties))

    elif image_layout is ImageLayout.TCYX:
        if (data.shape[1] > min(data.shape[2:]) or data.shape[1] > 9) and (
            time.time() - last_warning
        ) > 120:
            last_warning = time.time()
            raise ValueError(
                f"Double check the stack layout and try again!\nData shape {original_data_shape}"
            )

        for ch in range(data.shape[1]):
            image_properties = ImageProperties(
                name=image_name + f"_{ch}",
                semantic_type=SemanticType(semantic_type),
                voxel_size=voxel_size,
                image_layout=ImageLayout.TYX,
                original_voxel_size=voxel_size,
                source_file_name=source_file_name,
                t_spacing=t_spacing,
                t_unit=t_unit,
            )
            images.append(make_image(_take_axis(data, ch, 1), image_properties))

    elif image_layout is ImageLayout.TCZYX:
        if (data.shape[1] > min(data.shape[2:]) or data.shape[1] > 9) and (
            time.time() - last_warning
        ) > 120:
            last_warning = time.time()
            raise ValueError(
                f"Double check the stack layout and try again!\nData shape {original_data_shape}"
            )

        for ch in range(data.shape[1]):
            image_properties = ImageProperties(
                name=image_name + f"_{ch}",
                semantic_type=SemanticType(semantic_type),
                voxel_size=voxel_size,
                image_layout=ImageLayout.TZYX,
                original_voxel_size=voxel_size,
                source_file_name=source_file_name,
                t_spacing=t_spacing,
                t_unit=t_unit,
            )
            images.append(make_image(_take_axis(data, ch, 1), image_properties))

    elif image_layout is ImageLayout.ZCYX:
        logger.warning("##### WARNING: Depricated image layout ZCYX used #####")
        if (data.shape[1] > min(data.shape) or data.shape[1] > 9) and (
            time.time() - last_warning
        ) > 120:
            last_warning = time.time()
            raise ValueError(
                f"Double check the stack layout and try again!\nData shape {original_data_shape}"
            )

        for ch in range(data.shape[1]):
            image_properties = ImageProperties(
                name=image_name + f"_{ch}",
                semantic_type=SemanticType(semantic_type),
                voxel_size=voxel_size,
                image_layout=ImageLayout.ZYX,
                original_voxel_size=voxel_size,
                source_file_name=source_file_name,
            )
            images.append(make_image(_take_axis(data, ch, 1), image_properties))

    return images


def _import_resolved_sequence(
    plan: _SequenceImportPlan,
    key: str | None,
    image_name: str,
    semantic_type: str,
) -> PanSegImage | list[PanSegImage]:
    """Import the already selected/validated members of a sequence lazily or
    eagerly and restack them per channel along the time axis.

    The per-file spatial layout is applied to every selected member; the
    selected members are in natural filename order, and a one-member result
    squeezes to a still image through the shared constructor rule.
    """
    per_file = [
        import_image(
            path=entry,
            key=key,
            image_name=entry.stem,
            semantic_type=semantic_type,
            stack_layout=plan.per_file_stack_layout,
        )
        for entry in plan.selected_paths
    ]

    counts = [
        1 if isinstance(result, PanSegImage) else len(result) for result in per_file
    ]
    if len(set(counts)) > 1:
        raise ValueError(
            "The selected files have different channel counts: "
            + ", ".join(
                f"{entry.stem} ({count})"
                for entry, count in zip(plan.selected_paths, counts)
            )
            + "; one time series is stacked per channel, so the counts must "
            "be equal"
        )

    if image_name and image_name != _DEFAULT_IMAGE_NAME:
        result_name = image_name
    else:
        result_name = plan.selected_paths[0].stem

    stacked = []
    n_channels = counts[0]
    for index in range(n_channels):
        images_at_index = [
            result if isinstance(result, PanSegImage) else result[index]
            for result in per_file
        ]
        stacked.append(
            restack_timepoints(
                images_at_index,
                t_spacing=None,
                t_unit="s",
                name=result_name if n_channels == 1 else f"{result_name}_{index}",
            )
        )
    return stacked[0] if len(stacked) == 1 else stacked


def _import_image_sequence(
    paths: Sequence[Path],
    key: str | None,
    image_name: str,
    semantic_type: str,
    stack_layout: str,
) -> PanSegImage | list[PanSegImage]:
    """Import a selection of independent files as one time series.

    Every file is one timepoint: the files are ordered by alphanumeric
    (natural) file name, the layout's time slice selects which ordered
    members belong to the series before any member is opened, and the
    remaining spatial layout applies to every selected member. Unselected
    members are skipped entirely. Selected members are validated
    metadata-only for matching shape, layout, channel count and voxel size
    before any pixels are loaded and then restacked per channel index.
    A selection yielding one member produces a still image.
    """
    paths = [Path(entry) if isinstance(entry, str) else entry for entry in paths]
    plan = _prepare_sequence_import_plan(paths, stack_layout)
    if len(paths) == 1 and not plan.has_explicit_time_slice:
        # a one-file selection without a time slice imports exactly as a
        # single path: no selection guard, preserving exact-layout checks
        return import_image(
            path=plan.selected_paths[0],
            key=key,
            image_name=image_name,
            semantic_type=semantic_type,
            stack_layout=stack_layout,
        )

    missing = [entry for entry in plan.selected_paths if not entry.exists()]
    if missing:
        raise ValueError(
            f"All selected files must exist, missing: {sorted(map(str, missing))}"
        )
    _validate_eager_sequence_members(
        plan.selected_paths, key, plan.per_file_stack_layout
    )
    return _import_resolved_sequence(plan, key, image_name, semantic_type)


def _working_set_list(working_set) -> list[WorkingSet]:
    if isinstance(working_set, WorkingSet):
        return [working_set]
    return list(working_set)


def _layout_channel_count(shape: Sequence[int], layout: str) -> int:
    letters = layout.replace("-", "").upper()
    if "C" in letters and len(letters) == len(shape):
        return int(shape[letters.index("C")])
    return 1


def _prepare_streaming_single_import(
    path: Path,
    key: str | None,
    stack_layout: str,
    *,
    task_name: str,
) -> tuple[FormatReader, str, str | None]:
    validate_local_streaming_path(path, task_name)
    path = Path(path)
    try:
        layout_letters, slicing = split_stack_layout(stack_layout.upper())
    except ValueError as error:
        raise StreamingUnsupportedError(task_name, str(error)) from error
    reader = open_streaming_reader(
        path, key=key, task_name=task_name, layout=layout_letters or None
    )
    try:
        resolved_layout = resolve_axis_layout(
            reader.metadata, layout_letters or None, task_name=task_name
        )
        if slicing is not None:
            try:
                entries = _parse_slicing(slicing)
            except ValueError as error:
                raise StreamingUnsupportedError(task_name, str(error)) from error
            n_axes = len(resolved_layout.replace("-", ""))
            if len(entries) > n_axes:
                raise StreamingUnsupportedError(
                    task_name,
                    f"Slicing {slicing!r} has {len(entries)} entries but the "
                    f"stack layout {resolved_layout!r} has {n_axes} axes.",
                )
            try:
                validate_stack_layout_slicing(
                    resolved_layout, slicing, reader.metadata.shape
                )
            except ValueError as error:
                raise StreamingUnsupportedError(task_name, str(error)) from error
        reader.validate_import_slicing(resolved_layout, slicing)
        return reader, resolved_layout, slicing
    except BaseException:
        reader.close()
        raise


def _plan_streaming_sequence(
    plan: _SequenceImportPlan,
    key: str | None,
    *,
    task_name: str,
) -> list[WorkingSet]:
    """Validate only the selected sequence members metadata-only.

    Unselected members are skipped before existence checks, local-path
    validation, reader opening or any metadata access. Selected members are
    opened for metadata, checked for matching layout, channel count, shape
    and voxel size, and their declared working sets collected without pixel
    reads.
    """
    missing = []
    for entry in plan.selected_paths:
        validate_local_streaming_path(entry, task_name)
        if not entry.exists():
            missing.append(entry)
    if missing:
        raise StreamingUnsupportedError(
            task_name,
            f"All selected files must exist, missing: {sorted(map(str, missing))}",
        )

    members = []
    working_sets: list[WorkingSet] = []
    for entry in plan.selected_paths:
        entry_path = Path(entry)
        try:
            reader, resolved_layout, slicing = _prepare_streaming_single_import(
                entry_path,
                key,
                plan.per_file_stack_layout,
                task_name=task_name,
            )
        except StreamingUnsupportedError as error:
            raise StreamingUnsupportedError(
                task_name,
                f"selected sequence member '{entry_path}': {error.reason}",
            ) from error
        try:
            working_sets.extend(_working_set_list(reader.working_set()))
            members.append(
                (
                    entry_path,
                    reader.metadata,
                    resolved_layout,
                    _normalize_layout_metadata(reader.metadata.axis_order),
                    slicing,
                )
            )
        finally:
            reader.close()

    requested_layout = _requested_sequence_layout(plan.per_file_stack_layout)
    if requested_layout is not None:
        for entry_path, _metadata, _layout, recorded_layout, _slicing in members:
            if recorded_layout is not None and recorded_layout != requested_layout:
                raise StreamingUnsupportedError(
                    task_name,
                    f"selected sequence member '{entry_path}' differs in layout: "
                    f"recorded layout {recorded_layout!r} does not match "
                    f"requested layout {requested_layout!r}",
                )

    first_path, first_metadata, first_layout, _recorded, _ = members[0]
    first_channel_count = _layout_channel_count(first_metadata.shape, first_layout)
    for entry_path, metadata, layout, _recorded, _ in members[1:]:
        fields = [
            ("layout", first_layout, layout),
            (
                "channel count",
                first_channel_count,
                _layout_channel_count(metadata.shape, layout),
            ),
            ("shape", first_metadata.shape, metadata.shape),
            ("voxel_size", first_metadata.voxel_size, metadata.voxel_size),
        ]
        for field, expected, actual in fields:
            if actual != expected:
                raise StreamingUnsupportedError(
                    task_name,
                    f"selected sequence member '{entry_path}' differs in "
                    f"{field}: got {actual!r}, expected {expected!r} from "
                    f"'{first_path}'",
                )
    return working_sets


def plan_streaming_import(
    input_path: Path | Sequence[Path] | str,
    *,
    key: str | None = None,
    stack_layout: str,
    task_name: str = "import_image_task",
) -> list[WorkingSet]:
    """Validate a streaming import metadata-only and return working sets.

    This is the shared dispatch capability check for ``import_image_task`` and
    the matching metadata-only planning helper for direct streaming imports.
    It opens readers for their metadata, resolves axes/layouts and validates
    selections against metadata before any pixel is read, checks storage
    layout/filter/chunk admission, and validates every selected sequence
    member (skipping unselected members entirely).
    """
    if isinstance(input_path, (str, Path)):
        validate_local_streaming_path(input_path, task_name)
    if isinstance(input_path, str):
        input_path = Path(input_path)
    if not isinstance(input_path, Path):
        paths = [
            Path(entry) if isinstance(entry, str) else entry for entry in input_path
        ]
        if not paths:
            raise StreamingUnsupportedError(
                task_name,
                "Importing a time series needs at least one file, got an "
                "empty selection",
            )
        try:
            plan = _prepare_sequence_import_plan(paths, stack_layout)
        except ValueError as error:
            raise StreamingUnsupportedError(task_name, str(error)) from error
        if len(paths) == 1 and not plan.has_explicit_time_slice:
            return plan_streaming_import(
                plan.selected_paths[0],
                key=key,
                stack_layout=stack_layout,
                task_name=task_name,
            )
        return _plan_streaming_sequence(plan, key, task_name=task_name)

    reader, _resolved_layout, _slicing = _prepare_streaming_single_import(
        input_path, key, stack_layout, task_name=task_name
    )
    try:
        return _working_set_list(reader.working_set())
    finally:
        reader.close()


def _import_streaming_sequence(
    paths: Sequence[Path],
    key: str | None,
    image_name: str,
    semantic_type: str,
    stack_layout: str,
    *,
    task_name: str = "import_image",
) -> PanSegImage | list[PanSegImage]:
    """Streaming multi-file import through shared metadata validation.

    The layout's time selection resolves the selected members from their
    natural filename order before any member is touched, so unselected
    members are skipped entirely. Direct streaming imports validate and plan
    only selected members through the same metadata-only helper used by task
    dispatch before loading any member, then import and stack the selected
    members lazily.
    """
    paths = [Path(entry) if isinstance(entry, str) else entry for entry in paths]
    try:
        plan = _prepare_sequence_import_plan(paths, stack_layout)
    except ValueError as error:
        raise StreamingUnsupportedError(task_name, str(error)) from error
    if len(paths) == 1 and not plan.has_explicit_time_slice:
        validate_local_streaming_path(plan.selected_paths[0], task_name)
        return _import_streaming_single(
            plan.selected_paths[0],
            key=key,
            image_name=image_name,
            semantic_type=semantic_type,
            stack_layout=stack_layout,
            task_name=task_name,
        )
    working_sets = _plan_streaming_sequence(plan, key, task_name=task_name)
    check_working_set(task_name, working_sets)
    return _import_resolved_sequence(plan, key, image_name, semantic_type)


def _import_streaming_single(
    path: Path,
    key: str | None,
    image_name: str,
    semantic_type: str,
    stack_layout: str,
    *,
    task_name: str = "import_image",
) -> PanSegImage | list[PanSegImage]:
    reader, resolved_layout, slicing = _prepare_streaming_single_import(
        path, key, stack_layout, task_name=task_name
    )
    try:
        working_sets = _working_set_list(reader.working_set())
        check_working_set(task_name, working_sets)
        metadata = reader.metadata
        data = reader.lazy_array()
        result = _import_array_to_images(
            data,
            voxel_size=metadata.voxel_size,
            t_spacing=metadata.t_spacing,
            t_unit=metadata.t_unit,
            stack_layout=resolved_layout,
            slicing=slicing,
            image_name=image_name,
            semantic_type=semantic_type,
            source_file_name=Path(path).stem,
        )
        decode_bytes = max((unit.total_bytes for unit in working_sets), default=0)
        results = result if isinstance(result, list) else [result]
        for image in results:
            image._storage_decode_bytes = max(image._storage_decode_bytes, decode_bytes)
        return result
    finally:
        reader.close()


def import_image(
    path: Path | Sequence[Path],
    key: str | None = None,
    image_name: str = _DEFAULT_IMAGE_NAME,
    semantic_type: str = "raw",
    stack_layout: str = "YX",
) -> PanSegImage | list[PanSegImage]:
    """
    Open an image file and create a PanSegImage object.

    A sequence of paths (multi-file import) is stacked as one time series:
    each file is one timepoint, the files are ordered by alphanumeric
    (natural) file name, and the stack layout applies to every file. The
    layout may carry a t, and the reconciliation is keyed on the job shape:
    a selection is one stacked series, so its t is stripped and stacking
    adds the time axis; a single file imports through the exact-match path,
    where the layout must match the file's own axes - a still file into a
    time series workflow errors.

    In streaming mode the input is opened through the registered streaming
    format reader before the eager load path: metadata and layout are resolved
    without reading pixels and the returned PanSegImage is backed by bounded
    lazy Dask blocks.  Unsupported formats/layouts/parameters raise
    ``StreamingUnsupportedError`` instead of falling back to eager loading.

    Args:
        path (Path | Sequence[Path]): path to the image file, or a
            selection of paths to stack as one time series
        key (Optional[str]): Key to load data from h5 or zarr files
        image_name (str): Name of the image (a unique name to identify the image)
        semantic_type (str): Semantic type of the image, should be raw,
            segmentation, prediction or label.
        stack_layout (str): Layout of the image, any of the letters t, c, z, y, x
            Prepend any letter with a minus to invert it.
            A slice can follow the letters, e.g. "txyz[:3,:,:]", to slice the
            data before the axes are reordered.
    """
    if is_streaming() and isinstance(path, (str, Path)):
        validate_local_streaming_path(path, "import_image")
    if isinstance(path, str):
        path = Path(path)
    if not isinstance(path, Path):
        if is_streaming():
            return _import_streaming_sequence(
                path,
                key=key,
                image_name=image_name,
                semantic_type=semantic_type,
                stack_layout=stack_layout,
                task_name="import_image",
            )
        return _import_image_sequence(
            path,
            key=key,
            image_name=image_name,
            semantic_type=semantic_type,
            stack_layout=stack_layout,
        )
    if is_streaming():
        return _import_streaming_single(
            path,
            key=key,
            image_name=image_name,
            semantic_type=semantic_type,
            stack_layout=stack_layout,
            task_name="import_image",
        )

    layout_spec = stack_layout.upper()
    stack_layout, slicing = split_stack_layout(layout_spec)
    if slicing is not None:
        ext = path.suffix.lower()
        known_metadata_format = ext in (
            H5_EXTENSIONS + TIFF_EXTENSIONS + ZARR_EXTENSIONS + PIL_EXTENSIONS
        )
        if known_metadata_format:
            # Reject invalid/out-of-range selections from metadata before the
            # eager load path reads pixels; keep the full spec (with its slice)
            # so bounds and emptiness are validated too.
            _read_eager_member_metadata(path, key, layout_spec)
    is_tiff = path.suffix.lower() in TIFF_EXTENSIONS
    if is_tiff:
        # Multi-file OME-TIFF (UUID/FileName chain) is rejected at import.
        check_ome_single_file(path)

    data, voxel_size = smart_load_with_vs(path, key)
    if voxel_size is None:
        voxel_size = VoxelSize()

    # The time spacing is extracted from OME-TIFF metadata or the PanSeg
    # h5/zarr attrs; other formats stay T-unaware and import with it unknown.
    t_spacing: float | None = None
    t_unit = "s"
    if is_tiff:
        t_spacing, t_unit = read_ome_time_spacing(path)
    elif path.suffix.lower() in H5_EXTENSIONS:
        t_spacing, t_unit = read_h5_time_spacing(path, key)
    elif path.suffix.lower() in ZARR_EXTENSIONS:
        t_spacing, t_unit = read_zarr_time_spacing(path, key)

    return _import_array_to_images(
        data,
        voxel_size=voxel_size,
        t_spacing=t_spacing,
        t_unit=t_unit,
        stack_layout=stack_layout,
        slicing=slicing,
        image_name=image_name,
        semantic_type=semantic_type,
        source_file_name=path.stem,
    )


def _validate_export_dtype(image_type: ImageType, export_dtype: str) -> None:
    """Validate the requested export dtype exactly as the eager exporter does."""
    if image_type == ImageType.IMAGE:
        if export_dtype not in ["uint8", "uint16", "float32", "float64"]:
            raise ValueError(
                f"Data type {export_dtype} not recognized, should be uint8, uint16, float32 or float64"
            )
    elif image_type == ImageType.LABEL:
        if export_dtype in ["float32", "float64"]:
            raise ValueError(
                f"Data type {export_dtype} not recognized for label image, should be uint8 or uint16"
            )
    else:
        raise ValueError(
            f"Image type {image_type} not recognized, should be image or label"
        )


def _cast_export_dtype(data, export_dtype: str):
    """Apply the exporter's integer scaling and final dtype cast."""
    if export_dtype in ["uint8", "uint16"]:
        max_val = np.iinfo(export_dtype).max
        return (data * max_val).astype(export_dtype)
    return data.astype(export_dtype)


def _convert_export_data(
    data: ArrayLike, image_type: ImageType, export_dtype: str
) -> ArrayLike:
    """Shared export normalization and dtype conversion (NumPy or lazy Dask).

    Raw/prediction images normalize over the full array scope and then cast to
    the requested dtype; label images are not normalized and only cast.  The
    same dtype cast is used by the eager postprocessing path and the streaming
    export block pipeline, so rounding/clipping behavior is identical.
    """
    _validate_export_dtype(image_type, export_dtype)
    if image_type == ImageType.IMAGE:
        return _cast_export_dtype(dp.normalize_01(data), export_dtype)
    return data.astype(export_dtype)


def _convert_export_block(
    block: np.ndarray,
    image_type: ImageType,
    export_dtype: str,
    *,
    normalization_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Convert one output block with scalar bounds from the shared reduction."""
    _validate_export_dtype(image_type, export_dtype)
    if image_type == ImageType.IMAGE:
        if normalization_bounds is None:
            raise ValueError("image export block requires normalization bounds")
        min_value, max_value = normalization_bounds
        denominator = max_value - min_value + 1e-12
        if hasattr(denominator, "astype"):
            denominator = denominator.astype("float32")
        else:
            denominator = np.asarray(denominator).astype("float32")
        normalized = (block - min_value) / denominator
        return _cast_export_dtype(normalized, export_dtype)
    return block.astype(export_dtype)


_EXPORT_SPATIAL_FACTOR_INDEX = {"Z": 0, "Y": 1, "X": 2}


def _scale_to_origin_spatial_factors(image: PanSegImage) -> tuple[float, ...]:
    """Spatial scale-to-origin factors matching the image's spatial axes.

    Voxel sizes are always stored as (z, y, x); layouts without a Z axis use
    only their present spatial factors, matching the shared resampling tasks.
    """
    scaling = dp.compute_scaling_factor(
        image.voxel_size.as_tuple(),
        image.original_voxel_size.as_tuple(),
    )
    return tuple(
        scaling[_EXPORT_SPATIAL_FACTOR_INDEX[axis]]
        for axis in image.image_layout.spatial_axes
    )


def _scale_export_array_to_origin(
    data: np.ndarray, image: PanSegImage, spatial_factors: tuple[float, ...]
) -> np.ndarray:
    """Apply scale-to-origin independently per leading T/C plane (eager path).

    Spatial axes are the trailing axes for every supported layout. Reshaping
    leading axes into planes fixes the previous 4D failure where a 3D voxel
    factor was passed to a 4D array and avoids interpolating across T or C.
    """
    if all(factor == 1.0 for factor in spatial_factors):
        return data
    spatial_ndim = len(spatial_factors)
    expected_spatial_axes = tuple(range(data.ndim - spatial_ndim, data.ndim))
    actual_spatial_axes = tuple(image.image_layout.spatial_axis_indices)
    if actual_spatial_axes != expected_spatial_axes:
        raise ValueError(
            "scale-to-origin resampling requires spatial axes as the trailing "
            f"axes, got {actual_spatial_axes} for shape {data.shape}"
        )
    leading_shape = tuple(data.shape[: data.ndim - spatial_ndim])
    spatial_shape = tuple(data.shape[-spatial_ndim:])
    planes = data.reshape((-1, *spatial_shape))
    order = image.interpolation_order()
    scaled_planes = [
        dp.image_rescale(plane, spatial_factors, order=order) for plane in planes
    ]
    scaled = scaled_planes[0] if len(scaled_planes) == 1 else np.stack(scaled_planes)
    return scaled.reshape(*leading_shape, *scaled.shape[-spatial_ndim:])


def _image_postprocessing(
    image: PanSegImage, scale_to_origin: bool, export_dtype: str
) -> tuple[np.ndarray, VoxelSize]:
    assert isinstance(image, PanSegImage), f"type: {type(image)}"
    data = image.get_data()
    if scale_to_origin and image.requires_scaling:
        spatial_factors = _scale_to_origin_spatial_factors(image)
        data = _scale_export_array_to_origin(data, image, spatial_factors)
        new_voxel_size = image.original_voxel_size
    else:
        new_voxel_size = image.voxel_size

    data = _convert_export_data(data, image.image_type, export_dtype)
    return data, new_voxel_size


def resolve_export_name_pattern(image: PanSegImage, name_pattern: str) -> str:
    """Apply the export name-pattern tokens ({image_name}, {file_name})."""
    name_pattern = name_pattern.replace("{image_name}", image.name)
    if image.source_file_name is not None:
        name_pattern = name_pattern.replace("{file_name}", image.source_file_name)
    return name_pattern


def zarr_export_target(
    image: PanSegImage, export_directory: Path, stem: str
) -> tuple[Path, str | None]:
    """OME-Zarr write target of an export: (store path, label name).

    ``stem`` is the resolved file-name stem (without extension), e.g. from
    `resolve_export_name_pattern`. Segmentations export as label images named
    after their semantic type, raw and prediction images as image groups.
    Shared by the export writers and the GUI, which checks the target slot
    before writing to ask about overwriting.
    """
    label_name = (
        image.semantic_type.value if image.image_type == ImageType.LABEL else None
    )
    return Path(export_directory) / f"{stem}.ome.zarr", label_name


def _resolve_export_target(
    image: PanSegImage,
    export_directory: Path | str,
    name_pattern: str,
    export_format: str,
) -> tuple[Path, dict]:
    """Resolve target path plus resolved format-specific writer extras.

    Unsupported formats are refused by the streaming writer registry; their
    placeholder path/extras let that structured refusal happen first.
    """
    directory = Path(export_directory)
    resolved_name = resolve_export_name_pattern(image, name_pattern)
    if export_format == "h5":
        return directory / f"{resolved_name}.h5", {}
    if export_format == "tiff":
        suffix = ".tiff" if resolved_name.lower().endswith(".ome") else ".ome.tiff"
        return directory / f"{resolved_name}{suffix}", {}
    if export_format == "ome.zarr":
        target, label_name = zarr_export_target(image, directory, resolved_name)
        return target, {"label_name": label_name}
    return directory / f"{resolved_name}.{export_format}", {}


def _resolve_export_target_path(
    image: PanSegImage,
    export_directory: Path | str,
    name_pattern: str,
    export_format: str,
) -> Path:
    """Resolve the same target path rules for eager and streaming exports."""
    return _resolve_export_target(image, export_directory, name_pattern, export_format)[
        0
    ]


@dataclass(frozen=True)
class _StreamingExportResampling:
    """Metadata-only plan and declared working unit for export resampling."""

    plan: SpatialResamplePlan
    spatial_axes: tuple[int, ...]
    working_set: WorkingSet


@dataclass(frozen=True)
class _PreparedStreamingExport:
    """Validated metadata and writer for one streaming export."""

    writer: FormatWriter
    target: Path
    voxel_size: VoxelSize
    resampling: _StreamingExportResampling | None = None


def _writer_axis_partition(extent: int, chunk: int) -> tuple[int, ...]:
    """Lengths of writer blocks along one axis, including the trailing edge."""
    extent = int(extent)
    chunk = max(1, int(chunk))
    return tuple(min(chunk, extent - start) for start in range(0, extent, chunk))


def _source_spatial_chunks(
    image: PanSegImage, spatial_axes: tuple[int, ...]
) -> tuple[tuple[int, ...], ...] | None:
    """Metadata-only source spatial chunks when the payload is Dask-backed."""
    raw = image.lazy_data
    chunk_metadata = getattr(raw, "chunks", None)
    if not isinstance(chunk_metadata, tuple) or len(chunk_metadata) != len(image.shape):
        return None
    try:
        return tuple(
            tuple(int(chunk) for chunk in chunk_metadata[axis]) for axis in spatial_axes
        )
    except (TypeError, ValueError):
        return None


def _resampling_export_working_set(
    plan: SpatialResamplePlan,
    writer: FormatWriter,
    spatial_axes: tuple[int, ...],
    dtype: np.dtype,
) -> WorkingSet:
    """Working unit for one resampled writer block: source crop plus output."""
    spatial_set = set(spatial_axes)
    leading_voxels = math.prod(
        min(int(writer.shape[axis]), max(1, int(writer.chunk_shape[axis])))
        for axis in range(len(writer.shape))
        if axis not in spatial_set
    )
    largest_block = max(
        plan.blocks,
        key=lambda block: math.prod(block.crop_shape) + math.prod(block.output_shape),
    )
    itemsize = int(np.dtype(dtype).itemsize)
    return WorkingSet(
        unit_name="resampled export block",
        decoded_input=leading_voxels * math.prod(largest_block.crop_shape) * itemsize,
        output_buffers=leading_voxels
        * math.prod(largest_block.output_shape)
        * itemsize,
    )


def _prepare_streaming_export(
    image: PanSegImage,
    export_directory: Path | str,
    name_pattern: str,
    *,
    key: str | None = None,
    scale_to_origin: bool = True,
    export_format: str = "tiff",
    data_type: str = "uint16",
    export_mesh: str | None = None,
    close_mesh: bool = False,
    overwrite: bool = False,
    task_name: str = "export_image_task",
) -> _PreparedStreamingExport:
    """Metadata-only streaming export validation and writer creation.

    Enters the streaming path before whole-image preprocessing: no pixel is
    read and no destination file/staging is created here.  The returned
    writer has validated the fresh destination and planned its chunk/write
    unit; the caller opens it only after dispatch admission succeeds.  Spatial
    scale-to-origin is planned metadata-only from the image voxel sizes and
    the writer's physical chunk/tile unit.
    """
    assert isinstance(image, PanSegImage), f"type: {type(image)}"

    if export_mesh is not None and str(export_mesh).lower() != "no":
        raise StreamingUnsupportedError(
            task_name,
            "mesh export is not supported in streaming mode; export the image "
            "and mesh separately or use eager mode",
        )
    try:
        _validate_export_dtype(image.image_type, data_type)
        np.dtype(data_type)
    except (ValueError, TypeError) as error:
        raise StreamingUnsupportedError(task_name, str(error)) from error

    scaling_active = bool(scale_to_origin and image.requires_scaling)
    spatial_axes = tuple(image.image_layout.spatial_axis_indices)
    spatial_shape = tuple(image.shape[axis] for axis in spatial_axes)
    scaling_factors: tuple[float, ...] | None = None
    scaling_order: int | None = None
    provisional_output_shape: tuple[int, ...] | None = None
    new_voxel_size = image.voxel_size
    if scaling_active:
        try:
            scaling_factors = _scale_to_origin_spatial_factors(image)
            scaling_order = (
                0
                if image.image_type == ImageType.LABEL
                else image.interpolation_order()
            )
            if scaling_order not in dp.SUPPORTED_STREAMING_RESAMPLE_ORDERS:
                raise ValueError(
                    "streaming export spatial resampling supports interpolation "
                    f"orders 0 and 1 only, got order {scaling_order}"
                )
            if all(factor == 1.0 for factor in scaling_factors):
                # All-ones scale-to-origin is metadata-only: no resampling plan
                # or resampling working unit is needed.
                new_voxel_size = image.original_voxel_size
            else:
                provisional_plan = dp.plan_spatial_resample(
                    spatial_shape, scaling_factors, scaling_order
                )
                provisional_output_shape = provisional_plan.output_shape
                new_voxel_size = image.original_voxel_size
        except (TypeError, ValueError, OverflowError) as error:
            raise StreamingUnsupportedError(
                task_name,
                f"invalid scale-to-origin spatial resampling: {error}",
            ) from error

    output_shape = tuple(image.shape)
    if provisional_output_shape is not None:
        output_shape_list = list(image.shape)
        for axis, size in zip(spatial_axes, provisional_output_shape, strict=True):
            output_shape_list[axis] = size
        output_shape = tuple(output_shape_list)

    target, format_extras = _resolve_export_target(
        image, export_directory, name_pattern, export_format
    )
    destination = DestinationMetadata(
        path=target,
        key=key,
        shape=output_shape,
        dtype=data_type,
        voxel_size=new_voxel_size,
        axis_order=image.image_layout.value,
        t_spacing=image.properties.t_spacing,
        t_spacing_unit=image.properties.t_unit,
        semantic_type=image.semantic_type.value,
        image_type=image.image_type.value,
        label_name=format_extras.get("label_name"),
        format_extras=format_extras,
    )
    writer = create_streaming_writer(
        export_format,
        task_name=task_name,
        **destination.as_writer_kwargs(),
    )

    resampling = None
    if provisional_output_shape is not None:
        assert scaling_factors is not None
        assert scaling_order is not None
        try:
            output_block_chunks = tuple(
                _writer_axis_partition(writer.shape[axis], writer.chunk_shape[axis])
                for axis in spatial_axes
            )
            plan = dp.plan_spatial_resample(
                spatial_shape,
                scaling_factors,
                scaling_order,
                spatial_chunks=_source_spatial_chunks(image, spatial_axes),
                output_block_chunks=output_block_chunks,
            )
        except (TypeError, ValueError, OverflowError) as error:
            writer.abort()
            raise StreamingUnsupportedError(
                task_name,
                f"invalid scale-to-origin spatial resampling with writer "
                f"blocks: {error}",
            ) from error
        if tuple(plan.output_shape) != tuple(provisional_output_shape):
            writer.abort()
            raise StreamingUnsupportedError(
                task_name,
                "scale-to-origin resampling plan output shape changed between "
                "metadata planning and writer block planning",
            )
        resampling = _StreamingExportResampling(
            plan=plan,
            spatial_axes=spatial_axes,
            working_set=_resampling_export_working_set(
                plan, writer, spatial_axes, np.dtype(image.dtype)
            ),
        )

    return _PreparedStreamingExport(
        writer=writer,
        target=target,
        voxel_size=new_voxel_size,
        resampling=resampling,
    )


def plan_streaming_export(
    image: PanSegImage,
    export_directory: Path | str,
    name_pattern: str,
    *,
    key: str | None = None,
    scale_to_origin: bool = True,
    export_format: str = "tiff",
    data_type: str = "uint16",
    export_mesh: str | None = None,
    close_mesh: bool = False,
    overwrite: bool = False,
    task_name: str = "export_image_task",
) -> list[WorkingSet]:
    """Validate a streaming export metadata-only and return working sets.

    Used by the shared task dispatch capability check for
    ``export_image_task`` before any pixel read or staged write.  Scaling
    exports declare both the writer block and the largest resampled source
    crop plus output block; identity/all-ones scale-to-origin declares only
    the writer unit.
    """
    prepared = _prepare_streaming_export(
        image,
        export_directory,
        name_pattern,
        key=key,
        scale_to_origin=scale_to_origin,
        export_format=export_format,
        data_type=data_type,
        export_mesh=export_mesh,
        close_mesh=close_mesh,
        overwrite=overwrite,
        task_name=task_name,
    )
    working_sets = [prepared.writer.working_set()]
    if prepared.resampling is not None:
        working_sets.append(prepared.resampling.working_set)
    check_working_set(task_name, working_sets)
    return working_sets


def _iter_resampled_export_blocks(
    raw: ArrayLike,
    writer: FormatWriter,
    resampling: _StreamingExportResampling,
):
    """Yield writer-aligned resampled output blocks without buffering them."""
    plan = resampling.plan
    spatial_axes = resampling.spatial_axes
    trailing_spatial_axes = tuple(
        range(len(writer.shape) - len(spatial_axes), len(writer.shape))
    )
    if tuple(spatial_axes) != trailing_spatial_axes:
        raise ValueError(
            "streaming export resampling requires spatial axes as trailing "
            f"axes, got {spatial_axes}"
        )
    blocks_by_ranges = {tuple(block.output_ranges): block for block in plan.blocks}
    input_dtype = np.dtype(raw.dtype)
    for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
        spatial_key = tuple(
            (selection[axis].start, selection[axis].stop) for axis in spatial_axes
        )
        block = blocks_by_ranges.get(spatial_key)
        if block is None:
            raise ValueError(
                f"writer region {selection!r} is not covered by the resampling plan"
            )
        source_selection = list(selection)
        for spatial_offset, axis in enumerate(spatial_axes):
            source_selection[axis] = block.input_crops[spatial_offset]
        source_selection_tuple = tuple(source_selection)
        if _is_lazy_array(raw):
            source_block = np.asarray(
                raw[source_selection_tuple].compute(scheduler="single-threaded")
            )
        else:
            source_block = np.asarray(raw[source_selection_tuple])
        resampled = dp.apply_resample_block(
            source_block,
            block,
            plan,
            output_dtype=input_dtype,
        )
        expected_shape = tuple(
            int(len(range(*entry.indices(extent))))
            for entry, extent in zip(selection, writer.shape)
        )
        if tuple(resampled.shape) != expected_shape:
            raise ValueError(
                f"resampled block shape {tuple(resampled.shape)} does not "
                f"match writer region shape {expected_shape}"
            )
        yield selection, resampled


def _resampled_normalization_bounds(
    raw: ArrayLike,
    writer: FormatWriter,
    resampling: _StreamingExportResampling,
) -> tuple[float, float]:
    """Pass 1: reduce resampled output blocks to global min/max scalars only."""
    minimum: Any = None
    maximum: Any = None
    for _selection, block in _iter_resampled_export_blocks(raw, writer, resampling):
        block_min = np.min(block)
        block_max = np.max(block)
        if minimum is None:
            minimum = block_min
            maximum = block_max
        else:
            # np.minimum/np.maximum propagate NaN from any later block, matching
            # NumPy's global min/max used by the eager normalization path.
            minimum = np.minimum(minimum, block_min)
            maximum = np.maximum(maximum, block_max)
    if minimum is None or maximum is None:
        raise ValueError("scale-to-origin export produced no resampled blocks")
    return minimum, maximum


def export_streaming_image(
    image: PanSegImage,
    export_directory: Path | str,
    name_pattern: str,
    *,
    key: str | None = None,
    scale_to_origin: bool = True,
    export_format: str = "tiff",
    data_type: str = "uint16",
    export_mesh: str | None = None,
    close_mesh: bool = False,
    overwrite: bool = False,
    task_name: str = "export_image_task",
) -> None:
    """Shared streaming export orchestration for every entry point.

    The writer owns chunking, metadata encoding, private staging and
    publication.  Shared export code owns requested resampling, normalization
    and dtype conversion, preserving eager preprocessing order: spatial
    scale-to-origin first, then global normalization over the resampled output
    for images, then dtype conversion; labels cast order-0 blocks directly.

    Scaling exports use two bounded passes over writer-unit resampled blocks:
    the first retains only global min/max scalars over resampled output blocks,
    and the second recomputes each block, normalizes/casts it, and writes it
    into the staged writer.  No full resampled array or resampled float
    intermediate is stored in memory or on disk.  Identity/all-ones scaling
    skips the resampling path.  On any failure or cancellation the staged
    writer is aborted and nothing is published.
    """
    prepared = _prepare_streaming_export(
        image,
        export_directory,
        name_pattern,
        key=key,
        scale_to_origin=scale_to_origin,
        export_format=export_format,
        data_type=data_type,
        export_mesh=export_mesh,
        close_mesh=close_mesh,
        overwrite=overwrite,
        task_name=task_name,
    )
    writer = prepared.writer
    resampling = prepared.resampling
    try:
        working_sets = [writer.working_set()]
        if resampling is not None:
            working_sets.append(resampling.working_set)
        check_working_set(task_name, working_sets)
        raw = image.lazy_data
        if resampling is not None:
            if tuple(raw.shape) != tuple(image.shape):
                raise ValueError(
                    f"Export payload shape {tuple(raw.shape)} does not match "
                    f"image shape {tuple(image.shape)}"
                )
            normalization_bounds = None
            if image.image_type == ImageType.IMAGE:
                normalization_bounds = _resampled_normalization_bounds(
                    raw, writer, resampling
                )
            writer.open()
            for selection, block in _iter_resampled_export_blocks(
                raw, writer, resampling
            ):
                block = _convert_export_block(
                    block,
                    image.image_type,
                    data_type,
                    normalization_bounds=normalization_bounds,
                )
                writer.write_region(selection, block)
            writer.commit()
            return
        if not _is_lazy_array(raw):
            # An eager array is already in memory; wrap it as bounded Dask
            # blocks so normalization/dtype conversion produces no additional
            # whole-image transformed copy.
            raw = da.from_array(raw, chunks=writer.chunk_shape)
        if tuple(raw.shape) != tuple(writer.shape):
            raise ValueError(
                f"Export payload shape {tuple(raw.shape)} does not match "
                f"writer shape {tuple(writer.shape)}"
            )
        normalization_bounds = None
        if image.image_type == ImageType.IMAGE:
            # One bounded min/max reduction pass; retain the scalars so each
            # output block normalizes locally instead of rescanning the input.
            min_value, max_value = dask.compute(
                raw.min(), raw.max(), scheduler="single-threaded"
            )
            normalization_bounds = (min_value, max_value)
        writer.open()
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            block = np.asarray(raw[selection].compute(scheduler="single-threaded"))
            block = _convert_export_block(
                block,
                image.image_type,
                data_type,
                normalization_bounds=normalization_bounds,
            )
            writer.write_region(selection, block)
        writer.commit()
    finally:
        # Abort is a safe no-op after a clean commit and retries any
        # best-effort cleanup the writer still tracks after publication.
        writer.abort()


# Alias kept for callers that prefer the noun-first form.
export_image_streaming = export_streaming_image


def save_image(
    image: PanSegImage,
    export_directory: Path,
    name_pattern: str,
    key: str | None = None,
    scale_to_origin: bool = True,
    export_format: str = "tiff",
    data_type: str = "uint16",
    export_mesh: Optional[str] = None,
    close_mesh: bool = False,
    overwrite: bool = False,
) -> None:
    """
    Write a PanSegImage object to disk.

    In streaming mode export enters the shared streaming path before the eager
    whole-image preprocessing: unsupported formats/parameters/destinations are
    refused before any pixel read, and the format writer owns staged
    publication.  In eager mode all existing behavior is unchanged.

    Args:
        image (PanSegImage): input image to be saved to disk
        export_directory (Path): output directory path where the image will be saved
        name_pattern (str): output file name pattern, can contain the {image_name} or {file_name} tokens
            to be replaced in the final file name.
        key (str | None): key for the image (used only for h5 and ome.zarr formats).
            For ome.zarr, the name of the image group (e.g. "raw"); a
            segmentation is written to its labels container as
            `<key>/labels/segmentation`. Required for h5 and ome.zarr.
        scale_to_origin (bool): scale the voxel size to the original one
        export_format (str): file format (tiff, h5, ome.zarr)
        data_type (str): data type to save the image.
        overwrite (bool): replace an OME-Zarr image or label already present
            at the target key (ome.zarr only); without it, writing into an
            occupied slot is a ValueError.
    """
    if is_streaming():
        export_streaming_image(
            image,
            export_directory,
            name_pattern,
            key=key,
            scale_to_origin=scale_to_origin,
            export_format=export_format,
            data_type=data_type,
            export_mesh=export_mesh,
            close_mesh=close_mesh,
            overwrite=overwrite,
            task_name="export_image_task",
        )
        return

    data, voxel_size = _image_postprocessing(
        image, scale_to_origin=scale_to_origin, export_dtype=data_type
    )

    directory = Path(export_directory)
    directory.mkdir(parents=True, exist_ok=True)

    name_pattern = resolve_export_name_pattern(image, name_pattern)

    if export_format == "tiff":
        file_path_name = directory / f"{name_pattern}.tiff"
        create_tiff(
            path=file_path_name,
            stack=data,
            voxel_size=voxel_size,
            layout=image.image_layout.value,
            t_spacing=image.properties.t_spacing,
        )

    elif export_format == "ome.zarr":
        file_path_name, label_name = zarr_export_target(image, directory, name_pattern)
        create_zarr(
            path=file_path_name,
            stack=data,
            voxel_size=voxel_size,
            key=key,
            axis_order=image.image_layout.value,
            t_spacing=image.properties.t_spacing,
            t_spacing_unit=image.properties.t_unit,
            label_name=label_name,
            overwrite=overwrite,
        )

    elif export_format == "h5":
        if key is None or key == "":
            raise ValueError("Key is required for h5 format")

        file_path_name = directory / f"{name_pattern}.h5"
        create_h5(
            path=file_path_name,
            stack=data,
            voxel_size=voxel_size,
            key=key,
            axis_order=image.image_layout.value,
            t_spacing=image.properties.t_spacing,
            t_spacing_unit=image.properties.t_unit,
        )

    else:
        raise ValueError(
            f"Export format {export_format} not recognized, should be tiff, h5 or ome.zarr"
        )

    if export_mesh is not None and export_mesh.lower() != "no":
        if image.image_type != ImageType.LABEL:
            raise ValueError(
                "Mesh export only supported for Segmentations, "
                f"received: {image.image_type}, {image.name}"
            )
        if image.dimensionality != ImageDimensionality.THREE:
            raise ValueError(
                "Mesh export only supported for 3D, "
                f"received: {image.dimensionality}, {image.name}"
            )
        if image.is_timeseries:
            # one mesh file per timepoint keeps the 1:1 timepoint-file
            # mapping; empty timepoints export their (empty) scene too
            time_axis = image.time_axis
            assert time_axis is not None, "No time axis known!"
            for t_index in range(data.shape[time_axis]):
                frame = np.take(data, t_index, axis=time_axis)
                file_path_name = (
                    directory / f"{name_pattern}_t{t_index:03d}.{export_mesh}"
                )
                create_mesh(
                    path=file_path_name,
                    stack=frame,
                    voxel_size=voxel_size,
                    close_mesh=close_mesh,
                )
        else:
            file_path_name = directory / f"{name_pattern}.{export_mesh}"
            create_mesh(
                path=file_path_name,
                stack=data,
                voxel_size=voxel_size,
                close_mesh=close_mesh,
            )
