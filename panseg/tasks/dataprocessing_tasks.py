import logging
import math
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np

from panseg.core.image import (
    ImageDimensionality,
    ImageLayout,
    ImageProperties,
    ImageType,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import (
    StreamingCapability,
    StreamingUnsupportedError,
    WorkingSet,
    is_streaming,
    max_chunk_bytes,
)
from panseg.functionals.dataprocessing import (
    SUPPORTED_STREAMING_RESAMPLE_ORDERS,
    ImagePairOperation,
    fix_over_under_segmentation_from_nuclei,
    gaussian_halo,
    image_gaussian_smoothing,
    image_gaussian_smoothing_lazy,
    image_rescale,
    label_transform_working_set,
    plan_gaussian_sigma,
    plan_spatial_resample,
    process_images,
    process_images_lazy,
    relabel_segmentation,
    remove_false_positives_by_foreground_probability,
    resample_lazy_array,
    set_biggest_instance_to_zero,
    stream_remove_false_positives_by_foreground_probability,
    stream_set_biggest_instance_to_zero,
)
from panseg.functionals.dataprocessing.dataprocessing import (
    _normalized_block_dtype,
    _pair_aligned_block_voxels,
    _pair_output_dtype,
    gaussian_overlap_chunks,
)
from panseg.functionals.dataprocessing.labelprocessing import (
    _foreground_label_dtype_streaming_refusal,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks import task_tracker, timepoint_map

logger = logging.getLogger(__name__)

_IMAGE_PAIR_OPERATIONS = frozenset({"add", "multiply", "subtract", "divide", "max"})
_RESCALE_STREAMING_AXES = frozenset(
    {"YX", "ZYX", "CYX", "CZYX", "TYX", "TZYX", "TCYX", "TCZYX"}
)


def _frame_layout_and_shape(image: PanSegImage) -> tuple[ImageLayout, tuple[int, ...]]:
    """Layout and shape a frame-mapped body sees for this image."""
    layout = image.image_layout
    if image.is_timeseries:
        time_axis = image.time_axis
        assert time_axis is not None, "No time axis known!"
        frame_layout = ImageLayout(layout.value.replace("T", ""))
        frame_shape = tuple(
            extent for index, extent in enumerate(image.shape) if index != time_axis
        )
        return frame_layout, frame_shape
    return layout, tuple(image.shape)


def _shape_task_factors(
    image: PanSegImage, new_shape: tuple[int, ...]
) -> tuple[tuple[float, ...], tuple[float, float, float], tuple[float, ...]]:
    """Return eager data factors, voxel factors and spatial-only factors."""
    layout, frame_shape = _frame_layout_and_shape(image)
    if layout == ImageLayout.YX:
        scaling_factor = (
            new_shape[1] / frame_shape[0],
            new_shape[2] / frame_shape[1],
        )
        spatial_scaling_factor = (1.0, scaling_factor[0], scaling_factor[1])
    elif layout == ImageLayout.ZYX:
        scaling_factor = (
            new_shape[0] / frame_shape[0],
            new_shape[1] / frame_shape[1],
            new_shape[2] / frame_shape[2],
        )
        spatial_scaling_factor = scaling_factor
    elif layout == ImageLayout.CYX:
        scaling_factor = (
            1.0,
            new_shape[1] / frame_shape[1],
            new_shape[2] / frame_shape[2],
        )
        spatial_scaling_factor = (1.0, scaling_factor[1], scaling_factor[2])
    elif layout == ImageLayout.CZYX:
        scaling_factor = (
            1.0,
            new_shape[0] / frame_shape[1],
            new_shape[1] / frame_shape[2],
            new_shape[2] / frame_shape[3],
        )
        spatial_scaling_factor = scaling_factor[1:]
    elif layout == ImageLayout.ZCYX:
        scaling_factor = (
            new_shape[0] / frame_shape[0],
            1.0,
            new_shape[1] / frame_shape[2],
            new_shape[2] / frame_shape[3],
        )
        spatial_scaling_factor = (
            scaling_factor[0],
            scaling_factor[2],
            scaling_factor[3],
        )
    else:
        raise ValueError(f"Unknown image layout {layout}")
    spatial_factors = tuple(
        scaling_factor[axis] for axis in layout.spatial_axis_indices
    )
    return scaling_factor, spatial_scaling_factor, spatial_factors


def _voxel_size_task_factors(
    image: PanSegImage,
    new_voxels_size: tuple[float, float, float],
    new_unit: str,
) -> tuple[VoxelSize, tuple[float, ...], tuple[float, ...]]:
    """Return new voxel size, eager data factors and spatial-only factors."""
    new_voxel_size = VoxelSize(voxels_size=new_voxels_size, unit=new_unit)
    spatial_scaling_factor = image.voxel_size.scalefactor_from_voxelsize(new_voxel_size)
    layout, _frame_shape = _frame_layout_and_shape(image)
    if layout == ImageLayout.YX:
        scaling_factor = (spatial_scaling_factor[1], spatial_scaling_factor[2])
    elif layout == ImageLayout.CYX:
        scaling_factor = (
            1.0,
            spatial_scaling_factor[1],
            spatial_scaling_factor[2],
        )
    elif layout == ImageLayout.ZYX:
        scaling_factor = spatial_scaling_factor
    elif layout == ImageLayout.CZYX:
        scaling_factor = (1.0, *spatial_scaling_factor)
    elif layout == ImageLayout.ZCYX:
        scaling_factor = (
            spatial_scaling_factor[0],
            1.0,
            *spatial_scaling_factor[1:],
        )
    else:
        raise ValueError(f"Unknown image layout {layout}")
    spatial_factors = tuple(
        scaling_factor[axis] for axis in layout.spatial_axis_indices
    )
    return new_voxel_size, scaling_factor, spatial_factors


def _check_spatial_rescale_streaming(
    task_name: str,
    image: Any,
    spatial_factors: tuple[float, ...],
    order: Any,
) -> WorkingSet:
    """Shared metadata-only streaming capability check for rescale tasks."""
    if not isinstance(image, PanSegImage):
        raise StreamingUnsupportedError(task_name, "image input is required")
    if image.image_type == ImageType.LABEL and order != 0:
        raise StreamingUnsupportedError(
            task_name,
            "label images require nearest-neighbour interpolation (order 0) "
            f"in streaming mode, got order {order}",
        )
    if order not in SUPPORTED_STREAMING_RESAMPLE_ORDERS:
        raise StreamingUnsupportedError(
            task_name,
            "streaming spatial resampling supports interpolation orders 0 and 1 "
            f"only, got order {order}",
        )
    try:
        layout = image.image_layout
        spatial_axes = layout.spatial_axis_indices
        spatial_shape = tuple(image.shape[axis] for axis in spatial_axes)
        array = image.lazy_data
        chunk_metadata = getattr(array, "chunks", None)
        if isinstance(chunk_metadata, tuple):
            spatial_chunks = tuple(
                tuple(int(chunk) for chunk in chunk_metadata[axis])
                for axis in spatial_axes
            )
        else:
            spatial_chunks = tuple((int(image.shape[axis]),) for axis in spatial_axes)
        plan = plan_spatial_resample(
            spatial_shape,
            spatial_factors,
            order,
            spatial_chunks=spatial_chunks,
        )
        if all(float(factor) == 1.0 for factor in spatial_factors):
            return WorkingSet(unit_name="metadata-only identity spatial resampling")

        time_axis = image.time_axis if image.is_timeseries else None
        leading_axes = [
            axis
            for axis in range(len(image.shape))
            if axis not in spatial_axes and axis != time_axis
        ]
        if isinstance(chunk_metadata, tuple):
            leading_voxels = math.prod(
                max(int(chunk) for chunk in chunk_metadata[axis])
                for axis in leading_axes
            )
        else:
            leading_voxels = math.prod(int(image.shape[axis]) for axis in leading_axes)
        itemsize = np.dtype(image.dtype).itemsize
        largest_block = max(
            plan.blocks,
            key=lambda block: (
                math.prod(block.crop_shape) + math.prod(block.output_shape)
            ),
        )
        return WorkingSet(
            unit_name="one resampled output block",
            decoded_input=leading_voxels
            * math.prod(largest_block.crop_shape)
            * itemsize,
            output_buffers=leading_voxels
            * math.prod(largest_block.output_shape)
            * itemsize,
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise StreamingUnsupportedError(
            task_name, f"invalid spatial resampling plan: {error}"
        ) from error


def _check_rescale_to_shape_streaming(kwargs: Mapping[str, Any]) -> WorkingSet:
    image = kwargs.get("image")
    if not isinstance(image, PanSegImage):
        raise StreamingUnsupportedError(
            "image_rescale_to_shape_task", "image input is required"
        )
    new_shape = kwargs.get("new_shape")
    if new_shape is None:
        raise StreamingUnsupportedError(
            "image_rescale_to_shape_task", "new_shape is required"
        )
    try:
        _, _, spatial_factors = _shape_task_factors(image, new_shape)
    except Exception as error:
        raise StreamingUnsupportedError(
            "image_rescale_to_shape_task", f"invalid rescale parameters: {error}"
        ) from error
    return _check_spatial_rescale_streaming(
        "image_rescale_to_shape_task",
        image,
        spatial_factors,
        kwargs.get("order", 0),
    )


def _check_rescale_to_voxel_size_streaming(kwargs: Mapping[str, Any]) -> WorkingSet:
    image = kwargs.get("image")
    if not isinstance(image, PanSegImage):
        raise StreamingUnsupportedError(
            "image_rescale_to_voxel_size_task", "image input is required"
        )
    new_voxels_size = kwargs.get("new_voxels_size")
    if new_voxels_size is None:
        raise StreamingUnsupportedError(
            "image_rescale_to_voxel_size_task", "new_voxels_size is required"
        )
    try:
        _, _, spatial_factors = _voxel_size_task_factors(
            image,
            new_voxels_size,
            kwargs.get("new_unit", "um"),
        )
    except Exception as error:
        raise StreamingUnsupportedError(
            "image_rescale_to_voxel_size_task",
            f"invalid rescale parameters: {error}",
        ) from error
    return _check_spatial_rescale_streaming(
        "image_rescale_to_voxel_size_task",
        image,
        spatial_factors,
        kwargs.get("order", 0),
    )


def _rescale_task_data(
    image: PanSegImage,
    scaling_factor: tuple[float, ...],
    spatial_factors: tuple[float, ...],
    order: int,
):
    """Shared streaming lazy / eager spatial rescale data path.

    Streaming all-ones spatial factors return the input lazy array unchanged
    for a still image. For a timeseries the frame-mapped ``@timepoint_map``
    path still runs per frame and restacks those unchanged lazy frame views
    into a new lazy array graph; this metadata-only path reads no pixels and
    recomputes nothing while preserving ``T``/``C`` layout and timing metadata.
    """
    if is_streaming() and image.is_lazy:
        if all(factor == 1.0 for factor in spatial_factors):
            return image.lazy_data
        return resample_lazy_array(
            image.lazy_data,
            spatial_factors,
            order,
            spatial_axes=image.image_layout.spatial_axis_indices,
        )
    return image_rescale(image.get_data(), scaling_factor, order=order)


def _chunk_bytes_or_refuse(task_name: str, data: Any) -> int:
    try:
        return max_chunk_bytes(data)
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(
            task_name, f"cannot estimate lazy chunk working set: {error}"
        ) from error


def _crop_slices_for_image(image: PanSegImage, rectangle, crop_z):
    layout = image.image_layout
    spatial_axes = layout.spatial_axis_indices
    spatial_shape = tuple(image.shape[axis] for axis in spatial_axes)
    if layout.dimensionality == ImageDimensionality.TWO:
        x_slice, y_slice = _compute_slices_2d(rectangle, spatial_shape)
        spatial_slices = (x_slice, y_slice)
    else:
        z_slice, x_slice, y_slice = _compute_slices_3d(rectangle, crop_z, spatial_shape)
        spatial_slices = (z_slice, x_slice, y_slice)
    crop_slices: list[slice | int] = [slice(None)] * len(image.shape)
    for axis, spatial_slice in zip(spatial_axes, spatial_slices, strict=True):
        crop_slices[axis] = spatial_slice
    return tuple(crop_slices)


def _check_crop_streaming(kwargs: Mapping[str, Any]):
    image = kwargs.get("image")
    if not isinstance(image, PanSegImage):
        raise StreamingUnsupportedError(
            "image_cropping_task", "image input is required"
        )
    if image.is_multichannel:
        raise StreamingUnsupportedError(
            "image_cropping_task",
            "Cropping is not supported for multichannel images.",
        )
    if image.image_layout not in {
        ImageLayout.YX,
        ImageLayout.ZYX,
        ImageLayout.TYX,
        ImageLayout.TZYX,
    }:
        raise StreamingUnsupportedError(
            "image_cropping_task",
            f"unsupported image axes {image.image_layout.value!r} for cropping",
        )
    try:
        _crop_slices_for_image(
            image,
            kwargs.get("rectangle"),
            kwargs.get("crop_z", (0, 100)),
        )
    except Exception as error:
        raise StreamingUnsupportedError(
            "image_cropping_task", f"Invalid crop parameters: {error}"
        ) from error
    chunk_bytes = _chunk_bytes_or_refuse("image_cropping_task", image.lazy_data)
    return WorkingSet(
        unit_name="one cropped image chunk",
        decoded_input=chunk_bytes,
        output_buffers=chunk_bytes,
    )


def _check_set_voxel_size_streaming(kwargs: Mapping[str, Any]):
    try:
        VoxelSize(voxels_size=kwargs["voxel_size"])
    except Exception as error:
        raise StreamingUnsupportedError("set_voxel_size_task", str(error)) from error
    return WorkingSet(unit_name="metadata-only voxel-size update")


def _check_set_t_spacing_streaming(kwargs: Mapping[str, Any]):
    image = kwargs.get("image")
    try:
        if isinstance(image, PanSegImage):
            properties = image.properties.model_dump()
            properties["t_spacing"] = kwargs.get("t_spacing")
            properties["t_unit"] = kwargs.get("t_unit", "s")
            ImageProperties(**properties)
        else:
            t_spacing = kwargs.get("t_spacing")
            if t_spacing is not None and t_spacing <= 0:
                raise ValueError("Time spacing must be positive")
    except Exception as error:
        raise StreamingUnsupportedError("set_t_spacing_task", str(error)) from error
    return WorkingSet(unit_name="metadata-only time-spacing update")


def _paired_frame_shape(image: PanSegImage) -> tuple[int, ...]:
    if not image.is_timeseries:
        return tuple(image.shape)
    time_axis = image.time_axis
    assert time_axis is not None, "No time axis known!"
    return tuple(
        extent for index, extent in enumerate(image.shape) if index != time_axis
    )


def _check_image_pair_operation_streaming(kwargs: Mapping[str, Any]):
    operation = kwargs.get("operation")
    if operation not in _IMAGE_PAIR_OPERATIONS:
        raise StreamingUnsupportedError(
            "image_pair_operation_task", f"Unsupported operation: {operation}"
        )
    image1 = kwargs.get("image1")
    image2 = kwargs.get("image2")
    if not isinstance(image1, PanSegImage) or not isinstance(image2, PanSegImage):
        raise StreamingUnsupportedError(
            "image_pair_operation_task",
            "image1 and image2 must both be PanSegImage inputs",
        )
    normalize_input = bool(kwargs.get("normalize_input"))
    clip_output = bool(kwargs.get("clip_output"))
    normalize_output = bool(kwargs.get("normalize_output"))
    time_axis1 = image1.time_axis
    time_axis2 = image2.time_axis
    drop_axes1 = () if time_axis1 is None else (time_axis1,)
    drop_axes2 = () if time_axis2 is None else (time_axis2,)
    try:
        bytes1 = max_chunk_bytes(image1.lazy_data, drop_axes=drop_axes1)
        bytes2 = max_chunk_bytes(image2.lazy_data, drop_axes=drop_axes2)
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(
            "image_pair_operation_task",
            f"cannot estimate lazy chunk working set: {error}",
        ) from error
    shape1 = _paired_frame_shape(image1)
    shape2 = _paired_frame_shape(image2)
    if shape1 != shape2:
        raise StreamingUnsupportedError(
            "image_pair_operation_task",
            "Streaming image-pair operations require matching input shapes, "
            f"got {shape1} and {shape2}",
        )
    try:
        aligned_voxels = _pair_aligned_block_voxels(
            image1.lazy_data,
            image2.lazy_data,
            time_axis1=time_axis1,
            time_axis2=time_axis2,
        )
        dtype1 = np.dtype(image1.lazy_data.dtype)
        dtype2 = np.dtype(image2.lazy_data.dtype)
        output_dtype = _pair_output_dtype(
            dtype1,
            dtype2,
            operation,
            normalize_input,
            clip_output,
            normalize_output,
        )
        output_bytes = aligned_voxels * output_dtype.itemsize
        task_scratch = 0
        if normalize_input:
            normalized_itemsize1 = _normalized_block_dtype(dtype1).itemsize
            normalized_itemsize2 = _normalized_block_dtype(dtype2).itemsize
            task_scratch += aligned_voxels * (
                normalized_itemsize1 + normalized_itemsize2
            )
        if clip_output:
            pre_clip_dtype = _pair_output_dtype(
                dtype1,
                dtype2,
                operation,
                normalize_input,
                False,
                False,
            )
            task_scratch += aligned_voxels * pre_clip_dtype.itemsize
        if normalize_output:
            pre_normalize_dtype = _pair_output_dtype(
                dtype1,
                dtype2,
                operation,
                normalize_input,
                clip_output,
                False,
            )
            task_scratch += aligned_voxels * pre_normalize_dtype.itemsize
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(
            "image_pair_operation_task",
            f"cannot estimate pointwise working set metadata-only: {error}",
        ) from error
    return WorkingSet(
        unit_name="one pointwise image block",
        decoded_input=bytes1 + bytes2,
        task_scratch=task_scratch,
        output_buffers=output_bytes,
    )


_GAUSSIAN_TASK_NAME = "gaussian_smoothing_task"
_GAUSSIAN_SUPPORTED_SPATIAL_LAYOUTS = frozenset({"YX", "ZYX"})


def _gaussian_frame_shape(image: PanSegImage) -> tuple[int, ...]:
    """Spatial frame shape without the time axis, from metadata only."""
    return tuple(
        int(image.shape[axis]) for axis in image.image_layout.spatial_axis_indices
    )


def _gaussian_frame_chunks(
    image: PanSegImage,
) -> tuple[tuple[int, ...], ...]:
    """Spatial source chunk extents of one frame, from metadata only."""
    data = image.lazy_data
    lazy_chunks = getattr(data, "chunks", None)
    if lazy_chunks is not None:
        raw_chunks = tuple(
            lazy_chunks[axis] for axis in image.image_layout.spatial_axis_indices
        )
    else:
        raw_chunks = tuple((extent,) for extent in _gaussian_frame_shape(image))
    chunks = []
    for axis_chunks in raw_chunks:
        validated_axis: list[int] = []
        for extent in axis_chunks:
            if isinstance(extent, bool) or not isinstance(extent, numbers.Integral):
                raise ValueError(
                    "chunk metadata contains unknown or non-integer chunk size "
                    f"{extent!r}"
                )
            chunk_extent = int(extent)
            if chunk_extent < 0:
                raise ValueError(
                    f"chunk metadata contains a negative chunk size {chunk_extent}"
                )
            validated_axis.append(chunk_extent)
        chunks.append(tuple(validated_axis))
    return tuple(chunks)


def _gaussian_working_set(image: PanSegImage, sigma: Any) -> WorkingSet:
    frame_shape = _gaussian_frame_shape(image)
    sigma_array = plan_gaussian_sigma(frame_shape, sigma)
    halo = gaussian_halo(sigma_array)
    source_chunks = _gaussian_frame_chunks(image)
    output_chunks = gaussian_overlap_chunks(source_chunks, halo)
    output_shape = tuple(
        max(axis_chunks) if axis_chunks else 0 for axis_chunks in output_chunks
    )
    padded_shape = tuple(
        min(frame_extent, block_extent + 2 * axis_halo)
        for frame_extent, block_extent, axis_halo in zip(
            frame_shape, output_shape, halo, strict=True
        )
    )
    output_voxels = math.prod(output_shape)
    padded_voxels = math.prod(padded_shape)
    input_bytes = int(np.dtype(image.lazy_data.dtype).itemsize)
    output_bytes = int(np.dtype(np.float32).itemsize)
    halo_voxels = max(0, padded_voxels - output_voxels)
    return WorkingSet(
        unit_name="one padded Gaussian block and output",
        decoded_input=output_voxels * input_bytes,
        halos=halo_voxels * input_bytes,
        output_buffers=output_voxels * output_bytes,
    )


def _check_gaussian_smoothing_streaming(kwargs: Mapping[str, Any]) -> WorkingSet:
    image = kwargs.get("image")
    if not isinstance(image, PanSegImage):
        raise StreamingUnsupportedError(_GAUSSIAN_TASK_NAME, "image input is required")
    if image.is_multichannel:
        raise StreamingUnsupportedError(
            _GAUSSIAN_TASK_NAME,
            "Gaussian smoothing is not supported for multichannel images.",
        )
    spatial_layout = image.image_layout.spatial_axes
    if spatial_layout not in _GAUSSIAN_SUPPORTED_SPATIAL_LAYOUTS:
        raise StreamingUnsupportedError(
            _GAUSSIAN_TASK_NAME,
            f"unsupported spatial image layout {spatial_layout!r}; supported "
            f"layouts are: {', '.join(sorted(_GAUSSIAN_SUPPORTED_SPATIAL_LAYOUTS))}",
        )
    try:
        return _gaussian_working_set(image, kwargs.get("sigma"))
    except StreamingUnsupportedError:
        raise
    except (TypeError, ValueError, OverflowError) as error:
        raise StreamingUnsupportedError(
            _GAUSSIAN_TASK_NAME,
            f"cannot estimate Gaussian smoothing working set metadata-only: {error}",
        ) from error


@task_tracker(
    streaming=StreamingCapability(
        axes=frozenset({"YX", "ZYX"}),
        check=_check_gaussian_smoothing_streaming,
    )
)
@timepoint_map
def gaussian_smoothing_task(image: PanSegImage, sigma: float) -> PanSegImage:
    """
    Apply Gaussian smoothing to a PanSegImage object.

    Args:
        image (PanSegImage): input image
        sigma (float): standard deviation of the Gaussian kernel

    """
    if image.is_multichannel:
        raise ValueError("Gaussian smoothing is not supported for multichannel images.")

    if image.is_lazy:
        smoothed_data = image_gaussian_smoothing_lazy(image.lazy_data, sigma=sigma)
    else:
        data = image.get_data()
        smoothed_data = image_gaussian_smoothing(data, sigma=sigma)
    new_image = image.derive_new(smoothed_data, name=f"{image.name}_smoothed")
    return new_image


def _compute_slices_3d(rectangle, crop_z: tuple[int, int], shape):
    """
    Compute slices for cropping based on a given rectangle and z-slices.
    """
    z_slice = slice(*crop_z)
    if rectangle is None:
        return z_slice, slice(0, shape[1]), slice(0, shape[2])

    if len(np.unique(rectangle[:, 0])) != 1:
        raise ValueError("Invalid crop, the rextangle must be drawn in the XY plane.")

    x_start = max(rectangle[0, 1], 0)
    x_end = min(rectangle[2, 1], shape[1])
    x_slice = slice(x_start, x_end)

    y_start = max(rectangle[0, 2], 0)
    y_end = min(rectangle[2, 2], shape[2])
    y_slice = slice(y_start, y_end)
    return z_slice, x_slice, y_slice


def _compute_slices_2d(rectangle, shape):
    """
    Compute slices for cropping based on a given rectangle.
    """
    if rectangle is None:
        return slice(0, shape[0]), slice(0, shape[1])

    x_start = max(rectangle[0, 0], 0)
    x_end = min(rectangle[2, 0], shape[0])
    x_slice = slice(x_start, x_end)

    y_start = max(rectangle[0, 1], 0)
    y_end = min(rectangle[2, 1], shape[1])
    y_slice = slice(y_start, y_end)
    return x_slice, y_slice


def _cropping(data, crop_slices):
    """
    Apply cropping on the provided data based on the computed slices.
    """
    return data[crop_slices]


@task_tracker(
    streaming=StreamingCapability(check=_check_crop_streaming),
)
@timepoint_map(streaming_whole_image=True)
def image_cropping_task(
    image: PanSegImage, rectangle=None, crop_z: tuple[int, int] = (0, 100)
) -> PanSegImage:
    """
    Crop the image based on the given rectangle and z-slices.

    Args:
        image (PanSegImage): The image to be cropped.
        rectangle (Optional): Rectangle defining the region to crop.
        crop_z (tuple[int, int]): Z-slice range for cropping.

    Returns:
        PanSegImage: The cropped image.
    """
    if image.is_multichannel:
        raise ValueError("Cropping is not supported for multichannel images.")

    data = image.lazy_data

    # Compute crop slices on the spatial axes, leaving T untouched. Slicing a
    # lazy Dask array reads only the source chunks intersecting the crop.
    crop_slices = _crop_slices_for_image(image, rectangle, crop_z)

    # Perform cropping on the data
    cropped_data = _cropping(data, crop_slices)

    # Create and return a new PanSegImage object from the cropped data
    cropped_image = image.derive_new(cropped_data, name=f"{image.name}_cropped")

    return cropped_image


@task_tracker(streaming=StreamingCapability(check=_check_set_voxel_size_streaming))
@timepoint_map(streaming_whole_image=True)
def set_voxel_size_task(
    image: PanSegImage, voxel_size: tuple[float, float, float]
) -> PanSegImage:
    """Set the voxel size of an image.

    Property-only: the data is unchanged.

    Args:
        image (PanSegImage): input image
        voxel_size (tuple[float, float, float]): new voxel size
    """
    new_voxel_size = VoxelSize(voxels_size=voxel_size)
    new_image = image.derive_new(
        image.lazy_data,
        name=f"{image.name}_set_voxel_size",
        voxel_size=new_voxel_size,
        original_voxel_size=new_voxel_size,
    )
    return new_image


@task_tracker(streaming=StreamingCapability(check=_check_set_t_spacing_streaming))
@timepoint_map(streaming_whole_image=True)
def set_t_spacing_task(
    image: PanSegImage, t_spacing: float | None, t_unit: str = "s"
) -> PanSegImage:
    """Set the time spacing of a timeseries image.

    Note: on a timeseries input with a known spacing, t_spacing=None does
    not clear the restacked output's spacing - the restacked output takes
    the shared input spacing and the frame-by-frame loop warns about the
    fallback. It clears only when the input spacing is unknown or the
    input is a still image (which passes the loop through untouched).

    Args:
        image (PanSegImage): input image
        t_spacing (float | None): new time spacing in the given unit, or None
            to mark it unknown
        t_unit (str): unit of t_spacing (s, ms, µs/us, min or h); converted
            to the canonical unit seconds

    Returns:
        PanSegImage: new image with the new time spacing
    """
    effective_t_spacing = t_spacing
    effective_t_unit = t_unit
    if (
        image.is_timeseries
        and t_spacing is None
        and image.properties.t_spacing is not None
    ):
        # Mirror the frame-by-frame wrapper's shared-spacing fallback: the
        # whole-series streaming path has no restack step, so preserve the
        # known spacing here with the same warning.
        logger.warning(
            "Task %s: per-timepoint outputs carry no t_spacing, "
            "falling back to the inputs' shared t_spacing (%g s). "
            "Derive task outputs from their input (derive_new) or "
            "set t_spacing explicitly to avoid this.",
            "set_t_spacing_task",
            image.properties.t_spacing,
        )
        effective_t_spacing = image.properties.t_spacing
        effective_t_unit = "s"
    new_image = image.derive_new(
        image.lazy_data,
        name=f"{image.name}_set_t_spacing",
        t_spacing=effective_t_spacing,
        t_unit=effective_t_unit,
    )
    return new_image


@task_tracker(
    streaming=StreamingCapability(
        axes=_RESCALE_STREAMING_AXES,
        check=_check_rescale_to_shape_streaming,
    )
)
@timepoint_map
def image_rescale_to_shape_task(
    image: PanSegImage, new_shape: tuple[int, ...], order: int = 0
) -> PanSegImage:
    """Rescale an image to a new shape.

    In streaming mode all-ones spatial factors avoid pixel reads: still images
    return the input lazy array unchanged, while timeseries take the
    frame-mapped lazy restack metadata path.

    Args:
        image (PanSegImage): input image
        new_shape (tuple[int, ...]): new shape of the image
        order (int): order of the interpolation
    """
    scaling_factor, spatial_scaling_factor, spatial_factors = _shape_task_factors(
        image, new_shape
    )
    out_data = _rescale_task_data(image, scaling_factor, spatial_factors, order=order)

    if image.has_valid_voxel_size():
        out_voxel_size = image.voxel_size.voxelsize_from_factor(spatial_scaling_factor)
    else:
        out_voxel_size = VoxelSize()

    new_image = image.derive_new(
        out_data, name=f"{image.name}_reshaped", voxel_size=out_voxel_size
    )
    return new_image


@task_tracker(
    streaming=StreamingCapability(
        axes=_RESCALE_STREAMING_AXES,
        check=_check_rescale_to_voxel_size_streaming,
    )
)
@timepoint_map
def image_rescale_to_voxel_size_task(
    image: PanSegImage,
    new_voxels_size: tuple[float, float, float],
    new_unit: str,
    order: int = 0,
) -> PanSegImage:
    """Rescale an image to a new voxel size.

    If the voxel size is not defined in the input image, use the set voxel size task to set the voxel size.

    In streaming mode all-ones spatial factors avoid pixel reads: still images
    return the input lazy array unchanged, while timeseries take the
    frame-mapped lazy restack metadata path.

    Args:
        image (PanSegImage): input image
        new_voxel_size (VoxelSize): new voxel size
        new_unit: (str): unit, e.g. `um`
        order (int): order of the interpolation

    """
    new_voxel_size, scaling_factor, spatial_factors = _voxel_size_task_factors(
        image, new_voxels_size, new_unit
    )
    out_data = _rescale_task_data(image, scaling_factor, spatial_factors, order=order)
    new_image = image.derive_new(
        out_data, name=f"{image.name}_rescaled", voxel_size=new_voxel_size
    )
    return new_image


_LABEL_TRANSFORM_AXES = frozenset({"YX", "ZYX"})


def _label_frame_spatial_shape(image: PanSegImage) -> tuple[int, ...]:
    time_axis = image.time_axis
    if time_axis is None:
        return tuple(image.shape)
    return tuple(
        extent for index, extent in enumerate(image.shape) if index != time_axis
    )


def _validate_label_transform_image(
    image: Any, *, task_name: str, input_name: str
) -> PanSegImage:
    if not isinstance(image, PanSegImage):
        raise StreamingUnsupportedError(
            task_name, f"{input_name} input must be a PanSegImage"
        )
    spatial_axes = image.image_layout.spatial_axes
    if image.is_multichannel or spatial_axes not in _LABEL_TRANSFORM_AXES:
        raise StreamingUnsupportedError(
            task_name,
            f"unsupported image axes {image.image_layout.value!r} for "
            f"{input_name}; supported spatial axes: YX, ZYX",
        )
    return image


def _label_working_set_or_refuse(
    task_name: str, arrays, time_axes: tuple[int | None, ...], *, foreground: bool
):
    try:
        return label_transform_working_set(
            arrays, time_axes=time_axes, foreground=foreground
        )
    except (TypeError, ValueError) as error:
        raise StreamingUnsupportedError(
            task_name, f"cannot estimate lazy chunk working set: {error}"
        ) from error


def _check_biggest_instance_streaming(kwargs: Mapping[str, Any]):
    task_name = "set_biggest_instance_to_zero_task"
    image = _validate_label_transform_image(
        kwargs.get("image"), task_name=task_name, input_name="image"
    )
    if image.semantic_type != SemanticType.SEGMENTATION:
        raise StreamingUnsupportedError(
            task_name, "Input image must be a segmentation or mask image."
        )
    return _label_working_set_or_refuse(
        task_name,
        [image.lazy_data],
        (image.time_axis,),
        foreground=False,
    )


def _check_foreground_probability_streaming(kwargs: Mapping[str, Any]):
    task_name = "remove_false_positives_by_foreground_probability_task"
    segmentation = _validate_label_transform_image(
        kwargs.get("segmentation"), task_name=task_name, input_name="segmentation"
    )
    foreground = _validate_label_transform_image(
        kwargs.get("foreground"), task_name=task_name, input_name="foreground"
    )
    threshold = kwargs.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, numbers.Real)
        or not math.isfinite(float(threshold))
    ):
        raise StreamingUnsupportedError(
            task_name, f"threshold must be a finite number, got {threshold!r}"
        )
    dtype_refusal = _foreground_label_dtype_streaming_refusal(segmentation.dtype)
    if dtype_refusal is not None:
        raise StreamingUnsupportedError(task_name, dtype_refusal)
    if segmentation.image_layout.spatial_axes != foreground.image_layout.spatial_axes:
        raise StreamingUnsupportedError(
            task_name,
            "Segmentation and foreground probability must have the same spatial "
            f"axes, got {segmentation.image_layout.value!r} and "
            f"{foreground.image_layout.value!r}",
        )
    if _label_frame_spatial_shape(segmentation) != _label_frame_spatial_shape(
        foreground
    ):
        raise StreamingUnsupportedError(
            task_name,
            "Segmentation and foreground probability must have the same shape.",
        )
    return _label_working_set_or_refuse(
        task_name,
        [segmentation.lazy_data, foreground.lazy_data],
        (segmentation.time_axis, foreground.time_axis),
        foreground=True,
    )


def _refuse_relabel_streaming(kwargs: Mapping[str, Any]):
    raise StreamingUnsupportedError(
        "relabel_segmentation_task",
        "streaming relabeling is not supported: connected-component relabeling "
        "needs unbounded seam metadata across spatial blocks; run it in eager mode",
    )


def _refuse_nuclei_correction_streaming(kwargs: Mapping[str, Any]):
    raise StreamingUnsupportedError(
        "fix_over_under_segmentation_from_nuclei_task",
        "streaming nuclei-based correction is not supported: it needs dense "
        "cell/nuclei overlap tables and ROI-sized seeded watersheds; run it in "
        "eager mode",
    )


@task_tracker(
    streaming=StreamingCapability(
        axes=_LABEL_TRANSFORM_AXES, check=_check_foreground_probability_streaming
    )
)
@timepoint_map(broadcast=True)
def remove_false_positives_by_foreground_probability_task(
    segmentation: PanSegImage, foreground: PanSegImage, threshold: float
) -> list[PanSegImage]:
    """Remove false positives from a segmentation based on the foreground probability.

    On timeseries input the task runs per timepoint: label IDs are independent
    per timepoint, with no correspondence across timepoints. The foreground
    probability may be a still image, applied to every timepoint.

    In streaming mode, unsigned integer segmentation labels are supported;
    signed integer labels are refused before any pixel reads because eager
    ``relabel_sequential`` can upcast saturated signed dtypes. Streaming
    accumulates per-region foreground sums in float64 and compares the exact
    float64 mean to the Python float threshold, so classifications at the
    threshold boundary may differ from eager when eager's foreground-dtype
    mean/comparison rounds across the threshold; partitions and compact labels
    otherwise match eager.

    Args:
        segmentation (PanSegImage): input segmentation
        foreground (PanSegImage): input foreground probability
        threshold (float): threshold value

    """
    if segmentation.shape != foreground.shape:
        raise ValueError(
            "Segmentation and foreground probability must have the same shape."
        )

    if is_streaming():
        kept, removed = stream_remove_false_positives_by_foreground_probability(
            segmentation.lazy_data,
            foreground.lazy_data,
            threshold,
            task_name="remove_false_positives_by_foreground_probability_task",
        )
    else:
        kept, removed = remove_false_positives_by_foreground_probability(
            segmentation.get_data(), foreground.get_data(), threshold
        )
    image_kept = segmentation.derive_new(
        kept,
        name=f"{segmentation.name}_fg_filtered",
    )
    image_removed = segmentation.derive_new(
        removed,
        name=f"{segmentation.name}_false_positives",
    )
    return [image_kept, image_removed]


@task_tracker(streaming=StreamingCapability(check=_refuse_nuclei_correction_streaming))
@timepoint_map
def fix_over_under_segmentation_from_nuclei_task(
    cell_seg: PanSegImage,
    nuclei_seg: PanSegImage,
    threshold_merge: float,
    threshold_split: float,
    quantile_min: float,
    quantile_max: float,
    boundary: PanSegImage | None = None,
) -> PanSegImage:
    """
    Task to fix over- and under-segmentation of cells based on nuclear segmentation.

    On timeseries input the task runs per timepoint: label IDs are independent
    per timepoint, with no correspondence across timepoints.

    Args:
        cell_seg (PanSegImage): Input cell segmentation as a PanSegImage object.
        nuclei_seg (PanSegImage): Input nuclear segmentation as a PanSegImage object.
        threshold_merge (float): Threshold for merging cells, as a fraction (0-1).
        threshold_split (float): Threshold for splitting cells, as a fraction (0-1).
        quantile_min (float): Minimum quantile for filtering nuclei sizes, as a fraction (0-1).
        quantile_max (float): Maximum quantile for filtering nuclei sizes, as a fraction (0-1).
        boundary (PanSegImage | None, optional): Optional boundary probability map for segmentation refinement.

    Returns:
        PanSegImage: Corrected cell segmentation as a PanSegImage object.
    """
    corrected_data = fix_over_under_segmentation_from_nuclei(
        cell_seg.get_data(),
        nuclei_seg.get_data(),
        threshold_merge=threshold_merge,
        threshold_split=threshold_split,
        quantile_min=quantile_min,
        quantile_max=quantile_max,
        boundary=boundary.get_data() if boundary else None,
    )
    return cell_seg.derive_new(corrected_data, name=f"{cell_seg.name}_nuc_fixed")


@task_tracker(
    streaming=StreamingCapability(
        axes=_LABEL_TRANSFORM_AXES, check=_check_biggest_instance_streaming
    )
)
@timepoint_map
def set_biggest_instance_to_zero_task(
    image: PanSegImage, instance_could_be_zero: bool = False
) -> PanSegImage:
    """
    Task to set the largest segment in a segmentation image to zero.

    On timeseries input the task runs per timepoint: the largest instance is
    zeroed within each timepoint, and label IDs are independent across
    timepoints. Streaming preserves the eager output dtype (bool inputs are
    promoted to int64 by eager ``np.where``).

    Args:
        image (PanSegImage): Segmentation image to process.
        instance_could_be_zero (bool): If True, 0 might be an instance label,
        add 1 to all labels before processing.

    Returns:
        PanSegImage: New segmentation image with largest instance set to 0.
    """
    if not image.semantic_type == SemanticType.SEGMENTATION:
        raise ValueError("Input image must be a segmentation or mask image.")
    if is_streaming():
        logger.info(
            f"Streaming processing of {image.name} with shape {image.shape} and dtype {image.dtype}."
        )
        new_data = stream_set_biggest_instance_to_zero(
            image.lazy_data,
            instance_could_be_zero=instance_could_be_zero,
            task_name="set_biggest_instance_to_zero_task",
        )
    else:
        data = image.get_data()
        logger.info(
            f"Processing {image.name} with shape {data.shape} and max {data.max()}, min {data.min()}."
        )
        new_data = set_biggest_instance_to_zero(
            data, instance_could_be_zero=instance_could_be_zero
        )
    new_image = image.derive_new(new_data, name=f"{image.name}_bg0")
    return new_image


@task_tracker(streaming=StreamingCapability(check=_refuse_relabel_streaming))
@timepoint_map
def relabel_segmentation_task(
    image: PanSegImage, background: int | None = None
) -> PanSegImage:
    """
    Task to relabel a segmentation image contiguously, ensuring non-touching
    segments with the same ID are relabeled.

    On timeseries input the task runs per timepoint: connected components are
    renumbered per timepoint (spatial connectivity only), and label IDs are
    independent across timepoints.

    Args:
        image (PanSegImage): Segmentation image to process.

    Returns:
        PanSegImage: New segmentation image with relabeled instances.
    """
    if not image.semantic_type == SemanticType.SEGMENTATION:
        raise ValueError("Input image must be a segmentation or mask image.")
    data = image.get_data()
    new_data = relabel_segmentation(data, background=background)
    new_image = image.derive_new(new_data, name=f"{image.name}_relabeled")
    return new_image


@task_tracker(
    streaming=StreamingCapability(check=_check_image_pair_operation_streaming)
)
@timepoint_map(broadcast=True)
def image_pair_operation_task(
    image1: PanSegImage,
    image2: PanSegImage,
    operation: ImagePairOperation,
    normalize_input: bool = False,
    clip_output: bool = False,
    normalize_output: bool = False,
) -> PanSegImage:
    """
    Task to perform an operation on two images.

    Supports timepoint broadcasting for mixing time series and still images.

    Args:
        image1 (PanSegImage): First image to process.
        Image2 (PanSegImage): Second image to process.
        operation (str): Operation to perform on the images.
        normalize_input (bool): Normalize input images before processing.
        clip_output (bool): Clip output values to the range [0, 1].
        normalize_output (bool): Normalize output values to the range [0, 1].

    Returns:
        PanSegImage: New image resulting from the operation.
    """
    if is_streaming():
        result = process_images_lazy(
            image1.lazy_data,
            image2.lazy_data,
            operation=operation,
            normalize_input=normalize_input,
            clip_output=clip_output,
            normalize_output=normalize_output,
        )
    else:
        result = process_images(
            image1.get_data(),
            image2.get_data(),
            operation=operation,
            normalize_input=normalize_input,
            clip_output=clip_output,
            normalize_output=normalize_output,
        )
    new_image = image1.derive_new(
        result, name=f"{image1.name}_{operation}_{image2.name}"
    )
    return new_image
