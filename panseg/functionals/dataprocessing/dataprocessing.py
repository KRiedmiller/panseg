import math
from collections.abc import Iterator, Sequence
from itertools import product
from typing import Any, Literal

import dask
import dask.array as da
import numpy as np
from scipy.ndimage import zoom
from skimage.filters import median  # pylint: disable=no-name-in-module
from skimage.morphology import ball, disk
from vigra import gaussianSmoothing

from panseg.core.streaming import _propagate_streaming_unet_output


def compute_scaling_factor(
    input_voxel_size: tuple[float, float, float],
    output_voxel_size: tuple[float, float, float],
) -> tuple[float, float, float]:
    """
    Compute the scaling factor to rescale an image from input voxel size to output voxel size.
    """
    scaling = tuple(
        i_size / o_size for i_size, o_size in zip(input_voxel_size, output_voxel_size)
    )
    if len(scaling) != 3:
        raise ValueError(
            f"Expected scaling factor to be 3D, but got {len(scaling)}D input"
        )
    return scaling


def compute_scaling_voxelsize(
    input_voxel_size: tuple[float, float, float],
    scaling_factor: tuple[float, float, float],
) -> tuple[float, float, float]:
    """
    Compute the output voxel size after scaling an image with a given scaling factor.
    """
    output_voxel_size = tuple(
        i_size / s_size for i_size, s_size in zip(input_voxel_size, scaling_factor)
    )
    if len(output_voxel_size) != 3:
        raise ValueError(
            f"Expected output voxel size to be 3D, but got {len(output_voxel_size)}D input"
        )
    return output_voxel_size


def scale_image_to_voxelsize(
    image: np.ndarray,
    input_voxel_size: tuple[float, float, float],
    output_voxel_size: tuple[float, float, float],
    order: int = 0,
) -> np.ndarray:
    """
    Scale an image from a given voxel size to another voxel size.

    Args:
        image (np.ndarray): Input image to scale
        input_voxel_size (tuple[float, float, float]): Input voxel size
        output_voxel_size (tuple[float, float, float]): Output voxel size
        order (int): Interpolation order, must be 0 for segmentation and 1, 2 for images

    Returns:
        scaled_image (np.ndarray): Scaled image as numpy array
    """
    factor = compute_scaling_factor(input_voxel_size, output_voxel_size)
    return image_rescale(image, factor, order=order)


def image_rescale(image: np.ndarray, factor: tuple, order: int) -> np.ndarray:
    """
    Scale an image by a given factor in each dimension.
    factor should have dimensionality of image.
    If image is 2d factor can be 3d and padded with a 1.0 in first place.

    Args:
        image (np.ndarray): Input image to scale
        factor (tuple): Scaling factor in each dimension
        order (int): Interpolation order, must be 0 for segmentation and 1, 2 for images

    Returns:
        scaled_image (np.ndarray): Scaled image as numpy array
    """
    if all([f == 1.0 for f in factor]):
        return image
    if len(factor) != image.ndim:
        if image.ndim == 2 and len(factor) == 3 and factor[0] == 1.0:
            factor = factor[1:]
        else:
            raise ValueError(
                f"Image and factor do not align: img shape {image.shape}, factor len {len(factor)}"
            )
    return zoom(image, zoom=factor, order=order)


def image_median(image: np.ndarray, radius: int) -> np.ndarray:
    """
    Apply median smoothing on an image with a given radius.

    Args:
        image (np.ndarray): Input image to apply median smoothing.
        radius (int): Radius of the median filter.

    Returns:
        np.ndarray: Median smoothed image.
    """
    if radius <= 0:
        raise ValueError("Radius must be a positive integer.")

    if image.ndim == 2:
        # 2D image
        return median(image, disk(radius))
    elif image.ndim == 3:
        if image.shape[0] == 1:
            # Single slice (ZYX or YX) case
            return median(image[0], disk(radius)).reshape(image.shape)
        else:
            # 3D image
            return median(image, ball(radius))
    else:
        raise ValueError(
            "Unsupported image dimensionality. Image must be either 2D or 3D."
        )


def plan_gaussian_sigma(shape: Sequence[int], sigma: float) -> np.ndarray:
    """Plan the per-axis effective Gaussian sigma from the full frame shape.

    Metadata-only: validates ``sigma`` and clamps it against every axis of the
    full frame, without reading pixels. Negative and NaN sigma values are
    rejected; ``+inf`` clamps to the shape maximum, and singleton axes clamp
    to zero.
    """
    try:
        sigma_value = float(sigma)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Gaussian smoothing sigma must be a non-negative scalar, got {sigma!r}"
        ) from error
    if math.isnan(sigma_value) or sigma_value < 0:
        raise ValueError(
            f"Gaussian smoothing sigma must be non-negative and not NaN, got {sigma!r}"
        )
    frame_shape = tuple(int(extent) for extent in shape)
    max_sigma = (np.array(frame_shape) - 1) / 3
    return np.minimum(max_sigma, np.ones(max_sigma.ndim) * sigma_value)


def gaussian_halo(sigma_array: np.ndarray) -> tuple[int, ...]:
    """Exact VIGRA kernel radius per axis for an effective sigma vector."""
    return tuple(
        0
        if float(axis_sigma) == 0
        else max(1, math.floor(3.0 * float(axis_sigma) + 0.5))
        for axis_sigma in sigma_array
    )


def gaussian_overlap_chunks(
    source_chunks: Sequence[Sequence[int]], halo: Sequence[int]
) -> tuple[tuple[int, ...], ...]:
    """Output chunk geometry Dask's overlap mapping forms for a given halo."""
    output_chunks = []
    for axis_chunks, axis_halo in zip(source_chunks, halo, strict=True):
        if not axis_chunks:
            output_chunks.append(tuple(axis_chunks))
            continue
        try:
            combined = da.overlap.ensure_minimum_chunksize(
                int(axis_halo), tuple(int(extent) for extent in axis_chunks)
            )
        except ValueError as error:
            raise ValueError(f"cannot form Gaussian block: {error}") from error
        output_chunks.append(tuple(int(size) for size in combined))
    return tuple(output_chunks)


def apply_gaussian(block: np.ndarray, sigma_array: np.ndarray) -> np.ndarray:
    """Apply VIGRA's Gaussian smoothing to one block with a planned sigma vector."""
    return gaussianSmoothing(block.astype("float32"), sigma_array)


def image_gaussian_smoothing(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Apply gaussian smoothing on an image with a given sigma.

    Args:
        image (np.ndarray): Input image to apply gaussian smoothing
        sigma (float): Sigma value for gaussian smoothing

    Returns:
        smoothed_image (np.ndarray): Gaussian smoothed image as numpy array
    """
    sigma_array = plan_gaussian_sigma(image.shape, sigma)
    return apply_gaussian(image, sigma_array)


def image_gaussian_smoothing_lazy(
    data: np.ndarray | da.Array, sigma: float
) -> da.Array:
    """Lazily smooth a frame with VIGRA on padded blocks.

    The effective sigma vector is planned once from the full frame shape and
    passed unchanged to every padded block. Each block receives its real
    neighbors inside the image through a per-axis halo; at the true image
    border no synthetic padding is added and VIGRA's own whole-sample
    reflection is used. The output is element-exact to
    :func:`image_gaussian_smoothing`.
    """
    if not isinstance(data, da.Array):
        data = da.from_array(np.asarray(data))
    sigma_array = plan_gaussian_sigma(data.shape, sigma)
    depth = gaussian_halo(sigma_array)
    return da.map_overlap(
        apply_gaussian,
        data,
        depth=depth,
        boundary="none",
        dtype=np.float32,
        meta=np.empty((0,), dtype=np.float32),
        allow_rechunk=True,
        sigma_array=sigma_array,
    )


ImageLayout = Literal["ZYX", "YX", "CZYX", "CYX"]


def fix_layout_to_YX(data: np.ndarray, input_layout: ImageLayout) -> np.ndarray:
    """
    Fix the layout of the input data from any supported layout to YX layout.

    Args:
        data (np.ndarray): Input data
        input_layout (ImageLayout): Input layout of the data

    Returns:
        np.ndarray: Data in YX layout
    """
    if input_layout == "ZYX":
        if data.shape[0] != 1:
            raise ValueError("Cannot convert multi-channel image ZYX to YX layout")
        _data = data[0]

    elif input_layout == "YX":
        _data = data

    elif input_layout == "CZYX":
        if data.shape[0] != 1 and data.shape[1] != 1:
            raise ValueError("Cannot convert multi-channel image CZYX to YX layout")
        _data = data[0, 0]

    elif input_layout == "CYX":
        if data.shape[0] != 1:
            raise ValueError("Cannot convert multi-channel image CYX to YX layout")
        _data = data[0]
    else:
        raise ValueError(f"Unsupported input layout {input_layout}")

    if _data.ndim != 2:
        raise ValueError(f"Expected 2D image, but got {_data.ndim}D image")

    return _data


def fix_layout_to_ZYX(data: np.ndarray, input_layout: ImageLayout) -> np.ndarray:
    """
    Fix the layout of the input data from any supported layout to ZYX layout.

    Args:
        data (np.ndarray): Input data
        input_layout (ImageLayout): Input layout of the data

    Returns:
        np.ndarray: Data in ZYX layout
    """
    if input_layout == "ZYX":
        _data = data

    elif input_layout == "YX":
        _data = data[None, ...]

    elif input_layout == "CZYX":
        if data.shape[0] != 1:
            raise ValueError("Cannot convert multi-channel image CZYX to ZYX layout")
        _data = data[0]

    elif input_layout == "CYX":
        _data = data

    else:
        raise ValueError(f"Unsupported input layout {input_layout}")

    if _data.ndim != 3:
        raise ValueError(f"Expected 3D image, but got {_data.ndim}D image")

    return _data


def fix_layout_to_CZYX(data: np.ndarray, input_layout: ImageLayout) -> np.ndarray:
    """
    Fix the layout of the input data from any supported layout to CZYX layout.

    Args:
        data (np.ndarray): Input data
        input_layout (ImageLayout): Input layout of the data
    """
    if input_layout == "ZYX":
        _data = data[None, ...]

    elif input_layout == "YX":
        _data = data[None, None, ...]

    elif input_layout == "CZYX":
        _data = data

    elif input_layout == "CYX":
        _data = data[:, None, ...]

    else:
        raise ValueError(f"Unsupported input layout {input_layout}")

    if _data.ndim != 4:
        raise ValueError(f"Expected 4D image, but got {_data.ndim}D image")

    return _data


def fix_layout_to_CYX(data: np.ndarray, input_layout: ImageLayout) -> np.ndarray:
    """
    Fix the layout of the input data from any supported layout to CYX layout.

    Args:
        data (np.ndarray): Input data
        input_layout (ImageLayout): Input layout of the data

    Returns:
        np.ndarray: Data in CYX layout
    """
    if input_layout == "ZYX":
        if data.shape[0] != 1:
            raise ValueError("Cannot convert multi-channel image ZYX to CYX layout")
        _data = data

    elif input_layout == "YX":
        if data.shape[0] != 1:
            raise ValueError("Cannot convert multi-channel image YX to CYX layout")
        _data = data[None, ...]

    elif input_layout == "CZYX":
        if data.shape[1] != 1:
            raise ValueError("Cannot convert multi-channel image CZYX to CYX layout")
        _data = data[:, 0]

    elif input_layout == "CYX":
        _data = data

    else:
        raise ValueError(f"Unsupported input layout {input_layout}")

    if _data.ndim != 3:
        raise ValueError(f"Expected 3D image, but got {_data.ndim}D image")

    return _data


def fix_layout(
    data: np.ndarray, input_layout: ImageLayout, output_layout: ImageLayout
) -> np.ndarray:
    """
    Fix the layout of the input data from any supported layout to the desired output layout.

    Args:
        data (np.ndarray): Input data
        input_layout (ImageLayout): Input layout of the data
        output_layout (ImageLayout): Desired output layout of the data

    Returns:
        np.ndarray: Data in the desired output layout
    """
    if output_layout == "ZYX":
        result = fix_layout_to_ZYX(data, input_layout)

    elif output_layout == "YX":
        result = fix_layout_to_YX(data, input_layout)

    elif output_layout == "CZYX":
        result = fix_layout_to_CZYX(data, input_layout)

    elif output_layout == "CYX":
        result = fix_layout_to_CYX(data, input_layout)

    else:
        raise ValueError(f"Unsupported output layout {output_layout}")
    _propagate_streaming_unet_output(data, result)
    return result


def normalization_bounds(
    data: np.ndarray | da.Array,
) -> tuple[np.generic | da.Array, np.generic | da.Array]:
    """Return the global min/max normalization operands of ``data``.

    NumPy inputs return scalar min/max values; Dask inputs return lazy scalar
    reductions so callers can compose normalization without reading pixels.
    This is the shared metadata/bounds seam used by ``normalize_01`` and
    streaming algorithms that cache bounds once for a multi-pass reduction.
    """
    if isinstance(data, da.Array):
        return da.min(data), da.max(data)
    return np.min(data), np.max(data)


def normalization_denominator(minimum, maximum, eps=1e-12) -> np.generic | da.Array:
    """Return the float32 denominator matching ``normalize_01`` arithmetic."""
    if isinstance(minimum, da.Array) or isinstance(maximum, da.Array):
        return (maximum - minimum + eps).astype("float32")
    return np.asarray(maximum - minimum + eps, dtype=np.float32)


def normalize_01_with_bounds(
    data: np.ndarray | da.Array, minimum, maximum, eps=1e-12
) -> np.ndarray | da.Array:
    """Normalize ``data`` with precomputed bounds and the shared arithmetic.

    This matches ``normalize_01(data, eps)`` for every dtype without rescanning
    the data for min/max; streaming callers compute the bounds once in a
    bounded first pass and reuse them per plane.
    """
    return (data - minimum) / normalization_denominator(minimum, maximum, eps)


def compute_normalization_bounds(
    data: np.ndarray | da.Array,
    *,
    scheduler: str | None = None,
) -> tuple[object, object]:
    """Compute global min/max once for a concrete or lazy array.

    For Dask input both reductions are computed together with the requested
    scheduler so shared source chunks are read once for the bounds pass.
    """
    minimum, maximum = normalization_bounds(data)
    if isinstance(data, da.Array):
        kwargs = {} if scheduler is None else {"scheduler": scheduler}
        minimum, maximum = dask.compute(minimum, maximum, **kwargs)
    return minimum, maximum


def normalize_01(data: np.ndarray | da.Array, eps=1e-12) -> np.ndarray | da.Array:
    """
    Normalize an array between 0 and 1 and converts it to float32.

    NumPy input returns a NumPy array. Dask input returns a lazy Dask array
    built from the min/max reduction scalars, so the full transformed array
    is never materialized eagerly.

    Args:
        data (np.ndarray | da.Array): Input array
        eps (float): A small value added to the denominator for numerical stability

    Returns:
        normalized_data (np.ndarray | da.Array): Normalized array
    """
    minimum, maximum = normalization_bounds(data)
    return normalize_01_with_bounds(data, minimum, maximum, eps=eps)


def select_channel(data: np.ndarray, channel: int, channel_axis: int = 0) -> np.ndarray:
    """
    Select a channel from a numpy array with shape (C x Z x Y x X) or (C x Y x X) or (Z x C x Y x X)

    Args:
        data (np.ndarray): Input numpy array
        channel (int): Channel to select
        channel_axis (int): Channel axis

    Returns:
        selected_channel (np.ndarray): Selected channel as numpy array
    """
    return np.take(data, channel, axis=channel_axis)


def normalize_01_channel_wise(
    data: np.ndarray | da.Array, channel_axis: int = 0, eps=1e-12
) -> np.ndarray | da.Array:
    """
    Normalize each channel of an array between 0 and 1 and converts it to float32.

    Args:
        data (np.ndarray | da.Array): Input array
        channel_axis (int): Channel axis
        eps (float): A small value added to the denominator for numerical stability

    Returns:
        np.ndarray | da.Array: Normalized array
    """
    if isinstance(data, da.Array):
        moved = da.moveaxis(data, channel_axis, 0)
        normalized_channels = da.stack(
            [normalize_01(moved[index], eps=eps) for index in range(moved.shape[0])],
            axis=0,
        )
        return da.moveaxis(normalized_channels, 0, channel_axis)

    # Move the channel axis to the first axis
    data = np.moveaxis(data, channel_axis, 0)

    # Normalize each channel independently
    normalized_channels = np.array([normalize_01(channel, eps=eps) for channel in data])

    # Move the axis back to its original position
    return np.moveaxis(normalized_channels, 0, channel_axis)


ImagePairOperation = Literal["add", "multiply", "subtract", "divide", "max"]


def process_images(
    image1: np.ndarray,
    image2: np.ndarray,
    operation: ImagePairOperation,
    normalize_input: bool = False,
    clip_output: bool = False,
    normalize_output: bool = True,
) -> np.ndarray:
    """
    General function for performing image operations with optional preprocessing and post-processing.

    Args:
        image1 (np.ndarray): First input image.
        image2 (np.ndarray): Second input image.
        operation (str): Operation to perform ('add', 'multiply', 'subtract', 'divide', 'max').
        normalize_input (bool): Whether to normalize the input images to the range [0, 1]. Default is False.
        clip_output (bool): Whether to clip the resulting image values to the range [0, 1]. Default is False.
        normalize_output (bool): Whether to normalize the output image to the range [0, 1]. Default is True.

    Returns:
        np.ndarray: The resulting image after performing the operation.
    """
    # Preprocessing: Normalize input images if specified
    if normalize_input:
        image1, image2 = normalize_01(image1), normalize_01(image2)

    # Perform the specified operation
    if operation == "add":
        result = image1 + image2
    elif operation == "multiply":
        result = image1 * image2
    elif operation == "subtract":
        result = image1 - image2
    elif operation == "divide":
        result = image1 / image2
    elif operation == "max":
        result = np.maximum(image1, image2)
    else:
        raise ValueError(f"Unsupported operation: {operation}")

    # Post-processing: Clip and/or normalize output if specified
    if clip_output:
        result = np.clip(result, 0, 1)
    if normalize_output:
        result = normalize_01(result)

    return result


class _LazyArrayVolume:
    """Array reference passed into delayed tasks without graph traversal.

    Wrapping a Dask array keeps Dask from materializing it as a task argument
    or building a graph where reduction and apply blocks share the same source
    chunks (which could retain the full input). Each task reads only its own
    bounded slice through the wrapped array.
    """

    def __init__(self, array):
        self.array = array

    def __dask_tokenize__(self):
        if isinstance(self.array, da.Array):
            return ("panseg-lazy-array-volume", self.array.name)
        return ("panseg-numpy-array-volume", id(self.array))


def _array_chunk_boundaries(
    array, *, drop_axis: int | None = None
) -> tuple[tuple[int, ...], ...]:
    if isinstance(array, da.Array):
        chunks_per_axis = array.chunks
    else:
        chunks_per_axis = tuple((int(extent),) for extent in array.shape)
    boundaries = []
    for axis_index, axis_chunks in enumerate(chunks_per_axis):
        if drop_axis is not None and axis_index == drop_axis:
            continue
        axis_boundaries = [0]
        for size in axis_chunks:
            axis_boundaries.append(axis_boundaries[-1] + int(size))
        boundaries.append(tuple(axis_boundaries))
    return tuple(boundaries)


def _union_boundaries(
    boundary_sets: Sequence[tuple[tuple[int, ...], ...]],
) -> tuple[tuple[int, ...], ...]:
    per_axis = zip(*boundary_sets)
    return tuple(
        tuple(
            sorted(set().union(*(axis_boundaries for axis_boundaries in axis_bounds)))
        )
        for axis_bounds in per_axis
    )


def _union_chunk_boundaries(
    arrays: Sequence,
) -> tuple[tuple[int, ...], ...]:
    return _union_boundaries([_array_chunk_boundaries(array) for array in arrays])


def _iter_boundary_selections(
    boundaries: tuple[tuple[int, ...], ...],
) -> Iterator[tuple[slice, ...]]:
    axis_ranges = [range(len(boundaries_axis) - 1) for boundaries_axis in boundaries]
    for indices in product(*axis_ranges):
        yield tuple(
            slice(boundaries_axis[index], boundaries_axis[index + 1])
            for boundaries_axis, index in zip(boundaries, indices)
        )


def _read_lazy_block(array, selection: tuple[slice, ...]) -> np.ndarray:
    if isinstance(array, da.Array):
        return np.asarray(array[selection].compute(scheduler="single-threaded"))
    return np.asarray(array[selection])


def _combine_bounds(
    accumulated: tuple[Any, Any] | None, block: np.ndarray
) -> tuple[Any, Any]:
    block_min = np.min(block)
    block_max = np.max(block)
    if accumulated is None:
        return block_min, block_max
    previous_min, previous_max = accumulated
    return np.minimum(previous_min, block_min), np.maximum(previous_max, block_max)


def _compute_array_bounds(volume: _LazyArrayVolume):
    """One sequential min/max reduction pass over the source's own chunks."""
    array = volume.array
    boundaries = _array_chunk_boundaries(array)
    bounds = None
    for selection in _iter_boundary_selections(boundaries):
        block = _read_lazy_block(array, selection)
        bounds = _combine_bounds(bounds, block)
    return bounds


def _normalize_block_with_bounds(
    block: np.ndarray, bounds: tuple[Any, Any], eps: float = 1e-12
) -> np.ndarray:
    min_value, max_value = bounds
    denominator = max_value - min_value + eps
    if hasattr(denominator, "astype"):
        denominator = denominator.astype("float32")
    else:
        denominator = np.asarray(denominator).astype("float32")
    return (block - min_value) / denominator


def _apply_operation_block(
    image1: np.ndarray, image2: np.ndarray, operation: ImagePairOperation
) -> np.ndarray:
    if operation == "add":
        return image1 + image2
    if operation == "multiply":
        return image1 * image2
    if operation == "subtract":
        return image1 - image2
    if operation == "divide":
        return image1 / image2
    if operation == "max":
        return np.maximum(image1, image2)
    raise ValueError(f"Unsupported operation: {operation}")


def _apply_pair_block(
    block1: np.ndarray,
    block2: np.ndarray,
    operation: ImagePairOperation,
    *,
    normalize_input: bool,
    clip_output: bool,
    normalize_output: bool,
    bounds1,
    bounds2,
    output_bounds,
) -> np.ndarray:
    if normalize_input:
        block1 = _normalize_block_with_bounds(block1, bounds1)
        block2 = _normalize_block_with_bounds(block2, bounds2)
    result = _apply_operation_block(block1, block2, operation)
    if clip_output:
        result = np.clip(result, 0, 1)
    if normalize_output:
        result = _normalize_block_with_bounds(result, output_bounds)
    return result


def _chunks_from_boundaries(
    boundaries: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            boundary_next - boundary_start
            for boundary_start, boundary_next in zip(
                axis_boundaries[:-1], axis_boundaries[1:]
            )
        )
        for axis_boundaries in boundaries
    )


def _transform_pair_array(
    image1,
    image2,
    aligned_chunks: tuple[tuple[int, ...], ...],
    operation: ImagePairOperation,
    *,
    normalize_input: bool,
    clip_output: bool,
    normalize_output: bool,
    bounds1,
    bounds2,
    output_bounds,
    dtype: np.dtype,
) -> da.Array:
    aligned1 = _aligned_lazy_array(image1, aligned_chunks)
    aligned2 = _aligned_lazy_array(image2, aligned_chunks)
    return da.map_blocks(
        _apply_pair_blocks,
        aligned1,
        aligned2,
        dtype=dtype,
        operation=operation,
        normalize_input=normalize_input,
        clip_output=clip_output,
        normalize_output=normalize_output,
        bounds1=bounds1,
        bounds2=bounds2,
        output_bounds=output_bounds,
    )


def _compute_output_bounds(
    volume1: _LazyArrayVolume,
    volume2: _LazyArrayVolume,
    boundaries: tuple[tuple[int, ...], ...],
    operation: ImagePairOperation,
    normalize_input: bool,
    clip_output: bool,
    bounds1,
    bounds2,
):
    """One bounded reduction pass over the transformed (pre-normalized) blocks."""
    aligned_chunks = _chunks_from_boundaries(boundaries)
    dtype = _pair_output_dtype(
        np.dtype(volume1.array.dtype),
        np.dtype(volume2.array.dtype),
        operation,
        normalize_input,
        clip_output,
        False,
    )
    transformed = _transform_pair_array(
        volume1.array,
        volume2.array,
        aligned_chunks,
        operation,
        normalize_input=normalize_input,
        clip_output=clip_output,
        normalize_output=False,
        bounds1=bounds1,
        bounds2=bounds2,
        output_bounds=None,
        dtype=dtype,
    )
    min_value, max_value = da.compute(
        transformed.min(),
        transformed.max(),
        scheduler="single-threaded",
    )
    return min_value, max_value


def _apply_pair_blocks(
    block1: np.ndarray,
    block2: np.ndarray,
    *,
    operation: ImagePairOperation,
    normalize_input: bool,
    clip_output: bool,
    normalize_output: bool,
    bounds1,
    bounds2,
    output_bounds,
) -> np.ndarray:
    return _apply_pair_block(
        block1,
        block2,
        operation,
        normalize_input=normalize_input,
        clip_output=clip_output,
        normalize_output=normalize_output,
        bounds1=bounds1,
        bounds2=bounds2,
        output_bounds=output_bounds,
    )


def _pair_output_dtype(
    dtype1: np.dtype,
    dtype2: np.dtype,
    operation: ImagePairOperation,
    normalize_input: bool,
    clip_output: bool,
    normalize_output: bool,
) -> np.dtype:
    """Infer the output dtype with tiny metadata-only NumPy probes."""
    with np.errstate(all="ignore"):
        probe1 = np.ones(1, dtype=dtype1)
        probe2 = np.ones(1, dtype=dtype2)
        if normalize_input:
            probe1 = normalize_01(probe1)
            probe2 = normalize_01(probe2)
        result = _apply_operation_block(probe1, probe2, operation)
        if clip_output:
            result = np.clip(result, 0, 1)
        if normalize_output:
            result = normalize_01(result)
        return np.dtype(result.dtype)


def _normalized_block_dtype(dtype: np.dtype) -> np.dtype:
    """Metadata-only dtype of a block normalized by ``_normalize_block_with_bounds``."""
    probe = np.ones(2, dtype=dtype)
    with np.errstate(all="ignore"):
        normalized = _normalize_block_with_bounds(probe, (probe.min(), probe.max()))
    return np.dtype(normalized.dtype)


def _pair_aligned_block_voxels(
    array1,
    array2,
    *,
    time_axis1: int | None = None,
    time_axis2: int | None = None,
) -> int:
    """Largest output frame block voxel count after aligning both chunk grids.

    The lazy pair operation rechunks both paired frame inputs to the union of
    their chunk boundaries, so an output block is a product of one union chunk
    length per paired frame axis. Time axes are dropped from timeseries chunk
    metadata to match frame-mapped execution, where each input is a
    single-timepoint view with the T axis removed. Only chunk/shape metadata is
    inspected; no pixels are read.
    """
    boundaries = _union_boundaries(
        (
            _array_chunk_boundaries(array1, drop_axis=time_axis1),
            _array_chunk_boundaries(array2, drop_axis=time_axis2),
        )
    )
    chunks = _chunks_from_boundaries(boundaries)
    return math.prod(max(axis_chunks) for axis_chunks in chunks if len(axis_chunks) > 0)


def _aligned_lazy_array(array, chunks: tuple[tuple[int, ...], ...]) -> da.Array:
    if isinstance(array, da.Array):
        return array.rechunk(chunks)
    return da.from_array(array, chunks=chunks)


def process_images_lazy(
    image1,
    image2,
    operation: ImagePairOperation,
    normalize_input: bool = False,
    clip_output: bool = False,
    normalize_output: bool = True,
) -> da.Array:
    """Lazy pointwise image-pair operation with bounded normalization passes.

    The output graph is block-aligned to the union of both inputs' chunk
    boundaries. Without normalization every output block directly applies the
    operation/clip to its aligned input blocks. Normalization uses one
    sequential min/max reduction pass per required domain (input arrays and/or
    the post-operation clipped result), shared by all output blocks, followed
    by a lazy blockwise apply pass. No full transformed array is materialized.
    """
    if operation not in {"add", "multiply", "subtract", "divide", "max"}:
        raise ValueError(f"Unsupported operation: {operation}")
    if tuple(image1.shape) != tuple(image2.shape):
        raise ValueError(
            "Streaming image-pair operations require inputs with the same shape, "
            f"got {tuple(image1.shape)} and {tuple(image2.shape)}"
        )

    boundaries = _union_chunk_boundaries([image1, image2])
    volume1 = _LazyArrayVolume(image1)
    volume2 = _LazyArrayVolume(image2)

    dtype = _pair_output_dtype(
        np.dtype(image1.dtype),
        np.dtype(image2.dtype),
        operation,
        normalize_input,
        clip_output,
        normalize_output,
    )

    bounds1 = None
    bounds2 = None
    if normalize_input:
        bounds1 = da.core.delayed(_compute_array_bounds)(volume1)
        bounds2 = da.core.delayed(_compute_array_bounds)(volume2)

    output_bounds = None
    if normalize_output:
        output_bounds = da.core.delayed(_compute_output_bounds)(
            volume1,
            volume2,
            boundaries,
            operation,
            normalize_input,
            clip_output,
            bounds1,
            bounds2,
        )

    aligned_chunks = _chunks_from_boundaries(boundaries)
    return _transform_pair_array(
        image1,
        image2,
        aligned_chunks,
        operation,
        normalize_input=normalize_input,
        clip_output=clip_output,
        normalize_output=normalize_output,
        bounds1=bounds1,
        bounds2=bounds2,
        output_bounds=output_bounds,
        dtype=dtype,
    )


def add_images(
    image1: np.ndarray,
    image2: np.ndarray,
    clip_output: bool = False,
    normalize_output: bool = True,
    normalize_input: bool = False,
) -> np.ndarray:
    """
    Adds two images with optional preprocessing and post-processing.
    """
    return process_images(
        image1,
        image2,
        operation="add",
        clip_output=clip_output,
        normalize_output=normalize_output,
        normalize_input=normalize_input,
    )


def multiply_images(
    image1: np.ndarray,
    image2: np.ndarray,
    clip_output: bool = False,
    normalize_output: bool = True,
    normalize_input: bool = False,
) -> np.ndarray:
    """
    Multiplies two images with optional preprocessing and post-processing.
    """
    return process_images(
        image1,
        image2,
        operation="multiply",
        clip_output=clip_output,
        normalize_output=normalize_output,
        normalize_input=normalize_input,
    )


def subtract_images(
    image1: np.ndarray,
    image2: np.ndarray,
    clip_output: bool = False,
    normalize_output: bool = True,
    normalize_input: bool = False,
) -> np.ndarray:
    """
    Subtracts the second image from the first with optional preprocessing and post-processing.
    """
    return process_images(
        image1,
        image2,
        operation="subtract",
        clip_output=clip_output,
        normalize_output=normalize_output,
        normalize_input=normalize_input,
    )


def divide_images(
    image1: np.ndarray,
    image2: np.ndarray,
    clip_output: bool = False,
    normalize_output: bool = True,
    normalize_input: bool = False,
) -> np.ndarray:
    """
    Divides the first image by the second with optional preprocessing and post-processing.
    """
    return process_images(
        image1,
        image2,
        operation="divide",
        clip_output=clip_output,
        normalize_output=normalize_output,
        normalize_input=normalize_input,
    )


def max_images(
    image1: np.ndarray,
    image2: np.ndarray,
    clip_output: bool = False,
    normalize_output: bool = True,
    normalize_input: bool = False,
) -> np.ndarray:
    """
    Computes the pixel-wise maximum of two images with optional preprocessing and post-processing.
    """
    return process_images(
        image1,
        image2,
        operation="max",
        clip_output=clip_output,
        normalize_output=normalize_output,
        normalize_input=normalize_input,
    )
