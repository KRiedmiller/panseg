"""Shared streaming spatial resampling planner and block evaluator.

The planner is pure and metadata-only: it computes the SciPy ``zoom`` legacy
output grid for spatial axes and derives the exact clipped input crop of every
output block. The evaluator applies one planned block to its already-cropped
source data. ``resample_lazy_array`` uses both to construct a lazy block graph
over a Dask source without reading pixels while the graph is built.

Block geometry
--------------

Source chunks partition the input axes. Each output sample ``j`` is anchored to
the source chunk containing ``floor(src(j))`` (clamped to the input bounds and
chunk 0 for a singleton output axis); a source chunk that receives no samples is
skipped. The planner keeps that source-chunk anchor ownership per output sample
(``SpatialResampleAxisPlan.anchors``). Task plans derive their output blocks
from it: when ``output_block_chunks`` is omitted, output axes are partitioned at
anchor-chunk transitions with no gaps or overlap. Export plans pass explicit
``output_block_chunks`` (the writer's physical chunk/tile unit) validated against
``output_shape`` instead; those blocks partition the output independently of the
source anchor transitions, while crops still clip exactly to the input image.

For an output interval ``[start, stop)`` the crop starts at
``max(0, floor(min_coordinate))``. For order 1 the crop stop is
``min(N, floor(max_coordinate) + order + 1)`` as in the design spec. For order 0
the crop stop deliberately uses ``min(N, ceil(max_coordinate) + 1)`` rather than
the literal order-1 expression ``floor(max_coordinate) + 1``: SciPy
``map_coordinates(..., order=0, mode="constant")`` validates the continuous
coordinate against the crop extent ``[0, crop_length - 1]``, not only against the
nearest selected pixel. A fractional maximum coordinate (for example ``N=2``,
factor ``1.3``, ``M=3`` gives coordinate ``0.5``) therefore needs the next pixel
in the crop or the boundary check returns ``cval`` instead of matching
``scipy.ndimage.zoom``. ``ceil(max_coordinate) + 1`` is the smallest crop stop
at least ``max_coordinate + 1`` and keeps bit-exact parity with eager zoom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import dask
import dask.array as da
import numpy as np
from scipy.ndimage import map_coordinates

SUPPORTED_STREAMING_RESAMPLE_ORDERS = (0, 1)


@dataclass(frozen=True)
class SpatialResampleAxisBlock:
    """One contiguous output interval with its exact source footprint.

    For task blocks derived from anchor ownership every output sample in the
    block shares ``anchor_chunk``. For an explicit ``output_block_chunks``
    partition a writer-unit block may span several source anchors;
    ``anchor_chunk`` then records the owner of the block's first output sample
    and the full per-sample ownership remains on
    :attr:`SpatialResampleAxisPlan.anchors`.
    """

    output_slice: slice
    input_crop: slice
    anchor_chunk: int

    @property
    def output_start(self) -> int:
        return int(self.output_slice.start)

    @property
    def output_stop(self) -> int:
        return int(self.output_slice.stop)

    @property
    def crop_start(self) -> int:
        return int(self.input_crop.start)

    @property
    def crop_stop(self) -> int:
        return int(self.input_crop.stop)


@dataclass(frozen=True)
class SpatialResampleAxisPlan:
    """Metadata-only resampling plan for one spatial axis.

    ``chunks`` is the source chunk partition; ``anchors`` records the source
    chunk owning each output sample; ``blocks`` is the output block partition
    (source-anchor runs by default or explicit ``output_block_chunks``).
    """

    input_size: int
    output_size: int
    step: float
    factor: float
    chunks: tuple[int, ...]
    blocks: tuple[SpatialResampleAxisBlock, ...]
    anchors: tuple[int, ...] = ()

    @property
    def N(self) -> int:  # noqa: N802 - mirrors the ticket's (N, M, step) form
        return self.input_size

    @property
    def M(self) -> int:  # noqa: N802 - mirrors the ticket's (N, M, step) form
        return self.output_size

    def coordinates(
        self,
        output_slice: slice | tuple[int, int],
        *,
        crop_start: int = 0,
    ) -> np.ndarray:
        """Global source-grid coordinates for an output interval, made local.

        Coordinates are computed as ``j * step`` for the global output index
        ``j`` (never re-based to a block-local grid) and then shifted by the
        crop start. For a singleton output axis the sole coordinate is 0.
        """
        if isinstance(output_slice, slice):
            start, stop = output_slice.start, output_slice.stop
        else:
            start, stop = output_slice
        start = int(start)
        stop = int(stop)
        if stop <= start:
            raise ValueError("empty output interval")
        if self.output_size == 1:
            if (start, stop) != (0, 1):
                raise ValueError(
                    f"singleton axis only has output interval [0, 1), got [{start}, {stop})"
                )
            return np.zeros(1, dtype=np.float64) - float(crop_start)
        coordinates = np.arange(start, stop, dtype=np.float64) * self.step
        return coordinates - float(crop_start)


@dataclass(frozen=True)
class SpatialResampleBlock:
    """One planned output block and its exact per-axis source footprint."""

    output_slices: tuple[slice, ...]
    input_crops: tuple[slice, ...]
    anchor_chunks: tuple[int, ...]

    @property
    def output_shape(self) -> tuple[int, ...]:
        return tuple(
            int(output_slice.stop - output_slice.start)
            for output_slice in self.output_slices
        )

    @property
    def crop_shape(self) -> tuple[int, ...]:
        return tuple(int(crop.stop - crop.start) for crop in self.input_crops)

    @property
    def output_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (int(output_slice.start), int(output_slice.stop))
            for output_slice in self.output_slices
        )

    @property
    def input_crop_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((int(crop.start), int(crop.stop)) for crop in self.input_crops)


@dataclass(frozen=True)
class SpatialResamplePlan:
    """Pure metadata-only plan for spatial resampling of one spatial plane."""

    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    spatial_factors: tuple[float, ...]
    order: int
    axes: tuple[SpatialResampleAxisPlan, ...]
    blocks: tuple[SpatialResampleBlock, ...]

    @property
    def crop_voxels(self) -> int:
        """Largest per-block input crop voxel count."""
        return max(
            (math.prod(block.crop_shape) for block in self.blocks),
            default=0,
        )

    @property
    def output_voxels(self) -> int:
        """Largest per-block output voxel count."""
        return max(
            (math.prod(block.output_shape) for block in self.blocks),
            default=0,
        )

    @property
    def max_block_voxels(self) -> int:
        """Largest combined crop-plus-output voxel count of one block."""
        return max(
            (
                math.prod(block.crop_shape) + math.prod(block.output_shape)
                for block in self.blocks
            ),
            default=0,
        )


def _normalize_axis_partition(
    shape: tuple[int, ...],
    partition,
    *,
    name: str,
    expected_label: str,
) -> tuple[tuple[int, ...], ...] | None:
    """Validate a per-axis positive chunk partition summing to ``shape``."""
    if partition is None:
        return None
    try:
        normalized = tuple(
            tuple(int(chunk) for chunk in axis_chunks) for axis_chunks in partition
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid {name}: {error}") from error
    if len(normalized) != len(shape):
        raise ValueError(f"{name} has {len(normalized)} axes, expected {len(shape)}")
    for axis, (size, axis_chunks) in enumerate(zip(shape, normalized)):
        if not axis_chunks or any(chunk <= 0 for chunk in axis_chunks):
            raise ValueError(f"{name} axis {axis} must contain positive chunk lengths")
        if sum(axis_chunks) != size:
            raise ValueError(
                f"{name} axis {axis} sums to {sum(axis_chunks)}, "
                f"expected {expected_label} {size}"
            )
    return normalized


def _normalize_spatial_chunks(
    input_shape: tuple[int, ...],
    spatial_chunks,
) -> tuple[tuple[int, ...], ...]:
    normalized = _normalize_axis_partition(
        input_shape,
        spatial_chunks,
        name="spatial_chunks",
        expected_label="input size",
    )
    if normalized is None:
        return tuple((size,) for size in input_shape)
    return normalized


def _source_coordinate(axis: SpatialResampleAxisPlan, index: int) -> float:
    if axis.output_size == 1:
        return 0.0
    return float(index) * axis.step


def _anchor_chunk_for_coordinate(
    coordinate: float,
    input_size: int,
    boundaries: tuple[int, ...],
) -> int:
    source_index = int(math.floor(coordinate))
    source_index = min(max(source_index, 0), input_size - 1)
    for chunk_index, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if start <= source_index < stop:
            return chunk_index
    raise AssertionError(
        f"source index {source_index} not covered by chunk boundaries {boundaries}"
    )


def _crop_for_interval(
    axis: SpatialResampleAxisPlan,
    output_start: int,
    output_stop: int,
    order: int,
) -> slice:
    min_coordinate = _source_coordinate(axis, output_start)
    max_coordinate = _source_coordinate(axis, output_stop - 1)
    crop_start = max(0, int(math.floor(min_coordinate)))
    if order == 0:
        # Deliberately differs from floor(max) + 1: SciPy's order-0
        # map_coordinates with constant mode checks the continuous coordinate
        # against the crop extent [0, crop_length - 1], so a fractional
        # maximum coordinate needs ceil(max) + 1. See the module docstring.
        crop_stop = min(
            axis.input_size,
            int(math.ceil(max_coordinate)) + 1,
        )
    else:
        crop_stop = min(
            axis.input_size,
            int(math.floor(max_coordinate)) + order + 1,
        )
    return slice(crop_start, crop_stop)


def plan_spatial_resample(
    input_shape,
    spatial_factors,
    order: int,
    *,
    spatial_chunks=None,
    output_block_chunks=None,
) -> SpatialResamplePlan:
    """Plan spatial resampling metadata-only over spatial axes.

    Args:
        input_shape: Spatial input sizes ``(Y, X)`` or ``(Z, Y, X)``.
        spatial_factors: Positive finite factors matching ``input_shape``.
        order: Interpolation order; streaming supports only 0 (nearest) and
            1 (linear).
        spatial_chunks: Optional per-axis source chunk length sequences summing
            to each ``input_shape`` axis. These chunks define source-anchor
            ownership of output samples and, when ``output_block_chunks`` is
            omitted, the task output block boundaries. When omitted, each axis
            is one full-extent source chunk.
        output_block_chunks: Optional per-axis output block length sequences
            summing to each rounded output size. Use this for export to
            partition output blocks at the writer's physical chunk/tile unit,
            independent of the source spatial chunks (pass ``spatial_chunks``
            too if source-anchor metadata is needed). When omitted, output axes
            are partitioned at source-anchor chunk transitions, skipping source
            chunks that receive no output samples.

    Returns:
        A metadata-only :class:`SpatialResamplePlan` with per-axis
        ``(N, M, step)``, per-output-sample anchor ownership on
        ``axes[i].anchors``, and per-block output slices and exact input crops.

    Raises:
        ValueError: For unsupported orders, negative/non-finite factors,
            zero-length output axes, or malformed shapes/chunks.
    """
    try:
        spatial_factors_tuple = tuple(float(factor) for factor in spatial_factors)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid spatial resampling factors: {error}") from error
    input_shape_tuple = tuple(int(size) for size in input_shape)
    if len(input_shape_tuple) != len(spatial_factors_tuple):
        raise ValueError(
            f"input shape has {len(input_shape_tuple)} axes but got "
            f"{len(spatial_factors_tuple)} spatial factors"
        )
    if not input_shape_tuple:
        raise ValueError("spatial resampling needs at least one spatial axis")
    if any(size <= 0 for size in input_shape_tuple):
        raise ValueError(
            f"spatial input axes must be positive, got {input_shape_tuple}"
        )
    if order not in SUPPORTED_STREAMING_RESAMPLE_ORDERS:
        raise ValueError(
            "streaming spatial resampling supports interpolation orders 0 and 1 "
            f"only, got order {order}"
        )

    output_sizes: list[int] = []
    for axis_index, (input_size, factor) in enumerate(
        zip(input_shape_tuple, spatial_factors_tuple)
    ):
        if not math.isfinite(factor):
            raise ValueError(
                f"spatial resampling factor on axis {axis_index} must be finite, "
                f"got {factor!r}"
            )
        if factor < 0:
            raise ValueError(
                f"spatial resampling factor on axis {axis_index} must be "
                f"non-negative, got {factor!r}"
            )
        output_size = int(round(input_size * factor))
        if output_size <= 0:
            raise ValueError(
                f"spatial resampling produces a zero-length output axis on "
                f"axis {axis_index}: input size {input_size} times factor "
                f"{factor!r} rounds to {output_size}"
            )
        output_sizes.append(output_size)
    output_shape_tuple = tuple(output_sizes)

    chunks = _normalize_spatial_chunks(input_shape_tuple, spatial_chunks)
    explicit_output_chunks = _normalize_axis_partition(
        output_shape_tuple,
        output_block_chunks,
        name="output_block_chunks",
        expected_label="output size",
    )
    axis_plans: list[SpatialResampleAxisPlan] = []
    for axis_index, (input_size, factor, axis_chunks, output_size) in enumerate(
        zip(
            input_shape_tuple,
            spatial_factors_tuple,
            chunks,
            output_shape_tuple,
        )
    ):
        step = 0.0 if output_size == 1 else float((input_size - 1) / (output_size - 1))
        provisional_axis = SpatialResampleAxisPlan(
            input_size=input_size,
            output_size=output_size,
            step=step,
            factor=factor,
            chunks=axis_chunks,
            blocks=(),
        )
        boundaries = [0]
        for chunk in axis_chunks:
            boundaries.append(boundaries[-1] + chunk)
        boundaries_tuple = tuple(boundaries)

        anchors = []
        for output_index in range(output_size):
            if output_size == 1:
                anchor = _anchor_chunk_for_coordinate(0.0, input_size, boundaries_tuple)
            else:
                anchor = _anchor_chunk_for_coordinate(
                    _source_coordinate(provisional_axis, output_index),
                    input_size,
                    boundaries_tuple,
                )
            anchors.append(anchor)

        if explicit_output_chunks is None:
            intervals: list[tuple[int, int]] = []
            run_start = 0
            current_anchor = anchors[0]
            for output_index in range(1, output_size + 1):
                if (
                    output_index == output_size
                    or anchors[output_index] != current_anchor
                ):
                    intervals.append((run_start, output_index))
                    if output_index < output_size:
                        run_start = output_index
                        current_anchor = anchors[output_index]
        else:
            intervals = []
            run_start = 0
            for chunk_length in explicit_output_chunks[axis_index]:
                run_stop = run_start + chunk_length
                intervals.append((run_start, run_stop))
                run_start = run_stop

        axis_blocks = [
            SpatialResampleAxisBlock(
                output_slice=slice(run_start, run_stop),
                input_crop=_crop_for_interval(
                    provisional_axis,
                    run_start,
                    run_stop,
                    order,
                ),
                anchor_chunk=anchors[run_start],
            )
            for run_start, run_stop in intervals
        ]

        axis_plans.append(
            SpatialResampleAxisPlan(
                input_size=input_size,
                output_size=output_size,
                step=step,
                factor=factor,
                chunks=axis_chunks,
                blocks=tuple(axis_blocks),
                anchors=tuple(anchors),
            )
        )

    blocks: list[SpatialResampleBlock] = []
    for axis_block_combination in product(
        *(axis_plan.blocks for axis_plan in axis_plans)
    ):
        blocks.append(
            SpatialResampleBlock(
                output_slices=tuple(
                    axis_block.output_slice for axis_block in axis_block_combination
                ),
                input_crops=tuple(
                    axis_block.input_crop for axis_block in axis_block_combination
                ),
                anchor_chunks=tuple(
                    axis_block.anchor_chunk for axis_block in axis_block_combination
                ),
            )
        )

    return SpatialResamplePlan(
        input_shape=input_shape_tuple,
        output_shape=tuple(axis_plan.output_size for axis_plan in axis_plans),
        spatial_factors=spatial_factors_tuple,
        order=int(order),
        axes=tuple(axis_plans),
        blocks=tuple(blocks),
    )


def apply_resample_block(
    source_block: np.ndarray,
    block: SpatialResampleBlock,
    plan: SpatialResamplePlan,
    *,
    output_dtype: np.dtype | str | None = None,
) -> np.ndarray:
    """Evaluate one planned output block over its cropped source data.

    The source crop has spatial shape matching ``block.crop_shape`` on its
    trailing spatial axes; any leading time/channel planes are transformed
    independently without mixing interpolation across them. Coordinates are
    built from the global planned output grid, shifted by the crop start, and
    ``scipy.ndimage.map_coordinates`` is called with constant mode, zero cval,
    no spline prefilter, and an explicit output dtype.
    """
    source = np.asarray(source_block)
    spatial_ndim = len(plan.input_shape)
    if source.ndim < spatial_ndim:
        raise ValueError(
            f"source block has {source.ndim} dimensions, expected at least "
            f"{spatial_ndim} spatial dimensions"
        )
    expected_crop_shape = block.crop_shape
    actual_spatial_shape = tuple(source.shape[-spatial_ndim:])
    if actual_spatial_shape != expected_crop_shape:
        raise ValueError(
            f"source block spatial shape {actual_spatial_shape} does not match "
            f"planned crop shape {expected_crop_shape}"
        )
    if output_dtype is None:
        output_dtype = source.dtype
    resolved_dtype = np.dtype(output_dtype)

    coordinate_arrays = [
        axis_plan.coordinates(output_slice, crop_start=int(crop.start))
        for axis_plan, output_slice, crop in zip(
            plan.axes, block.output_slices, block.input_crops, strict=True
        )
    ]
    grid = np.meshgrid(*coordinate_arrays, indexing="ij")
    leading_shape = tuple(source.shape[:-spatial_ndim])
    planes = np.reshape(source, (-1, *expected_crop_shape))

    outputs = [
        map_coordinates(
            plane,
            grid,
            order=plan.order,
            mode="constant",
            cval=0.0,
            prefilter=False,
            output=resolved_dtype,
        )
        for plane in planes
    ]
    evaluated = outputs[0] if len(outputs) == 1 else np.stack(outputs, axis=0)
    output_shape = block.output_shape
    return evaluated.reshape(*leading_shape, *output_shape)


def _concatenate_block_grid(level, *, ndim: int, axis: int = 0):
    if axis == ndim - 1:
        arrays = list(level)
        if len(arrays) == 1:
            return arrays[0]
        return da.concatenate(arrays, axis=axis)
    children = [
        _concatenate_block_grid(child, ndim=ndim, axis=axis + 1) for child in level
    ]
    if len(children) == 1:
        return children[0]
    return da.concatenate(children, axis=axis)


def resample_lazy_array(
    array: da.Array,
    spatial_factors,
    order: int,
    *,
    spatial_axes: tuple[int, ...] | None = None,
) -> da.Array:
    """Build a lazy spatial resample graph over a Dask array.

    Each planned output block is one delayed task over the lazy source crop
    ``array[..., crop]``; Dask concatenates only the source chunks overlapping
    that footprint. Output chunk lengths on spatial axes are the planned
    anchor-chunk output intervals; non-spatial leading chunks are preserved.
    All-ones spatial factors return the input array unchanged.
    """
    if not isinstance(array, da.Array):
        raise TypeError(
            "resample_lazy_array requires a lazy Dask array; eager NumPy "
            "arrays continue through the existing eager rescale path"
        )
    factors = tuple(float(factor) for factor in spatial_factors)
    if spatial_axes is None:
        spatial_axis_indices = tuple(range(array.ndim - len(factors), array.ndim))
    else:
        spatial_axis_indices = tuple(int(axis) for axis in spatial_axes)
    if len(spatial_axis_indices) != len(factors):
        raise ValueError(
            f"got {len(spatial_axis_indices)} spatial axes for {len(factors)} factors"
        )
    if spatial_axis_indices != tuple(range(array.ndim - len(factors), array.ndim)):
        raise ValueError(
            "spatial axes must be the trailing axes of the array, got "
            f"{spatial_axis_indices} for shape {array.shape}"
        )
    if all(factor == 1.0 for factor in factors):
        if order not in SUPPORTED_STREAMING_RESAMPLE_ORDERS:
            raise ValueError(
                "streaming spatial resampling supports interpolation orders 0 "
                f"and 1 only, got order {order}"
            )
        return array

    spatial_shape = tuple(int(array.shape[axis]) for axis in spatial_axis_indices)
    spatial_chunks = tuple(
        tuple(int(chunk) for chunk in array.chunks[axis])
        for axis in spatial_axis_indices
    )
    plan = plan_spatial_resample(
        spatial_shape,
        factors,
        order,
        spatial_chunks=spatial_chunks,
    )

    ndim = array.ndim
    leading_axes = tuple(range(ndim - len(spatial_axis_indices)))
    leading_chunks = tuple(
        tuple(int(chunk) for chunk in array.chunks[axis]) for axis in leading_axes
    )
    leading_boundaries = []
    for axis_chunks in leading_chunks:
        boundaries = [0]
        for chunk in axis_chunks:
            boundaries.append(boundaries[-1] + chunk)
        leading_boundaries.append(tuple(boundaries))

    spatial_ranges = tuple(range(len(axis_plan.blocks)) for axis_plan in plan.axes)
    blocks_by_spatial_indices = {
        spatial_indices: block
        for block, spatial_indices in zip(
            plan.blocks,
            product(*spatial_ranges),
            strict=True,
        )
    }
    spatial_axis_block_counts = tuple(len(axis_plan.blocks) for axis_plan in plan.axes)
    axis_counts = (
        tuple(len(chunks) for chunks in leading_chunks) + spatial_axis_block_counts
    )

    delayed_evaluate = dask.delayed(apply_resample_block)

    def make_leaf(combination: tuple[int, ...]) -> da.Array:
        leading_indices = combination[: len(leading_axes)]
        spatial_indices = combination[len(leading_axes) :]
        block = blocks_by_spatial_indices[tuple(spatial_indices)]
        selection: list[slice] = [slice(None)] * ndim
        leaf_shape: list[int] = []
        for leading_offset, (axis, chunk_index) in enumerate(
            zip(leading_axes, leading_indices)
        ):
            boundaries = leading_boundaries[leading_offset]
            start, stop = boundaries[chunk_index], boundaries[chunk_index + 1]
            selection[axis] = slice(start, stop)
            leaf_shape.append(stop - start)
        for spatial_offset, axis in enumerate(spatial_axis_indices):
            crop = block.input_crops[spatial_offset]
            output_slice = block.output_slices[spatial_offset]
            selection[axis] = crop
            leaf_shape.append(int(output_slice.stop - output_slice.start))
        source_crop = array[tuple(selection)]
        delayed_block = delayed_evaluate(
            source_crop,
            block=block,
            plan=plan,
            output_dtype=array.dtype,
        )
        return da.from_delayed(
            delayed_block,
            shape=tuple(leaf_shape),
            dtype=array.dtype,
        )

    def build_level(depth: int, combination: tuple[int, ...]):
        if depth == ndim:
            return make_leaf(combination)
        return [
            build_level(depth + 1, combination + (index,))
            for index in range(axis_counts[depth])
        ]

    grid = build_level(0, ())
    return _concatenate_block_grid(grid, ndim=ndim, axis=0)


__all__ = [
    "SUPPORTED_STREAMING_RESAMPLE_ORDERS",
    "SpatialResampleAxisBlock",
    "SpatialResampleAxisPlan",
    "SpatialResampleBlock",
    "SpatialResamplePlan",
    "apply_resample_block",
    "plan_spatial_resample",
    "resample_lazy_array",
]
