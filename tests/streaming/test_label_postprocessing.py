"""Ticket 29: bounded streaming label postprocessing.

Covers the shared two-pass sparse label transform used by biggest-instance
removal and foreground-probability filtering: eager parity on small
deterministic fixtures (sparse IDs, disconnected same-ID regions, ties,
background-only, instance-could-be-zero, threshold boundaries, all-kept and
all-removed, static foreground broadcast over time, uneven grids and
seam-crossing regions), documented threshold-boundary float64 tolerance,
dtype edge cases (bool/int8/saturated signed/unsigned capacity), shared
foreground statistics, lazy graph construction, bounded source reads,
validation before staged writes, dispatch refusals before reads, and refusal
when the data-dependent sparse table, merge transient, apply scratch or
concurrent foreground outputs/lookups exceed the host-memory budget.
"""

import os
from collections import Counter
from pathlib import Path

import dask.array as da
import numpy as np
import pytest

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import (
    StreamingUnsupportedError,
    streaming_mode,
)
from panseg.functionals.dataprocessing import label_transform_working_set
from panseg.functionals.dataprocessing.labelprocessing import (
    _build_biggest_lookup,
    _LabelStatistics,
    _LabelTransformBudget,
    _reduction_scratch_bytes,
    _SparseLabelStats,
    relabel_segmentation,
    set_biggest_instance_to_zero,
)
from panseg.headless.basic_runner import SerialRunner
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.dataprocessing_tasks import (
    fix_over_under_segmentation_from_nuclei_task,
    relabel_segmentation_task,
    remove_false_positives_by_foreground_probability_task,
    set_biggest_instance_to_zero_task,
)
from panseg.tasks.workflow_handler import NodeType, Task, workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_workflow_state():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    registry = workflow_handler.func_registry
    funcs = dict(registry._funcs)
    capabilities = dict(registry._streaming_capabilities)
    yield
    registry._funcs.clear()
    registry._funcs.update(funcs)
    registry._streaming_capabilities.clear()
    registry._streaming_capabilities.update(capabilities)
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


def _make_image(
    data,
    layout,
    *,
    semantic_type,
    name="image",
    lazy=False,
    chunks=None,
    t_spacing=None,
):
    data = np.asarray(data)
    source = None
    array = data
    if lazy:
        source = SliceLoggedSource(data)
        if chunks is None:
            chunks = tuple(max(1, size // 2) for size in data.shape)
        array = source.to_dask(chunks=chunks)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source


def _lazy_segmentation(data, layout, *, name="seg", chunks=None, t_spacing=None):
    return _make_image(
        np.asarray(data).astype(np.uint16),
        layout,
        semantic_type=SemanticType.SEGMENTATION,
        name=name,
        lazy=True,
        chunks=chunks,
        t_spacing=t_spacing,
    )


def _eager_segmentation(data, layout, *, name="seg", t_spacing=None):
    return _make_image(
        np.asarray(data).astype(np.uint16),
        layout,
        semantic_type=SemanticType.SEGMENTATION,
        name=name,
        t_spacing=t_spacing,
    )[0]


def _lazy_segmentation_dtype(data, layout, dtype, *, name="seg", chunks=None):
    return _make_image(
        np.asarray(data).astype(dtype),
        layout,
        semantic_type=SemanticType.SEGMENTATION,
        name=name,
        lazy=True,
        chunks=chunks,
    )


def _eager_segmentation_dtype(data, layout, dtype, *, name="seg"):
    return _make_image(
        np.asarray(data).astype(dtype),
        layout,
        semantic_type=SemanticType.SEGMENTATION,
        name=name,
    )[0]


def _lazy_probability(data, layout, *, name="fg", chunks=None, t_spacing=None):
    return _make_image(
        np.asarray(data),
        layout,
        semantic_type=SemanticType.PREDICTION,
        name=name,
        lazy=True,
        chunks=chunks,
        t_spacing=t_spacing,
    )


def _eager_probability(data, layout, *, name="fg", t_spacing=None):
    return _make_image(
        np.asarray(data),
        layout,
        semantic_type=SemanticType.PREDICTION,
        name=name,
        t_spacing=t_spacing,
    )[0]


def _is_full_region(region, shape):
    return all(
        entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(region, shape)
    )


def _region_shape(region, shape):
    result = []
    for entry, extent in zip(region, shape):
        start, stop, _step = entry.indices(extent)
        result.append(max(0, stop - start))
    return tuple(result)


class _CountingStagingSink:
    """Dask staged output wrapper that records every output block write."""

    def __init__(self):
        self.writes: list[tuple[str, tuple[int, ...]]] = []

    def record(self, name, block):
        self.writes.append((name, tuple(block.shape)))
        return block

    def wrap(self, array, name):
        def write_block(block, *, sink, output_name):
            if block.size == 0:
                return block
            return sink.record(output_name, np.array(block, copy=True))

        return da.map_blocks(
            write_block,
            array,
            dtype=array.dtype,
            meta=array._meta,
            sink=self,
            output_name=name,
        )


# --- Biggest-instance removal parity and semantics ---


@pytest.mark.parametrize(
    "layout,chunks",
    [("YX", (2, 2)), ("ZYX", (2, 2, 2))],
)
def test_biggest_streaming_sparse_disconnected_seam_crossing_matches_eager(
    layout, chunks
):
    if layout == "YX":
        data = np.array(
            [
                [0, 7, 7, 0, 3, 3],
                [7, 7, 7, 0, 3, 3],
                [0, 0, 0, 0, 0, 7],
                [0, 0, 9, 9, 7, 7],
            ],
            dtype=np.uint16,
        )
    else:
        data = np.zeros((4, 4, 6), dtype=np.uint16)
        data[0:2, 0:2, 0:2] = 7
        data[2:4, 2:4, 4:6] = 7
        data[2:4, 0:2, 2:4] = 42
        data[0:2, 2:4, 3:5] = 9
    # Label 7 is disconnected but shares one ID (8 voxels in YX, 16 in ZYX);
    # the regions cross chunk seams; sparse IDs 7/9/42 are never dense-indexed.
    segmentation, source = _lazy_segmentation(data, layout, chunks=chunks)

    with streaming_mode(True):
        result = set_biggest_instance_to_zero_task(image=segmentation)
    assert result.is_lazy
    assert source.request_count == 0

    with streaming_mode(False):
        expected = set_biggest_instance_to_zero_task(
            image=_eager_segmentation(data, layout)
        )
    computed = result.lazy_data.compute(scheduler="single-threaded")
    assert computed.dtype == expected.dtype == np.dtype(np.uint16)
    assert result.name == expected.name == "seg_bg0"
    assert result.shape == expected.shape
    np.testing.assert_array_equal(computed, expected.get_data())
    # Label 7 (globally 8 voxels across disconnected pieces) is the largest.
    assert np.all(computed[data == 7] == 0)
    assert np.all(computed[data == 42] == 42)

    assert source.request_count > 0
    for region in source.requests:
        assert not _is_full_region(region, data.shape)
        assert all(
            size <= chunk
            for size, chunk in zip(
                _region_shape(region, data.shape),
                chunks,
            )
        )


def test_biggest_exact_count_tie_breaks_toward_first_sorted_label():
    # Labels 9 and 10 each have four voxels; sorted order picks 9 (not the
    # lower-or-higher insertion order or 10).
    data = np.array(
        [
            [10, 10, 0, 0],
            [10, 10, 0, 0],
            [0, 0, 9, 9],
            [0, 0, 9, 9],
        ],
        dtype=np.uint16,
    )
    segmentation, source = _lazy_segmentation(data, "YX", chunks=(2, 2))
    with streaming_mode(True):
        result = set_biggest_instance_to_zero_task(image=segmentation)
    assert source.request_count == 0
    with streaming_mode(False):
        expected = set_biggest_instance_to_zero_task(
            image=_eager_segmentation(data, "YX")
        )
    computed = result.lazy_data.compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed, expected.get_data())
    assert np.all(computed[data == 9] == 0)
    assert np.all(computed[data == 10] == 10)


def test_biggest_background_only_refusal_and_instance_could_be_zero():
    background_only = np.zeros((4, 4), dtype=np.uint16)
    segmentation, source = _lazy_segmentation(background_only, "YX", chunks=(2, 2))
    with streaming_mode(True):
        result = set_biggest_instance_to_zero_task(image=segmentation)
    assert source.request_count == 0
    with pytest.raises(ValueError, match="argmax of an empty sequence"):
        result.lazy_data.compute(scheduler="single-threaded")
    # Eager raises the same way when there is no eligible label.
    with streaming_mode(False):
        with pytest.raises(ValueError, match="argmax of an empty sequence"):
            set_biggest_instance_to_zero(background_only)

    with streaming_mode(True):
        included = set_biggest_instance_to_zero_task(
            image=segmentation, instance_could_be_zero=True
        )
    assert source.request_count > 0
    computed = included.lazy_data.compute(scheduler="single-threaded")
    with streaming_mode(False):
        expected = set_biggest_instance_to_zero_task(
            image=_eager_segmentation(background_only, "YX"),
            instance_could_be_zero=True,
        )
    np.testing.assert_array_equal(computed, expected.get_data())

    # Zero is the largest label but excluded when instance_could_be_zero is
    # off, so the largest nonzero instance is removed instead.
    data = np.zeros((4, 4), dtype=np.uint16)
    data[0, 0:2] = 3
    data[1, 0:2] = 3
    data[2, 2:4] = 8
    data[3, 2] = 8
    segmentation, _ = _lazy_segmentation(data, "YX", chunks=(2, 2))
    with streaming_mode(True):
        excluded_zero = set_biggest_instance_to_zero_task(image=segmentation)
    computed = excluded_zero.lazy_data.compute(scheduler="single-threaded")
    assert np.all(computed[data == 3] == 0)
    assert np.all(computed[data == 8] == 8)

    with streaming_mode(True):
        included_zero = set_biggest_instance_to_zero_task(
            image=segmentation, instance_could_be_zero=True
        )
    computed_included = included_zero.lazy_data.compute(scheduler="single-threaded")
    # The largest instance is label 0, so every nonzero label stays.
    np.testing.assert_array_equal(computed_included, data)


# --- Foreground-probability filtering parity and semantics ---


@pytest.mark.parametrize(
    "layout,chunks",
    [("YX", (2, 2)), ("ZYX", (2, 2, 2))],
)
def test_foreground_streaming_disconnected_sparse_regions_match_eager(layout, chunks):
    if layout == "YX":
        segmentation_data = np.array(
            [
                [100, 100, 0, 5, 5, 5],
                [100, 100, 0, 5, 5, 5],
                [9, 0, 0, 0, 9, 9],
                [9, 9, 9, 0, 0, 9],
            ],
            dtype=np.uint16,
        )
        probability_data = np.array(
            [
                [0.9, 0.9, 0.0, 0.1, 0.1, 0.1],
                [0.9, 0.9, 0.0, 0.1, 0.1, 0.1],
                [0.8, 0.0, 0.0, 0.0, 0.4, 0.4],
                [0.8, 0.8, 0.8, 0.0, 0.0, 0.4],
            ],
            dtype=np.float32,
        )
    else:
        segmentation_data = np.zeros((4, 4, 6), dtype=np.uint16)
        probability_data = np.zeros((4, 4, 6), dtype=np.float32)
        segmentation_data[0:2, 0:2, 0:2] = 100
        probability_data[0:2, 0:2, 0:2] = 0.9
        segmentation_data[2:4, 2:4, 4:6] = 9
        probability_data[2:4, 2:4, 4:6] = 0.6
        segmentation_data[0:2, 1:3, 3:6] = 5
        probability_data[0:2, 1:3, 3:6] = 0.2
        segmentation_data[3, 0, 0] = 9
        probability_data[3, 0, 0] = 0.6
    # Label 9 is disconnected across chunks but one region; its combined mean
    # stays above threshold. Label 5 is removed, 100 and 9 are kept.
    seg, seg_source = _lazy_segmentation(
        segmentation_data, layout, name="cells", chunks=chunks
    )
    fg, fg_source = _lazy_probability(
        probability_data, layout, name="probability", chunks=chunks
    )
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    assert kept.is_lazy and removed.is_lazy
    assert seg_source.request_count == 0
    assert fg_source.request_count == 0
    assert kept.name == "cells_fg_filtered"
    assert removed.name == "cells_false_positives"

    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation(
                    segmentation_data, layout, name="cells"
                ),
                foreground=_eager_probability(
                    probability_data, layout, name="probability"
                ),
                threshold=0.5,
            )
        )
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    np.testing.assert_array_equal(computed_removed, expected_removed.get_data())
    assert computed_kept.dtype == expected_kept.get_data().dtype
    assert computed_removed.dtype == expected_removed.get_data().dtype
    # Independent compaction in sorted original label order: kept gets
    # 100->2 and 9->1; removed gets 5->1.
    assert set(np.unique(computed_kept)) <= {0, 1, 2}
    assert set(np.unique(computed_removed)) <= {0, 1}
    assert np.all(computed_kept[segmentation_data == 9] == 1)
    assert np.all(computed_kept[segmentation_data == 100] == 2)
    assert np.all(computed_removed[segmentation_data == 5] == 1)

    assert seg_source.request_count > 0
    assert fg_source.request_count > 0
    for region in seg_source.requests + fg_source.requests:
        assert not _is_full_region(region, segmentation_data.shape)


def test_foreground_uneven_chunk_grids_and_seam_crossing_region():
    segmentation_data = np.array(
        [
            [4, 4, 4, 0, 0, 0],
            [4, 4, 4, 0, 7, 7],
            [0, 4, 4, 0, 7, 7],
            [0, 0, 0, 0, 7, 7],
        ],
        dtype=np.uint16,
    )
    probability_data = np.array(
        [
            [0.8, 0.8, 0.8, 0.0, 0.0, 0.0],
            [0.8, 0.8, 0.8, 0.0, 0.7, 0.7],
            [0.0, 0.8, 0.8, 0.0, 0.7, 0.7],
            [0.0, 0.0, 0.0, 0.0, 0.7, 0.7],
        ],
        dtype=np.float32,
    )
    seg, seg_source = _lazy_segmentation(
        segmentation_data, "YX", name="seg", chunks=(2, 3)
    )
    fg, fg_source = _lazy_probability(probability_data, "YX", name="fg", chunks=(1, 2))
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    assert seg_source.request_count == fg_source.request_count == 0
    # Output blocks use the union of both inputs' chunk boundaries.
    assert kept.lazy_data.chunks == ((1, 1, 1, 1), (2, 1, 1, 2))
    assert removed.lazy_data.chunks == kept.lazy_data.chunks
    computed_kept = kept.lazy_data.compute(scheduler="single-threaded")
    with streaming_mode(False):
        expected_kept, _ = remove_false_positives_by_foreground_probability_task(
            segmentation=_eager_segmentation(segmentation_data, "YX", name="seg"),
            foreground=_eager_probability(probability_data, "YX", name="fg"),
            threshold=0.5,
        )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    assert set(np.unique(computed_kept)) == {0, 1, 2}
    for region in seg_source.requests + fg_source.requests:
        assert not _is_full_region(region, segmentation_data.shape)
    # Source chunks are bounded even though union blocks subdivide them.
    for source, max_chunk in ((seg_source, (2, 3)), (fg_source, (1, 2))):
        for region in source.requests:
            shape = _region_shape(region, segmentation_data.shape)
            assert shape[0] <= max_chunk[0] and shape[1] <= max_chunk[1]


@pytest.mark.parametrize(
    "case",
    ["all_kept", "all_removed", "background_only"],
)
@pytest.mark.parametrize("layout", ["YX", "ZYX"])
def test_foreground_all_kept_all_removed_and_background_only(case, layout):
    if layout == "YX":
        segmentation_data = np.array(
            [
                [3, 3, 0, 10, 10],
                [3, 3, 0, 10, 10],
                [0, 0, 2, 2, 0],
            ],
            dtype=np.uint16,
        )
    else:
        segmentation_data = np.zeros((2, 3, 5), dtype=np.uint16)
        segmentation_data[0, 0:2, 0:2] = 3
        segmentation_data[0:2, 1:3, 3:5] = 10
        segmentation_data[1, 2, 4] = 2
    if case == "background_only":
        segmentation_data = np.zeros_like(segmentation_data)
    if case == "all_kept":
        probability_data = np.ones(segmentation_data.shape, dtype=np.float32)
        threshold = 0.5
    else:
        probability_data = np.zeros(segmentation_data.shape, dtype=np.float32)
        threshold = 0.5
    seg, seg_source = _lazy_segmentation(
        segmentation_data, layout, name="seg", chunks=None
    )
    fg, fg_source = _lazy_probability(probability_data, layout, name="fg", chunks=None)
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=threshold
        )
    assert kept.is_lazy and removed.is_lazy
    assert seg_source.request_count == fg_source.request_count == 0
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation(segmentation_data, layout, name="seg"),
                foreground=_eager_probability(probability_data, layout, name="fg"),
                threshold=threshold,
            )
        )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    np.testing.assert_array_equal(computed_removed, expected_removed.get_data())
    assert kept.shape == removed.shape == segmentation_data.shape
    if case == "all_kept":
        assert np.all(computed_removed == 0)
        assert set(np.unique(computed_kept)) <= {0, 1, 2, 3}
    elif case == "all_removed":
        assert np.all(computed_kept == 0)
        assert set(np.unique(computed_removed)) <= {0, 1, 2, 3}
    else:
        assert np.all(computed_kept == 0)
        assert np.all(computed_removed == 0)


def test_foreground_threshold_boundary_keeps_mean_at_or_above_threshold():
    # Binary-exact means avoid ambiguous threshold-rounding fixtures.
    segmentation_data = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [2, 2, 0, 3],
            [2, 2, 0, 0],
        ],
        dtype=np.uint16,
    )
    probability_data = np.array(
        [
            [0.25, 0.75, 0.0, 0.0],
            [0.75, 0.25, 0.0, 0.0],
            [0.25, 0.25, 0.0, 0.25],
            [0.25, 0.25, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Label 1 mean == 0.5 (kept at exactly the threshold), label 2 mean ==
    # 0.25 (removed), label 3 mean == 0.25 (removed).
    seg, _ = _lazy_segmentation(segmentation_data, "YX", chunks=(2, 2))
    fg, _ = _lazy_probability(probability_data, "YX", chunks=(2, 2))
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation(segmentation_data, "YX"),
                foreground=_eager_probability(probability_data, "YX"),
                threshold=0.5,
            )
        )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    np.testing.assert_array_equal(computed_removed, expected_removed.get_data())
    assert np.all(computed_kept[segmentation_data == 1] == 1)
    assert np.all(computed_kept[segmentation_data != 1] == 0)
    assert set(np.unique(computed_removed)) == {0, 1, 2}


@pytest.mark.parametrize(
    "probabilities,streaming_keeps",
    [
        # Exact float64 mean is below the float32 mean; a threshold between
        # them is rounded to the float32 mean by eager's scalar comparison, so
        # eager keeps while the documented float64 rule removes.
        ([0.7, 0.2, 0.1], False),
        # Exact float64 mean is more than half a float32 ULP above the
        # float32 mean, so a threshold above that rounding midpoint makes
        # eager remove while the documented float64 rule keeps.
        (
            [
                0.4233264625072479,
                0.8277025818824768,
                0.40919914841651917,
                0.5495936870574951,
                0.02755911275744438,
            ],
            True,
        ),
    ],
)
def test_foreground_float32_threshold_boundary_documents_float64_tolerance(
    probabilities, streaming_keeps
):
    # A small float32 region whose float32 mean straddles the exact float64
    # sum/count comparison. Streaming documents and implements the float64
    # rule; outside this rounding band partitions match eager exactly.
    values = np.array(probabilities, dtype=np.float32)
    float32_mean = float(values.mean())
    float64_mean = float(np.sum(values.astype(np.float64)) / values.size)
    assert float32_mean != float64_mean
    if streaming_keeps:
        spacing = float(np.spacing(np.float32(float32_mean)))
        assert float64_mean > float32_mean + 0.75 * spacing
        threshold = float32_mean + 0.75 * spacing
        assert float32_mean < threshold < float64_mean
    else:
        threshold = (float32_mean + float64_mean) / 2.0
        assert float64_mean < threshold < float32_mean

    count = values.size
    segmentation_data = np.zeros((2, count), dtype=np.uint16)
    segmentation_data[0, :count] = 1
    probability_data = np.zeros(segmentation_data.shape, dtype=np.float32)
    probability_data[0, :count] = values

    seg, _ = _lazy_segmentation(segmentation_data, "YX", chunks=(1, 2))
    fg, _ = _lazy_probability(probability_data, "YX", chunks=(1, 2))
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=threshold
        )
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation(segmentation_data, "YX"),
                foreground=_eager_probability(probability_data, "YX"),
                threshold=threshold,
            )
        )
    eager_kept = expected_kept.get_data()
    eager_removed = expected_removed.get_data()

    if streaming_keeps:
        np.testing.assert_array_equal(computed_kept[0, :count], 1)
        assert not computed_removed.any()
        # Eager's float32 comparison landed below the threshold: documented
        # tolerance, not silent exact parity.
        assert not eager_kept.any()
        np.testing.assert_array_equal(eager_removed[0, :count], 1)
    else:
        assert not computed_kept.any()
        np.testing.assert_array_equal(computed_removed[0, :count], 1)
        # Eager's rounded threshold comparison kept the region.
        np.testing.assert_array_equal(eager_kept[0, :count], 1)
        assert not eager_removed.any()
    assert set(np.unique(computed_kept)) <= {0, 1}
    assert set(np.unique(computed_removed)) <= {0, 1}


def test_foreground_unsigned_full_capacity_streaming_matches_eager():
    # All uint8 labels 0..255: 255 nonzero regions fill the entire unsigned
    # label range. Streaming keeps the uint8 dtype and matches eager compact
    # labels without tripping the capacity guard.
    segmentation_data = np.arange(256, dtype=np.uint8).reshape(16, 16)
    probability_data = np.ones(segmentation_data.shape, dtype=np.float32)
    seg, _ = _lazy_segmentation_dtype(
        segmentation_data,
        "YX",
        np.uint8,
        name="full",
        chunks=(8, 16),
    )
    fg, _ = _lazy_probability(probability_data, "YX", name="fg", chunks=(8, 16))
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    assert kept.lazy_data.dtype == np.dtype(np.uint8)
    assert removed.lazy_data.dtype == np.dtype(np.uint8)
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation_dtype(
                    segmentation_data, "YX", np.uint8, name="full"
                ),
                foreground=_eager_probability(probability_data, "YX", name="fg"),
                threshold=0.5,
            )
        )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    np.testing.assert_array_equal(computed_removed, expected_removed.get_data())
    assert computed_kept.dtype == expected_kept.get_data().dtype == np.dtype(np.uint8)
    assert (
        computed_removed.dtype
        == expected_removed.get_data().dtype
        == np.dtype(np.uint8)
    )
    assert computed_kept.max() == 255
    assert not computed_removed.any()


def test_foreground_bool_and_signed_dtypes_refused_before_reads():
    signed_data = np.arange(128, dtype=np.uint8).reshape(8, 16).astype(np.int8)
    probability_data = np.ones((8, 16), dtype=np.float32)
    seg_signed, signed_source = _lazy_segmentation_dtype(
        signed_data,
        "YX",
        np.int8,
        name="signed",
        chunks=(4, 8),
    )
    fg_signed, signed_fg_source = _lazy_probability(
        probability_data, "YX", name="fg", chunks=(4, 8)
    )
    bool_data = np.array(
        [
            [True, True, False, False],
            [False, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
        ],
        dtype=bool,
    )
    seg_bool, bool_source = _lazy_segmentation_dtype(
        bool_data,
        "YX",
        bool,
        name="boolean",
        chunks=(2, 2),
    )
    fg_bool, bool_fg_source = _lazy_probability(
        np.ones(bool_data.shape, dtype=np.float32),
        "YX",
        name="fg",
        chunks=(2, 2),
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as signed_exc:
            remove_false_positives_by_foreground_probability_task(
                segmentation=seg_signed,
                foreground=fg_signed,
                threshold=0.5,
            )
        assert (
            signed_exc.value.task_name
            == "remove_false_positives_by_foreground_probability_task"
        )
        assert "signed integer" in signed_exc.value.reason
        assert "upcasts" in signed_exc.value.reason
        assert "int8" in signed_exc.value.reason

        with pytest.raises(StreamingUnsupportedError) as bool_exc:
            remove_false_positives_by_foreground_probability_task(
                segmentation=seg_bool,
                foreground=fg_bool,
                threshold=0.5,
            )
        assert (
            bool_exc.value.task_name
            == "remove_false_positives_by_foreground_probability_task"
        )
        assert "integer dtype" in bool_exc.value.reason
        assert "bool" in bool_exc.value.reason

    assert (
        signed_source.request_count
        == signed_fg_source.request_count
        == bool_source.request_count
        == bool_fg_source.request_count
        == 0
    )

    # Eager semantics are unchanged: saturating int8 labels upcast to uint8.
    with streaming_mode(False):
        eager_kept, eager_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation_dtype(
                    signed_data, "YX", np.int8, name="signed"
                ),
                foreground=_eager_probability(probability_data, "YX", name="fg"),
                threshold=0.5,
            )
        )
    assert eager_kept.get_data().dtype == np.dtype(np.uint8)
    assert eager_removed.get_data().dtype == np.dtype(np.uint8)


def test_biggest_bool_and_signed_input_match_eager_output_dtype():
    bool_data = np.array(
        [
            [True, True, False, False],
            [False, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
        ],
        dtype=bool,
    )
    signed_data = np.array(
        [
            [1, 1, 0, 0],
            [2, 2, 2, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int8,
    )
    cases = [
        (bool_data, bool, False),
        (bool_data, bool, True),
        (signed_data, np.int8, False),
        (signed_data, np.int8, True),
    ]
    for index, (data, dtype, instance_could_be_zero) in enumerate(cases):
        seg, source = _lazy_segmentation_dtype(
            data,
            "YX",
            dtype,
            name=f"dtype_{index}",
            chunks=(2, 2),
        )
        with streaming_mode(True):
            result = set_biggest_instance_to_zero_task(
                image=seg,
                instance_could_be_zero=instance_could_be_zero,
            )
        assert source.request_count == 0
        # Bool input is promoted by eager np.where(cond, 0, seg) to int64;
        # other integer dtypes are preserved.
        expected_dtype = np.dtype(np.int64 if dtype is bool else dtype)
        assert result.lazy_data.dtype == expected_dtype
        computed = result.lazy_data.compute(scheduler="single-threaded")
        with streaming_mode(False):
            expected = set_biggest_instance_to_zero_task(
                image=_eager_segmentation_dtype(data, "YX", dtype, name="eager"),
                instance_could_be_zero=instance_could_be_zero,
            )
        expected_data = expected.get_data()
        assert expected_data.dtype == expected_dtype
        np.testing.assert_array_equal(computed, expected_data)


@pytest.mark.parametrize(
    "layout,chunks",
    [("TYX", (1, 2, 2)), ("TZYX", (1, 2, 2, 2))],
)
def test_foreground_static_foreground_broadcasts_per_timepoint(layout, chunks):
    if layout == "TYX":
        segmentation_data = np.stack(
            [
                np.array(
                    [
                        [1, 1, 5, 5],
                        [2, 2, 5, 5],
                        [2, 0, 0, 0],
                    ],
                    dtype=np.uint16,
                ),
                np.array(
                    [
                        [7, 7, 7, 7],
                        [8, 8, 9, 9],
                        [8, 0, 9, 9],
                    ],
                    dtype=np.uint16,
                ),
            ]
        )
        probability_data = np.array(
            [
                [0.8, 0.8, 0.2, 0.2],
                [0.4, 0.6, 0.2, 0.2],
                [0.4, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    else:
        segmentation_data = np.stack(
            [
                np.array(
                    [
                        [[1, 1, 1], [1, 0, 5], [2, 2, 2]],
                        [[1, 0, 0], [2, 0, 5], [2, 0, 0]],
                    ],
                    dtype=np.uint16,
                ),
                np.array(
                    [
                        [[7, 7, 7], [8, 0, 7], [8, 8, 0]],
                        [[7, 0, 0], [8, 9, 9], [8, 0, 9]],
                    ],
                    dtype=np.uint16,
                ),
            ]
        )
        probability_data = np.array(
            [
                [[0.8, 0.8, 0.8], [0.4, 0.0, 0.2], [0.4, 0.6, 0.0]],
                [[0.8, 0.0, 0.0], [0.4, 0.0, 0.2], [0.4, 0.0, 0.0]],
            ],
            dtype=np.float32,
        )
    seg, seg_source = _lazy_segmentation(
        segmentation_data,
        layout,
        name="series",
        chunks=chunks,
        t_spacing=2.5,
    )
    fg, fg_source = _lazy_probability(
        probability_data,
        layout.split("T", 1)[1],
        name="static_fg",
        chunks=chunks[1:],
    )
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    assert kept.is_lazy and removed.is_lazy
    assert kept.is_timeseries and removed.is_timeseries
    assert kept.image_layout == removed.image_layout == ImageLayout(layout)
    assert kept.properties.t_spacing == removed.properties.t_spacing == 2.5
    assert kept.name == "series_fg_filtered"
    assert removed.name == "series_false_positives"
    assert seg_source.request_count == fg_source.request_count == 0

    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation(
                    segmentation_data, layout, name="series", t_spacing=2.5
                ),
                foreground=_eager_probability(
                    probability_data, layout.split("T", 1)[1], name="static_fg"
                ),
                threshold=0.5,
            )
        )
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    np.testing.assert_array_equal(computed_removed, expected_removed.get_data())
    assert seg_source.request_count > 0 and fg_source.request_count > 0
    n_timepoints = segmentation_data.shape[0]
    t_lengths = set()
    for region in seg_source.requests:
        assert not _is_full_region(region, segmentation_data.shape)
        start, stop, _ = region[0].indices(n_timepoints)
        t_lengths.add(stop - start)
    # Each timepoint is handled separately; no read mixes multiple T slices.
    assert t_lengths == {1}
    for region in fg_source.requests:
        assert not _is_full_region(region, probability_data.shape)


def test_foreground_time_series_pair_uses_matching_timepoint():
    segmentation_data = np.stack(
        [
            np.array([[1, 1, 0], [2, 2, 0], [0, 0, 0]], dtype=np.uint16),
            np.array([[5, 0, 0], [5, 5, 0], [0, 0, 0]], dtype=np.uint16),
        ]
    )
    probability_data = np.stack(
        [
            np.array([[0.9, 0.9, 0.0], [0.1, 0.1, 0.0], [0, 0, 0]], dtype=np.float32),
            np.array([[0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0, 0, 0]], dtype=np.float32),
        ]
    )
    seg, _ = _lazy_segmentation(
        segmentation_data, "TYX", name="seg", chunks=(1, 2, 2), t_spacing=1.0
    )
    fg, _ = _lazy_probability(
        probability_data, "TYX", name="fg", chunks=(1, 2, 2), t_spacing=1.0
    )
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation(
                    segmentation_data, "TYX", name="seg", t_spacing=1.0
                ),
                foreground=_eager_probability(
                    probability_data, "TYX", name="fg", t_spacing=1.0
                ),
                threshold=0.5,
            )
        )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    np.testing.assert_array_equal(computed_removed, expected_removed.get_data())


# --- Incremental foreground statistics and validation before writes ---


def test_foreground_validation_failure_happens_before_staged_writes():
    segmentation_data = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [2, 2, 0, 0],
            [2, 2, 0, 0],
        ],
        dtype=np.uint16,
    )
    probability_data = np.array(
        [
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 1.2, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    seg, seg_source = _lazy_segmentation(
        segmentation_data, "YX", name="seg", chunks=(2, 2)
    )
    fg, fg_source = _lazy_probability(probability_data, "YX", name="fg", chunks=(2, 2))
    sink = _CountingStagingSink()
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    staged_kept = sink.wrap(kept.lazy_data, "kept")
    staged_removed = sink.wrap(removed.lazy_data, "removed")
    assert seg_source.request_count == fg_source.request_count == 0
    with pytest.raises(ValueError, match=r"values in \[0, 1\]"):
        da.compute(staged_kept, staged_removed, scheduler="single-threaded")
    assert sink.writes == []
    assert seg_source.request_count > 0 and fg_source.request_count > 0
    for region in seg_source.requests + fg_source.requests:
        assert not _is_full_region(region, segmentation_data.shape)


def test_foreground_outputs_share_single_statistics_pass():
    segmentation_data = np.array(
        [
            [1, 1, 0, 5],
            [1, 0, 0, 5],
            [2, 2, 0, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.uint16,
    )
    probability_data = np.array(
        [
            [0.9, 0.9, 0.0, 0.2],
            [0.9, 0.0, 0.0, 0.2],
            [0.1, 0.1, 0.0, 0.0],
            [0.1, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    seg, seg_source = _lazy_segmentation(
        segmentation_data, "YX", name="seg", chunks=(2, 2)
    )
    fg, fg_source = _lazy_probability(probability_data, "YX", name="fg", chunks=(2, 2))

    def build():
        with streaming_mode(True):
            return remove_false_positives_by_foreground_probability_task(
                segmentation=seg, foreground=fg, threshold=0.5
            )

    kept_alone, _ = build()
    fg_source.reset()
    seg_source.reset()
    kept_alone.lazy_data.compute(scheduler="single-threaded")
    kept_alone_reads = fg_source.request_count
    kept_alone_seg_reads = seg_source.request_count

    _, removed_alone = build()
    fg_source.reset()
    seg_source.reset()
    removed_alone.lazy_data.compute(scheduler="single-threaded")
    removed_alone_reads = fg_source.request_count
    removed_alone_seg_reads = seg_source.request_count

    kept_both, removed_both = build()
    fg_source.reset()
    seg_source.reset()
    da.compute(
        kept_both.lazy_data,
        removed_both.lazy_data,
        scheduler="single-threaded",
    )
    both_reads = fg_source.request_count
    both_seg_reads = seg_source.request_count

    # Four 2x2 statistics blocks: each foreground input block is read once
    # for the shared statistics task, whether one or both outputs are computed.
    # Segmentation blocks are read once by statistics and once by the rewrite
    # pass, so 8 reads of 4 distinct blocks for every output combination.
    assert kept_alone_reads == removed_alone_reads == both_reads == 4
    assert both_reads < kept_alone_reads + removed_alone_reads
    assert kept_alone_seg_reads == removed_alone_seg_reads == both_seg_reads == 8
    for source in (fg_source, seg_source):
        distinct_regions = {
            tuple((entry.start, entry.stop) for entry in region)
            for region in source.requests
        }
        assert len(distinct_regions) == 4


# --- Structural admission, lazy graph, and sparse table budget checks ---


def test_label_transform_dispatch_refusals_before_reads():
    data = np.arange(4 * 4, dtype=np.uint16).reshape(4, 4)
    seg, seg_source = _lazy_segmentation(data, "YX", name="seg")
    raw, raw_source = _make_image(
        data, "YX", semantic_type=SemanticType.RAW, name="raw", lazy=True
    )
    fg, fg_source = _lazy_probability(
        np.ones((4, 4), dtype=np.float32), "YX", name="fg"
    )
    short, short_source = _make_image(
        np.ones((4, 3), dtype=np.float32),
        "YX",
        semantic_type=SemanticType.PREDICTION,
        name="short",
        lazy=True,
    )
    channel, channel_source = _make_image(
        np.ones((2, 4, 4), dtype=np.float32),
        "CYX",
        semantic_type=SemanticType.PREDICTION,
        name="channel",
        lazy=True,
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as semantic_exc:
            set_biggest_instance_to_zero_task(image=raw)
        assert semantic_exc.value.task_name == "set_biggest_instance_to_zero_task"
        assert "segmentation" in semantic_exc.value.reason.lower()

        with pytest.raises(StreamingUnsupportedError) as shape_exc:
            remove_false_positives_by_foreground_probability_task(
                segmentation=seg, foreground=short, threshold=0.5
            )
        assert (
            shape_exc.value.task_name
            == "remove_false_positives_by_foreground_probability_task"
        )
        assert "same shape" in shape_exc.value.reason

        with pytest.raises(StreamingUnsupportedError) as axes_exc:
            remove_false_positives_by_foreground_probability_task(
                segmentation=seg, foreground=channel, threshold=0.5
            )
        assert (
            axes_exc.value.task_name
            == "remove_false_positives_by_foreground_probability_task"
        )
        assert "axes" in axes_exc.value.reason

        with pytest.raises(StreamingUnsupportedError) as threshold_exc:
            remove_false_positives_by_foreground_probability_task(
                segmentation=seg, foreground=fg, threshold=float("nan")
            )
        assert "threshold" in threshold_exc.value.reason

    assert (
        seg_source.request_count
        == raw_source.request_count
        == fg_source.request_count
        == short_source.request_count
        == channel_source.request_count
        == 0
    )


def test_label_transform_working_set_dispatch_refusal_before_reads(low_budget):
    data = np.array(
        [[1, 1, 0, 0], [2, 2, 0, 0], [2, 0, 3, 3], [0, 0, 3, 3]],
        dtype=np.uint16,
    )
    fg_data = np.full(data.shape, 0.5, dtype=np.float32)
    seg, seg_source = _lazy_segmentation(data, "YX", name="seg", chunks=(2, 2))
    fg, fg_source = _lazy_probability(fg_data, "YX", name="fg", chunks=(2, 2))
    working_set = label_transform_working_set(
        [seg.lazy_data, fg.lazy_data],
        time_axes=(None, None),
        foreground=True,
    )
    low_budget(working_set.total_bytes - 1)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            remove_false_positives_by_foreground_probability_task(
                segmentation=seg, foreground=fg, threshold=0.5
            )
        assert (
            exc_info.value.task_name
            == "remove_false_positives_by_foreground_probability_task"
        )
        assert "output_buffers" in exc_info.value.reason
    assert seg_source.request_count == fg_source.request_count == 0

    low_budget(working_set.total_bytes)
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    assert kept.is_lazy and removed.is_lazy
    assert seg_source.request_count == fg_source.request_count == 0


@pytest.mark.parametrize("task", ["biggest", "foreground"])
def test_sparse_table_budget_refusal_before_staged_writes(task, low_budget):
    # 4x4 blocks of 2x2 = 4 voxels; sparse labels cover every voxel so the
    # per-label table grows well beyond one block's budget while source reads
    # remain bounded and no output block is ever staged.
    segmentation_data = np.arange(16, dtype=np.uint16).reshape(4, 4) + np.uint16(1)
    probability_data = np.full((4, 4), 0.75, dtype=np.float32)
    seg, seg_source = _lazy_segmentation(
        segmentation_data, "YX", name="seg", chunks=(2, 2)
    )
    sink = _CountingStagingSink()
    # Base dispatch working unit is 8 decoded + 8 output + 4*(2*2+32)=144
    # reduction scratch = 160 bytes for biggest; foreground adds the foreground
    # chunk (16), a second output block (8) and dual apply scratch.
    if task == "biggest":
        working_set = label_transform_working_set(
            [seg.lazy_data], time_axes=(None,), foreground=False
        )
        low_budget(working_set.total_bytes + 40)
        with streaming_mode(True):
            result = set_biggest_instance_to_zero_task(image=seg)
        staged = sink.wrap(result.lazy_data, "biggest")
    else:
        fg, fg_source = _lazy_probability(
            probability_data, "YX", name="fg", chunks=(2, 2)
        )
        working_set = label_transform_working_set(
            [seg.lazy_data, fg.lazy_data],
            time_axes=(None, None),
            foreground=True,
        )
        low_budget(working_set.total_bytes + 40)
        with streaming_mode(True):
            kept, _removed = remove_false_positives_by_foreground_probability_task(
                segmentation=seg, foreground=fg, threshold=0.5
            )
        staged = sink.wrap(kept.lazy_data, "kept")

    assert seg_source.request_count == 0
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        staged.compute(scheduler="single-threaded")
    assert exc_info.value.task_name in {
        "set_biggest_instance_to_zero_task",
        "remove_false_positives_by_foreground_probability_task",
    }
    reason = exc_info.value.reason
    assert "sparse label statistics table" in reason
    assert "exceeds" in reason
    assert sink.writes == []
    assert seg_source.request_count > 0
    for region in seg_source.requests:
        assert not _is_full_region(region, segmentation_data.shape)
        shape = _region_shape(region, segmentation_data.shape)
        assert shape[0] <= 2 and shape[1] <= 2
    if task == "foreground":
        assert fg_source.request_count > 0
        for region in fg_source.requests:
            assert not _is_full_region(region, probability_data.shape)


def test_label_transform_working_set_estimates_apply_scratch_and_dual_outputs(
    low_budget,
):
    segmentation_data = np.array(
        [
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 2, 2],
            [0, 0, 2, 0],
        ],
        dtype=np.uint16,
    )
    probability_data = np.full(segmentation_data.shape, 0.75, dtype=np.float32)
    seg, seg_source = _lazy_segmentation(
        segmentation_data, "YX", name="seg", chunks=(2, 2)
    )
    fg, fg_source = _lazy_probability(probability_data, "YX", name="fg", chunks=(2, 2))

    block_voxels = 4
    label_itemsize = np.dtype(np.uint16).itemsize
    apply_scratch = block_voxels * (17 + 2 * label_itemsize)
    biggest_reduction_scratch = _reduction_scratch_bytes(
        block_voxels, label_itemsize, foreground=False
    )
    assert biggest_reduction_scratch == block_voxels * (2 * label_itemsize + 32)
    assert biggest_reduction_scratch > apply_scratch
    biggest_working_set = label_transform_working_set(
        [seg.lazy_data], time_axes=(None,), foreground=False
    )
    assert biggest_working_set.task_scratch == biggest_reduction_scratch
    # The old 4*(itemsize+16)=72 scratch estimate gave an 88-byte unit; the
    # np.unique reduction temporaries need 144 scratch bytes (160 total) and
    # must refuse.
    old_biggest_total = 8 + 8 + block_voxels * (label_itemsize + 16)
    low_budget(old_biggest_total)
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as biggest_exc:
        set_biggest_instance_to_zero_task(image=seg)
    assert "task_scratch" in biggest_exc.value.reason
    assert seg_source.request_count == 0

    foreground_reduction_scratch = _reduction_scratch_bytes(
        block_voxels, label_itemsize, foreground=True
    )
    assert foreground_reduction_scratch == block_voxels * (3 * label_itemsize + 32)
    foreground_working_set = label_transform_working_set(
        [seg.lazy_data, fg.lazy_data],
        time_axes=(None, None),
        foreground=True,
    )
    assert foreground_working_set.output_buffers == 2 * (block_voxels * label_itemsize)
    assert foreground_working_set.task_scratch == 2 * apply_scratch
    # The old one-output/one-block estimate gave a 168-byte unit; dual
    # foreground outputs and both apply scratch sets need 208 bytes.
    old_foreground_total = (
        24 + block_voxels * label_itemsize + (block_voxels * (label_itemsize + 32))
    )
    low_budget(old_foreground_total)
    with (
        streaming_mode(True),
        pytest.raises(StreamingUnsupportedError) as foreground_exc,
    ):
        remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    assert "task_scratch" in foreground_exc.value.reason
    assert seg_source.request_count == fg_source.request_count == 0

    low_budget(foreground_working_set.total_bytes)
    with streaming_mode(True):
        kept, removed = remove_false_positives_by_foreground_probability_task(
            segmentation=seg, foreground=fg, threshold=0.5
        )
    assert kept.is_lazy and removed.is_lazy
    assert seg_source.request_count == fg_source.request_count == 0


def test_sparse_table_budget_includes_merge_transient(low_budget):
    # Two blocks with four labels each: the old table holds 4 labels, the new
    # block adds 4 labels with one overlap, and the merged table holds 7.
    segmentation_data = np.array(
        [
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 5, 6, 7],
            [1, 5, 6, 7],
        ],
        dtype=np.uint16,
    )
    seg, seg_source = _lazy_segmentation(
        segmentation_data, "YX", name="seg", chunks=(2, 4)
    )
    sink = _CountingStagingSink()
    working_set = label_transform_working_set(
        [seg.lazy_data], time_axes=(None,), foreground=False
    )
    stats = _SparseLabelStats(np.dtype(np.uint16), with_sums=False)
    final_table_bytes = stats.table_bytes(7)
    merge_peak = max(
        stats.merged_label_count_working_bytes(0, 4),
        stats.merge_working_bytes(0, 4, 4),
        stats.merged_label_count_working_bytes(4, 4),
        stats.merge_working_bytes(4, 4, 7),
    )
    assert merge_peak > final_table_bytes

    # Budgeting only the final table is insufficient during merge growth.
    low_budget(working_set.total_bytes + final_table_bytes)
    with streaming_mode(True):
        result = set_biggest_instance_to_zero_task(image=seg)
    staged = sink.wrap(result.lazy_data, "biggest")
    assert seg_source.request_count == 0
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        staged.compute(scheduler="single-threaded")
    assert "sparse label statistics table" in exc_info.value.reason
    assert "exceeds" in exc_info.value.reason
    assert sink.writes == []

    # Just below the full old+new+merged transient peak still refuses.
    low_budget(working_set.total_bytes + merge_peak - 1)
    with streaming_mode(True):
        result_at_peak = set_biggest_instance_to_zero_task(image=seg)
    with pytest.raises(StreamingUnsupportedError):
        result_at_peak.lazy_data.compute(scheduler="single-threaded")

    # At the transient peak the graph computes and matches eager.
    low_budget(working_set.total_bytes + merge_peak)
    with streaming_mode(True):
        result_at_budget = set_biggest_instance_to_zero_task(image=seg)
    computed = result_at_budget.lazy_data.compute(scheduler="single-threaded")
    with streaming_mode(False):
        expected = set_biggest_instance_to_zero_task(
            image=_eager_segmentation(segmentation_data, "YX", name="seg")
        )
    np.testing.assert_array_equal(computed, expected.get_data())


def test_foreground_budget_accounts_for_both_live_lookups(low_budget):
    budget = _LabelTransformBudget(
        task_name="remove_false_positives_by_foreground_probability_task",
        streaming_enabled=True,
        decoded_input=0,
        output_buffers=0,
        block_scratch=0,
        lookup_count=2,
    )
    with streaming_mode(True):
        low_budget(3 + 2 * 5 - 1)
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            budget.check(
                table_bytes=3,
                lookup_bytes=5,
                context="sparse label lookup table",
            )
        assert (
            exc_info.value.task_name
            == "remove_false_positives_by_foreground_probability_task"
        )
        assert "sparse label lookup table" in exc_info.value.reason
        assert "exceeds" in exc_info.value.reason

        low_budget(3 + 2 * 5)
        budget.check(
            table_bytes=3,
            lookup_bytes=5,
            context="sparse label lookup table",
        )


@pytest.mark.parametrize("instance_could_be_zero", [False, True])
def test_biggest_lookup_budget_charges_comparison_transient(
    instance_could_be_zero, low_budget
):
    labels = np.array([0, 1, 2], dtype=np.uint16)
    counts = np.array([5, 2, 1], dtype=np.int64)
    statistics = _LabelStatistics(
        labels=labels,
        counts=counts,
        sums=None,
        entry_bytes=int(labels.dtype.itemsize) + 8,
    )
    budget = _LabelTransformBudget(
        task_name="set_biggest_instance_to_zero_task",
        streaming_enabled=True,
        decoded_input=0,
        output_buffers=0,
        block_scratch=0,
    )
    label_dtype = np.dtype(np.uint16)
    output_dtype = np.dtype(np.uint16)
    lookup_bytes = int(labels.size) * int(label_dtype.itemsize + output_dtype.itemsize)
    comparison_mask_bytes = int(labels.size)
    required = statistics.nbytes + lookup_bytes + comparison_mask_bytes

    low_budget(required - 1)
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        _build_biggest_lookup(
            statistics,
            instance_could_be_zero=instance_could_be_zero,
            budget=budget,
            label_dtype=label_dtype,
            output_dtype=output_dtype,
        )
    assert "sparse label lookup table" in exc_info.value.reason
    assert "exceeds" in exc_info.value.reason

    low_budget(required)
    with streaming_mode(True):
        lookup = _build_biggest_lookup(
            statistics,
            instance_could_be_zero=instance_could_be_zero,
            budget=budget,
            label_dtype=label_dtype,
            output_dtype=output_dtype,
        )
    expected_new_labels = labels.copy()
    if not instance_could_be_zero:
        expected_new_labels[labels == 1] = 0
    np.testing.assert_array_equal(lookup.old_labels, labels)
    np.testing.assert_array_equal(lookup.new_labels, expected_new_labels)


def test_label_postprocessing_headless_serial_runner_streaming(tmp_path):
    segmentation_data = np.array(
        [
            [1, 1, 0, 5],
            [1, 0, 0, 5],
            [2, 2, 0, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.uint16,
    )
    probability_data = np.array(
        [
            [0.9, 0.9, 0.0, 0.2],
            [0.9, 0.0, 0.0, 0.2],
            [0.1, 0.1, 0.0, 0.0],
            [0.1, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    seg, seg_source = _lazy_segmentation(
        segmentation_data, "YX", name="seg", chunks=(2, 2)
    )
    fg, fg_source = _lazy_probability(probability_data, "YX", name="fg", chunks=(2, 2))
    dag_path = tmp_path / "workflow.yaml"
    dag_path.write_text("infos: {}\ninputs: {}\nlist_tasks: []\n")
    runner = SerialRunner(dag_path)
    task = Task(
        func="remove_false_positives_by_foreground_probability_task",
        images_inputs={
            "segmentation": seg.unique_name,
            "foreground": fg.unique_name,
        },
        parameters={"threshold": 0.5},
        outputs=["seg_fg_filtered", "seg_false_positives"],
        node_type=NodeType.NODE,
    )
    var_space = {seg.unique_name: seg, fg.unique_name: fg}
    with streaming_mode(True):
        var_space = runner.run_task(task, var_space)
    assert seg_source.request_count == fg_source.request_count == 0
    kept = var_space["seg_fg_filtered"]
    removed = var_space["seg_false_positives"]
    assert kept.is_lazy and removed.is_lazy
    computed_kept, computed_removed = da.compute(
        kept.lazy_data, removed.lazy_data, scheduler="single-threaded"
    )
    with streaming_mode(False):
        expected_kept, expected_removed = (
            remove_false_positives_by_foreground_probability_task(
                segmentation=_eager_segmentation(segmentation_data, "YX", name="seg"),
                foreground=_eager_probability(probability_data, "YX", name="fg"),
                threshold=0.5,
            )
        )
    np.testing.assert_array_equal(computed_kept, expected_kept.get_data())
    np.testing.assert_array_equal(computed_removed, expected_removed.get_data())


def test_relabel_and_nuclei_correction_refused_before_reads():
    data = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 2, 2],
            [0, 0, 2, 2],
        ],
        dtype=np.uint16,
    )
    seg, seg_source = _lazy_segmentation(data, "YX", name="seg", chunks=(2, 2))
    nuclei, nuclei_source = _lazy_segmentation(data, "YX", name="nuclei", chunks=(2, 2))
    boundary, boundary_source = _lazy_probability(
        np.ones((4, 4), dtype=np.float32), "YX", name="boundary"
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as relabel_exc:
            relabel_segmentation_task(image=seg, background=0)
        assert relabel_exc.value.task_name == "relabel_segmentation_task"
        assert "connected-component" in relabel_exc.value.reason
        assert "seam" in relabel_exc.value.reason

        with pytest.raises(StreamingUnsupportedError) as nuclei_exc:
            fix_over_under_segmentation_from_nuclei_task(
                cell_seg=seg,
                nuclei_seg=nuclei,
                threshold_merge=0.3,
                threshold_split=0.6,
                quantile_min=0.1,
                quantile_max=0.9,
                boundary=boundary,
            )
        assert (
            nuclei_exc.value.task_name == "fix_over_under_segmentation_from_nuclei_task"
        )
        assert "overlap" in nuclei_exc.value.reason
        assert "watershed" in nuclei_exc.value.reason

    assert (
        seg_source.request_count
        == nuclei_source.request_count
        == boundary_source.request_count
        == 0
    )

    # Eager relabeling behavior is unchanged.
    with streaming_mode(False):
        relabeled = relabel_segmentation_task(image=_eager_segmentation(data, "YX"))
    np.testing.assert_array_equal(relabeled.get_data(), relabel_segmentation(data))


def test_label_transform_dispatch_wrapper_and_counting_requests_are_bounded():
    data = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 3, 3],
            [0, 0, 3, 3],
        ],
        dtype=np.uint16,
    )
    seg, seg_source = _lazy_segmentation(data, "YX", chunks=(2, 2))
    with streaming_mode(True):
        result = set_biggest_instance_to_zero_task(image=seg)
    assert seg_source.request_count == 0
    computed = result.lazy_data.compute(scheduler="single-threaded")
    assert seg_source.request_count > 0
    counts = Counter(
        _region_shape(region, data.shape) for region in seg_source.requests
    )
    # Every read is a bounded block, never the full array.
    assert all(region != data.shape for region in counts)
    assert np.all(computed[data == 1] == 0)
    assert np.all(computed[data == 3] == 3)


# --- Slow fresh-process peak-RSS guard ---


@pytest.mark.slow
def test_streaming_label_transform_peak_rss_stays_bounded_as_extent_grows():
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import resource
        import numpy as np
        import dask.array as da
        from panseg.core.image import ImageLayout, ImageProperties, PanSegImage, SemanticType
        from panseg.core.streaming import streaming_mode
        from panseg.io.voxelsize import VoxelSize
        from panseg.tasks.dataprocessing_tasks import set_biggest_instance_to_zero_task, remove_false_positives_by_foreground_probability_task

        def make_plane():
            plane = np.zeros((64, 64), dtype=np.uint16)
            plane[0:32, 0:32] = 1
            plane[32:64, 32:64] = 2
            plane[0:16, 32:48] = 3
            return plane

        def run(z):
            plane = make_plane()
            stack = da.stack([da.from_array(plane, chunks=(64, 64)) for _ in range(z)], axis=0)
            # Rechunk time/Z into single-plane blocks: the working unit stays
            # one 64x64 block plus the fixed three-label sparse table.
            stack = stack.rechunk((1, 64, 64))
            vs = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
            props = ImageProperties(name="seg", semantic_type=SemanticType.SEGMENTATION, voxel_size=vs, image_layout=ImageLayout.ZYX, original_voxel_size=vs)
            image = PanSegImage(stack, props)
            with streaming_mode(True):
                result = set_biggest_instance_to_zero_task(image=image)
            computed = result.lazy_data.compute(scheduler="single-threaded")
            assert computed.shape == (z, 64, 64)
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

        small = run(8)
        large = run(192)
        print(small, large)
        """
    )
    worktree_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(worktree_root)
    output = subprocess.check_output(
        [sys.executable, "-c", script],
        env=env,
    )
    small_kb, large_kb = (int(value) for value in output.split()[-2:])
    # Full-volume materialization would grow by > 1.5 MB just for 192 planes,
    # and much more for intermediates; a fixed working unit stays flat.
    assert large_kb - small_kb < 64 * 1024
