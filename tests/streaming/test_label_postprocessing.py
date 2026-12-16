"""Ticket 29: bounded streaming label postprocessing.

Covers the shared two-pass sparse label transform used by biggest-instance
removal and foreground-probability filtering: eager parity on small
deterministic fixtures (sparse IDs, disconnected same-ID regions, ties,
background-only, instance-could-be-zero, threshold boundaries, all-kept and
all-removed, static foreground broadcast over time, uneven grids and
seam-crossing regions), lazy graph construction, bounded source reads,
validation before staged writes, dispatch refusals before reads, and refusal
when the data-dependent sparse table exceeds the host-memory budget.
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
    relabel_segmentation,
    set_biggest_instance_to_zero,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.dataprocessing_tasks import (
    fix_over_under_segmentation_from_nuclei_task,
    relabel_segmentation_task,
    remove_false_positives_by_foreground_probability_task,
    set_biggest_instance_to_zero_task,
)
from panseg.tasks.workflow_handler import workflow_handler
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
    # Base dispatch working unit is 8 decoded + 8 output + 4*(2+16)=72 scratch
    # = 88 bytes for biggest; foreground adds the foreground chunk.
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
