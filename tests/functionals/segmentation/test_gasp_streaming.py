"""Golden and parity tests for streaming GASP (ticket 32)."""

import warnings

import numpy as np
import pytest
from elf.segmentation.gasp_utils import AccumulatorLongRangeAffs

from panseg.functionals.segmentation import gasp
from panseg.functionals.segmentation.gasp_streaming import (
    accumulate_streaming_gasp_rag,
    streaming_gasp,
)

OFFSETS = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]


def _eager_features(boundary_pmaps, superpixels):
    boundary = np.asarray(boundary_pmaps).astype("float32")
    labels = np.asarray(superpixels)
    if labels.ndim == 2:
        boundary = boundary[None]
        labels = labels[None]
    affinities = np.stack([boundary] * 3, axis=0).astype("float32")
    affinities = 1.0 - affinities
    featurer = AccumulatorLongRangeAffs(
        OFFSETS,
        verbose=False,
        n_threads=1,
        invert_affinities=False,
        statistic="mean",
        return_dict=True,
    )
    output = featurer(affinities, labels)
    return {
        "uv": np.asarray(output["graph"].uv_ids(), dtype=np.uint64),
        "edge_means": np.asarray(output["edge_indicators"]),
        "edge_sizes": np.asarray(output["edge_sizes"]),
        "mergeable": np.asarray(output["is_local_edge"]).astype(bool),
        "node_range": int(output["graph"].number_of_nodes),
    }


def _block_labels(shape, cell):
    indices = np.indices(shape)
    if len(shape) == 2:
        y, x = indices
        return (
            (y // cell[0]) * ((shape[1] + cell[1] - 1) // cell[1]) + x // cell[1]
        ).astype(np.uint32)
    z, y, x = indices
    ny = (shape[1] + cell[1] - 1) // cell[1]
    nx = (shape[2] + cell[2] - 1) // cell[2]
    return ((z // cell[0]) * (ny * nx) + (y // cell[1]) * nx + (x // cell[2])).astype(
        np.uint32
    )


def _yk_fixture():
    rng = np.random.default_rng(11)
    shape = (8, 10)
    superpixels = _block_labels(shape, (2, 2))
    boundary = rng.random(shape).astype(np.float32)
    return boundary, superpixels


def _zyx_fixture():
    rng = np.random.default_rng(13)
    shape = (4, 8, 8)
    superpixels = _block_labels(shape, (1, 2, 2))
    boundary = rng.random(shape).astype(np.float32)
    return boundary, superpixels


def _cross_plane_object_fixture():
    shape = (4, 8, 8)
    superpixels = _block_labels(shape, (1, 4, 4))
    boundary = np.zeros(shape, dtype=np.float32)
    # Vertical boundary between the left and right objects is high; all
    # within-object and cross-plane interfaces have boundary 0 (affinity 1).
    boundary[:, :, 3] = 1.0
    return boundary, superpixels


def _zero_and_background_fixture():
    rng = np.random.default_rng(17)
    shape = (4, 8, 8)
    superpixels = _block_labels(shape, (1, 2, 2)).astype(np.int64)
    # Keep 0 as a normal node and mask a region with the ELF background -1.
    superpixels[:, :2, -2:] = -1
    superpixels[0, 0, 0] = 0
    boundary = rng.random(shape).astype(np.float32)
    return boundary, superpixels


def _canonical_partition(labels):
    flat = np.asarray(labels).ravel()
    mapping = {}
    canonical = np.empty(flat.size, dtype=np.int64)
    next_id = 0
    for position, value in enumerate(flat.tolist()):
        if value not in mapping:
            mapping[value] = next_id
            next_id += 1
        canonical[position] = mapping[value]
    return canonical.reshape(labels.shape)


def _streaming_labels(boundary, superpixels, beta):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(
            streaming_gasp(boundary, superpixels, beta=beta, post_minsize=0)
        )


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("with_background", [False, True])
def test_golden_edge_features_match_eager_accumulator(ndim, with_background):
    rng = np.random.default_rng(21 + ndim + int(with_background))
    shape = (4, 5) if ndim == 2 else (3, 4, 5)
    superpixels = rng.integers(0, 5, size=shape).astype(np.int64)
    if with_background:
        mask = rng.random(shape) < 0.18
        superpixels[mask] = -1
    # Keep 0 as a normal superpixel node (and -1 may coexist with it).
    if ndim == 3:
        superpixels[0, 0, 0] = 0
    else:
        superpixels[0, 0] = 0
    boundary = rng.random(shape).astype(np.float32)

    features = accumulate_streaming_gasp_rag(boundary, superpixels)
    eager = _eager_features(boundary, superpixels)

    np.testing.assert_array_equal(features.uv, eager["uv"])
    np.testing.assert_array_equal(features.edge_means, eager["edge_means"])
    np.testing.assert_array_equal(features.edge_sizes, eager["edge_sizes"])
    np.testing.assert_array_equal(features.mergeable, eager["mergeable"])
    assert features.node_range == eager["node_range"]
    assert bool(np.any(features.pixel_counts > 0))
    assert len(features.uv) == len(features.edge_means) == len(features.edge_sizes)


def test_streaming_edge_features_include_zero_node_and_drop_background_edges():
    shape = (3, 6, 6)
    superpixels = np.full(shape, -1, dtype=np.int64)
    superpixels[:, :2, :] = 0
    superpixels[:, 2:4, :3] = 1
    superpixels[:, 4:, 3:] = 2
    boundary = np.zeros(shape, dtype=np.float32)
    features = accumulate_streaming_gasp_rag(boundary, superpixels)
    eager = _eager_features(boundary, superpixels)

    assert features.has_background_label is True
    assert features.background_label == 3
    assert 0 in features.uv[:, 0] or 0 in features.uv[:, 1]
    assert np.all(features.uv < 3)
    np.testing.assert_array_equal(features.uv, eager["uv"])
    np.testing.assert_array_equal(features.edge_means, eager["edge_means"])
    np.testing.assert_array_equal(features.edge_sizes, eager["edge_sizes"])
    assert int(features.pixel_counts[0]) == int(np.sum(superpixels == 0))
    assert int(features.pixel_counts.sum()) == int(np.sum(superpixels >= 0))


def test_accumulate_retains_counts_boxes_and_ignores_background():
    boundary, superpixels = _zero_and_background_fixture()
    features = accumulate_streaming_gasp_rag(boundary, superpixels, collect_bboxes=True)
    assert features.bbox_lower is not None and features.bbox_upper is not None
    assert features.bbox_lower.shape == (features.node_range, 3)
    assert features.bbox_upper.shape == (features.node_range, 3)
    assert features.has_background_label is True
    assert int(features.pixel_counts.sum()) == int(np.sum(superpixels >= 0))
    label = 0
    assert features.pixel_counts[label] > 0
    coords = np.argwhere(superpixels == label)
    np.testing.assert_array_equal(features.bbox_lower[label], coords.min(axis=0))
    np.testing.assert_array_equal(features.bbox_upper[label], coords.max(axis=0) + 1)


def test_cross_plane_bbox_union_matches_all_label_pixels():
    shape = (4, 8, 8)
    superpixels = np.zeros(shape, dtype=np.uint32)
    superpixels[0, 6:8, 1:3] = 7
    superpixels[3, 2:4, 5:7] = 7
    superpixels[1, 4, 4] = 7
    superpixels[0, 2, 2] = 9
    superpixels[2, 7, 0] = 9
    superpixels[3, 0, 7] = 9
    superpixels[1, 0, 0] = 9
    boundary = np.zeros(shape, dtype=np.float32)

    features = accumulate_streaming_gasp_rag(boundary, superpixels, collect_bboxes=True)
    assert features.bbox_lower is not None and features.bbox_upper is not None
    np.testing.assert_array_equal(features.bbox_lower[7], np.array([0, 2, 1]))
    np.testing.assert_array_equal(features.bbox_upper[7], np.array([4, 8, 7]))
    np.testing.assert_array_equal(features.bbox_lower[9], np.array([0, 0, 0]))
    np.testing.assert_array_equal(features.bbox_upper[9], np.array([4, 8, 8]))
    for label in (0, 7, 9):
        coords = np.argwhere(superpixels == label)
        np.testing.assert_array_equal(features.bbox_lower[label], coords.min(axis=0))
        np.testing.assert_array_equal(
            features.bbox_upper[label], coords.max(axis=0) + 1
        )
        assert int(features.pixel_counts[label]) == len(coords)


@pytest.mark.parametrize("beta", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("ndim", [2, 3])
def test_exact_labels_match_eager_on_tie_free_fixtures(ndim, beta):
    boundary, superpixels = _yk_fixture() if ndim == 2 else _zyx_fixture()
    eager = gasp(boundary, superpixels=superpixels, beta=beta, post_minsize=0)
    streamed = _streaming_labels(boundary, superpixels, beta)
    assert streamed.dtype == np.int64
    assert eager.dtype == np.int64
    np.testing.assert_array_equal(streamed, eager)


@pytest.mark.parametrize("beta", [0.2, 0.5, 0.7])
def test_exact_labels_for_cross_plane_object(beta):
    boundary, superpixels = _cross_plane_object_fixture()
    eager = gasp(boundary, superpixels=superpixels, beta=beta, post_minsize=0)
    streamed = _streaming_labels(boundary, superpixels, beta)
    np.testing.assert_array_equal(streamed, eager)
    # The object on the left spans all planes and must be one cluster.
    left_labels = streamed[:, :, :4]
    assert len(np.unique(left_labels)) == 1
    right_labels = streamed[:, :, 4:]
    assert len(np.unique(right_labels)) == 1


@pytest.mark.parametrize("beta", [0.2, 0.5, 0.8])
def test_zero_node_and_minus_one_background_rules_match_eager(beta):
    boundary, superpixels = _zero_and_background_fixture()
    with warnings.catch_warnings(record=True) as eager_warnings:
        warnings.simplefilter("always")
        eager = gasp(boundary, superpixels=superpixels, beta=beta, post_minsize=0)
    with warnings.catch_warnings(record=True) as streamed_warnings:
        warnings.simplefilter("always")
        streamed = np.asarray(
            streaming_gasp(boundary, superpixels, beta=beta, post_minsize=0)
        )
    assert streamed.dtype == np.int64
    np.testing.assert_array_equal(streamed, eager)
    background_mask = superpixels == -1
    assert np.all(streamed[background_mask] == 0)
    assert [str(item.message) for item in streamed_warnings] == [
        str(item.message) for item in eager_warnings
    ]
    if any(streamed_warnings):
        assert "Zero segment remapped to" in str(streamed_warnings[0].message)


def test_background_only_superpixels_refused():
    shape = (2, 4, 4)
    superpixels = np.full(shape, -1, dtype=np.int64)
    boundary = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValueError, match="only background"):
        accumulate_streaming_gasp_rag(boundary, superpixels)


@pytest.mark.parametrize("beta", [0.3, 0.5, 0.7])
def test_tie_heavy_fixture_has_partition_equivalence(beta):
    shape = (4, 4)
    superpixels = np.array(
        [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]],
        dtype=np.uint32,
    )
    boundary = np.full(shape, 0.5, dtype=np.float32)
    eager = gasp(boundary, superpixels=superpixels, beta=beta, post_minsize=0)
    streamed = _streaming_labels(boundary, superpixels, beta)
    np.testing.assert_array_equal(
        _canonical_partition(streamed), _canonical_partition(eager)
    )


def test_dtype_and_solver_label_ids_preserved():
    boundary, superpixels = _zero_and_background_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eager = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    streamed = _streaming_labels(boundary, superpixels, beta=0.5)
    assert streamed.dtype == np.int64
    np.testing.assert_array_equal(streamed, eager)
    # Solver IDs are preserved rather than compacted during projection.
    unique = np.unique(streamed)
    assert not np.array_equal(unique, np.arange(unique.size))


def test_post_minsize_matches_eager_on_small_clusters():
    boundary, superpixels = _yk_fixture()
    for post_minsize in (1, 4, 10):
        eager = gasp(
            boundary, superpixels=superpixels, beta=0.5, post_minsize=post_minsize
        )
        streamed = np.asarray(
            streaming_gasp(boundary, superpixels, beta=0.5, post_minsize=post_minsize)
        )
        assert streamed.dtype == np.uint32
        assert eager.dtype == np.uint32
        np.testing.assert_array_equal(streamed, eager)
        assert not np.any(streamed == 0)


def _partitions_equal(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    assert left.shape == right.shape
    return np.array_equal(_canonical_partition(left), _canonical_partition(right))


def _assert_post_minsize_parity(boundary, superpixels, *, beta, post_minsize):
    eager_before = gasp(boundary, superpixels=superpixels, beta=beta, post_minsize=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eager = gasp(
            boundary,
            superpixels=superpixels,
            beta=beta,
            post_minsize=post_minsize,
        )
        streamed = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=beta,
                post_minsize=post_minsize,
            )
        )
    assert streamed.dtype == np.uint32
    assert eager.dtype == np.uint32
    np.testing.assert_array_equal(streamed, eager)
    assert not np.any(streamed == 0)
    ids, counts = np.unique(eager_before, return_counts=True)
    surviving = ids[(counts >= post_minsize) & (ids != 0)]
    assert surviving.size > 0
    surviving_mask = np.isin(eager_before, surviving)
    np.testing.assert_array_equal(
        streamed[surviving_mask], eager_before[surviving_mask]
    )
    removed_mask = ~surviving_mask
    if np.any(removed_mask):
        np.testing.assert_array_equal(
            _canonical_partition(streamed[removed_mask]),
            _canonical_partition(eager[removed_mask]),
        )
    return streamed


def _adjacent_removals_fixture():
    shape = (6, 8)
    superpixels = np.empty(shape, dtype=np.uint32)
    superpixels[:, 0:4] = 0
    superpixels[0:3, 4:6] = 1
    superpixels[3:6, 4:6] = 2
    superpixels[:, 6:8] = 3
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[:, 3] = 1.0
    boundary[:, 5] = 1.0
    boundary[2, 4:6] = 1.0
    return boundary, superpixels


def _border_touching_fixture():
    shape = (6, 8)
    superpixels = np.ones(shape, dtype=np.uint32)
    superpixels[0, 0:2] = 0
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[0, 1] = 1.0
    boundary[1, 0:2] = 1.0
    return boundary, superpixels


def _cross_plane_fixture(z_count=4):
    shape = (z_count, 8, 8)
    z, y, x = np.indices(shape)
    superpixels = (z * 2 + (x >= 3)).astype(np.uint32)
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[:, :, 2] = 1.0
    return boundary, superpixels


def _fallback_component_fixture(z_count=8):
    shape = (z_count, 8, 8)
    z, y, x = np.indices(shape)
    superpixels = (z * 2 + (x >= 3)).astype(np.uint32)
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[:, :, 2] = 1.0
    return boundary, superpixels


def _background_touching_removed_fixture():
    # Fuzz-derived deterministic fixture: shape (3, 8, 5), beta 0.8 and
    # post_minsize 21 remove below-threshold clusters that touch -1 background.
    shape = (3, 8, 5)
    rng = np.random.default_rng(4)
    superpixels = rng.integers(0, 6, size=shape).astype(np.int64)
    superpixels[rng.random(shape) < 0.18] = -1
    boundary = rng.random(shape).astype(np.float32)
    return boundary, superpixels


def _mask_has_face_adjacency(left, right):
    for axis in range(left.ndim):
        left_slice = [slice(None)] * left.ndim
        right_slice = [slice(None)] * left.ndim
        left_slice[axis] = slice(0, -1)
        right_slice[axis] = slice(1, None)
        left_slice = tuple(left_slice)
        right_slice = tuple(right_slice)
        if np.any(left[left_slice] & right[right_slice]):
            return True
        if np.any(left[right_slice] & right[left_slice]):
            return True
    return False


@pytest.mark.parametrize(
    "fixture, post_minsize",
    [
        (_adjacent_removals_fixture, 10),
        (_border_touching_fixture, 10),
        (_cross_plane_fixture, 120),
    ],
)
def test_post_minsize_component_fixtures_match_eager(fixture, post_minsize):
    boundary, superpixels = fixture()
    streamed = _assert_post_minsize_parity(
        boundary,
        superpixels,
        beta=0.5,
        post_minsize=post_minsize,
    )
    if fixture is _border_touching_fixture:
        # The removed component touches the top and left image borders.
        assert np.all(streamed == 1)
    if fixture is _cross_plane_fixture:
        assert np.all(streamed == 1)
        # All planes belong to the one removed cross-plane component.
        assert streamed.shape[0] == 4


def test_post_minsize_surviving_labels_and_removed_partition():
    boundary, superpixels = _adjacent_removals_fixture()
    for beta in (0.3, 0.5, 0.8):
        _assert_post_minsize_parity(
            boundary,
            superpixels,
            beta=beta,
            post_minsize=10,
        )


def test_post_minsize_all_clusters_filtered_refuses_clearly():
    from panseg.core.streaming import StreamingUnsupportedError

    boundary, superpixels = _yk_fixture()
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        np.asarray(streaming_gasp(boundary, superpixels, beta=0.5, post_minsize=10_000))
    assert "no GASP cluster survives" in exc_info.value.reason
    assert "post_minsize" in exc_info.value.reason
    assert exc_info.value.task_name == "clustering_segmentation_task"


def test_post_minsize_background_pixels_filled_without_zeros():
    shape = (4, 8, 8)
    rng = np.random.default_rng(29)
    superpixels = rng.integers(0, 7, size=shape).astype(np.int64)
    superpixels[:, :2, -2:] = -1
    boundary = rng.random(shape).astype(np.float32)
    for post_minsize in (1, 20):
        _assert_post_minsize_parity(
            boundary,
            superpixels,
            beta=0.5,
            post_minsize=post_minsize,
        )


def test_post_minsize_background_adjacent_removed_cluster_matches_eager_exactly():
    boundary, superpixels = _background_touching_removed_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        before = gasp(boundary, superpixels=superpixels, beta=0.8, post_minsize=0)
    ids, counts = np.unique(before, return_counts=True)
    surviving = ids[(counts >= 21) & (ids != 0)]
    removed_pixels = (superpixels >= 0) & ~np.isin(before, surviving)
    assert _mask_has_face_adjacency(superpixels == -1, removed_pixels)

    streamed = _assert_post_minsize_parity(
        boundary,
        superpixels,
        beta=0.8,
        post_minsize=21,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eager = gasp(boundary, superpixels=superpixels, beta=0.8, post_minsize=21)
    # Exact labels, including the removed pixels flooded together with background.
    np.testing.assert_array_equal(streamed, eager)
