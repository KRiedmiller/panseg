"""Task, structural, and refusal tests for streaming GASP (ticket 32)."""

import glob
import os
import tempfile
import threading
import warnings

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
    BUDGET_ENV_VAR,
    StreamingUnsupportedError,
    streaming_mode,
)
from panseg.functionals.segmentation import gasp
from panseg.functionals.segmentation import gasp_streaming as gasp_streaming_module
from panseg.functionals.segmentation.gasp_streaming import (
    _GASP_BYTES_PER_EDGE,
    _GASP_BYTES_PER_NODE,
    check_gasp_component_bounding_box,
    gasp_component_working_set,
    streaming_gasp,
)
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.segmentation_tasks import clustering_segmentation_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_registry_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


def _properties(layout="YX", *, name="image", semantic_type=None, t_spacing=None):
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    return ImageProperties(
        name=name,
        semantic_type=semantic_type or SemanticType.PREDICTION,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
        t_spacing=t_spacing,
    )


def _make_lazy_image(
    data,
    layout="YX",
    *,
    name="image",
    semantic_type=None,
    chunks=None,
    t_spacing=None,
):
    data = np.asarray(data)
    source = SliceLoggedSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    array = source.to_dask(chunks=chunks)
    image = PanSegImage(
        array,
        _properties(
            layout,
            name=name,
            semantic_type=semantic_type,
            t_spacing=t_spacing,
        ),
    )
    return image, source


def _eager_image(data, layout="YX", *, name="image", semantic_type=None):
    return PanSegImage(
        np.asarray(data),
        _properties(layout, name=name, semantic_type=semantic_type),
    )


def _block_labels_2d(shape, cell=(2, 2)):
    y, x = np.indices(shape)
    nx = (shape[1] + cell[1] - 1) // cell[1]
    return ((y // cell[0]) * nx + x // cell[1]).astype(np.uint32)


def _block_labels_3d(shape):
    z, y, x = np.indices(shape)
    ny = (shape[1] + 1) // 2
    nx = (shape[2] + 1) // 2
    return ((z) * (ny * nx) + (y // 2) * nx + (x // 2)).astype(np.uint32)


def _staging_files():
    pattern = os.path.join(tempfile.gettempdir(), "panseg-gasp-*.staging")
    return set(glob.glob(pattern))


def _request_volume(region):
    return int(np.prod([entry.stop - entry.start for entry in region]))


class _CountingSink:
    """Bounded test-only sink recording output chunk shapes/sizes."""

    def __init__(self):
        self._records = []
        self._lock = threading.Lock()

    def __setitem__(self, key, value):
        value = np.asarray(value)
        with self._lock:
            self._records.append((key, value.shape))

    @property
    def total_voxels(self):
        return sum(int(np.prod(shape)) for _key, shape in self._records)

    @property
    def max_chunk_voxels(self):
        return max(int(np.prod(shape)) for _key, shape in self._records)


def _is_full_region(region, shape):
    return all(
        entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(region, shape)
    )


def _assert_bounded_plane_requests(
    source, shape, *, max_request_volume, max_z_extent=1
):
    assert source.request_count > 0
    for region in source.requests:
        assert not _is_full_region(region, shape)
        assert _request_volume(region) <= max_request_volume
        if len(shape) == 3:
            z_slice = region[0]
            assert z_slice.stop - z_slice.start <= max_z_extent
        elif len(shape) == 4:
            assert region[0].stop - region[0].start <= 1
            assert region[1].stop - region[1].start <= max_z_extent


def _streaming_result(task_output):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(task_output.lazy_data)


@pytest.mark.parametrize(
    "layout,shape,beta",
    [
        ("YX", (8, 8), 0.2),
        ("YX", (8, 8), 0.8),
        ("ZYX", (4, 8, 8), 0.2),
        ("ZYX", (4, 8, 8), 0.5),
        ("ZYX", (4, 8, 8), 0.8),
    ],
)
def test_streaming_task_exact_labels_lazy_graph_and_metadata(layout, shape, beta):
    rng = np.random.default_rng(31 + int(beta * 10) + len(shape))
    superpixels = _block_labels_2d(shape) if layout == "YX" else _block_labels_3d(shape)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (4, 4) if layout == "YX" else (1, 4, 4)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, layout, name="boundary", chunks=chunks
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        layout,
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=chunks,
    )
    before_staging = _staging_files()

    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=beta,
            post_min_size=0,
        )

    assert result.is_lazy
    assert isinstance(result.lazy_data, da.Array)
    assert result.dtype == np.dtype("int64")
    assert result.shape == shape
    assert result.image_layout == ImageLayout(layout)
    assert result.semantic_type == SemanticType.SEGMENTATION
    assert result.voxel_size == boundary_image.voxel_size
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0

    computed = _streaming_result(result)
    eager = gasp(boundary, superpixels=superpixels, beta=beta, post_minsize=0)
    np.testing.assert_array_equal(computed, eager)
    assert computed.dtype == np.int64 and eager.dtype == np.int64

    max_volume = 16
    _assert_bounded_plane_requests(
        boundary_source, shape, max_request_volume=max_volume
    )
    _assert_bounded_plane_requests(
        superpixel_source, shape, max_request_volume=max_volume
    )
    assert _staging_files() == before_staging


def test_streaming_task_timeseries_independent_label_spaces():
    rng = np.random.default_rng(41)
    shape = (2, 3, 8, 8)
    superpixels = rng.integers(0, 5, size=(2, 3, 8, 8)).astype(np.int64)
    # Give the second timepoint a different label space and -1 background.
    superpixels[1] = rng.integers(0, 11, size=(3, 8, 8)).astype(np.int64)
    superpixels[1, :, 0, 0] = -1
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 1, 4, 4)
    boundary_image, boundary_source = _make_lazy_image(
        boundary,
        "TZYX",
        name="boundary_t",
        chunks=chunks,
        t_spacing=2.0,
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "TZYX",
        name="superpixels_t",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=chunks,
        t_spacing=2.0,
    )
    before_staging = _staging_files()

    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )

    assert result.is_lazy
    assert result.image_layout == ImageLayout.TZYX
    assert result.shape == shape
    assert result.dtype == np.dtype("int64")
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0

    computed = _streaming_result(result)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = np.stack(
            [
                gasp(
                    boundary[t],
                    superpixels=superpixels[t],
                    beta=0.5,
                    post_minsize=0,
                )
                for t in range(shape[0])
            ]
        )
    np.testing.assert_array_equal(computed, expected)
    assert not np.array_equal(computed[0], computed[1])
    _assert_bounded_plane_requests(boundary_source, shape, max_request_volume=16)
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=16)
    assert _staging_files() == before_staging


def test_structural_fixed_xy_plane_while_z_grows_no_full_volume_reads():
    rng = np.random.default_rng(51)
    yx_shape = (8, 8)
    base_boundary = rng.random(yx_shape).astype(np.float32)
    base_superpixels = _block_labels_2d(yx_shape)
    max_request_volumes = {}

    for z_count in (2, 6):
        shape = (z_count,) + yx_shape
        boundary = np.broadcast_to(base_boundary, shape).copy()
        superpixels = np.empty(shape, dtype=np.uint32)
        for z in range(z_count):
            superpixels[z] = base_superpixels + z * 16
        chunks = (1, 4, 4)
        boundary_image, boundary_source = _make_lazy_image(
            boundary, "ZYX", name=f"b{z_count}", chunks=chunks
        )
        superpixel_image, superpixel_source = _make_lazy_image(
            superpixels,
            "ZYX",
            name=f"sp{z_count}",
            semantic_type=SemanticType.SEGMENTATION,
            chunks=chunks,
        )
        before_staging = _staging_files()
        with streaming_mode(True):
            result = clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
        assert result.is_lazy
        assert boundary_source.request_count == 0
        assert superpixel_source.request_count == 0
        # The output graph is bounded per XY plane along Z; store it into a
        # counting sink rather than allocating a full output array in the test.
        assert all(chunk == 1 for chunk in result.lazy_data.chunks[0])
        sink = _CountingSink()
        da.store(result.lazy_data, sink, lock=False)
        assert sink.total_voxels == int(np.prod(shape))
        assert sink.max_chunk_voxels == int(np.prod(yx_shape))
        _assert_bounded_plane_requests(
            boundary_source, shape, max_request_volume=16, max_z_extent=1
        )
        _assert_bounded_plane_requests(
            superpixel_source, shape, max_request_volume=16, max_z_extent=1
        )
        max_request_volumes[z_count] = max(
            _request_volume(region) for region in boundary_source.requests
        )
        assert _staging_files() == before_staging
        max_superpixel_request = max(
            _request_volume(region) for region in superpixel_source.requests
        )
        assert max_superpixel_request <= 16

    assert max_request_volumes[2] == max_request_volumes[6] == 16


def test_node_range_refusal_reads_no_boundary_and_cleans_staging(monkeypatch):
    rng = np.random.default_rng(61)
    shape = (3, 8, 8)
    superpixels = _block_labels_3d(shape)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 4, 4)
    _, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=chunks
    )
    _, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=chunks,
    )
    node_count = int(superpixels.max()) + 1
    node_cost = node_count * _GASP_BYTES_PER_NODE
    monkeypatch.setenv(BUDGET_ENV_VAR, str(node_cost - 1))
    before_staging = _staging_files()
    monkeypatch.setattr(
        gasp_streaming_module.tempfile,
        "mkstemp",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("staging must not be created on node refusal")
        ),
    )

    output = streaming_gasp(
        boundary_source.to_dask(chunks=chunks),
        superpixel_source.to_dask(chunks=chunks),
        beta=0.5,
        post_minsize=0,
        task_name="clustering_segmentation_task",
        streaming_enabled=True,
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        output.compute()

    assert "node range" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert f"node range {node_count}" in exc_info.value.reason
    # Pass 0 may scan superpixels to learn max_label, but must not read the
    # boundary map or allocate graph/label arrays/staging before refusing.
    assert boundary_source.request_count == 0
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=16)
    assert _staging_files() == before_staging


def test_task_dispatch_lower_bound_refusal_zero_reads_and_ticket33_param(
    monkeypatch,
):
    rng = np.random.default_rng(62)
    shape = (2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(1, 2, 2)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 2, 2),
    )

    monkeypatch.setenv(BUDGET_ENV_VAR, str(_GASP_BYTES_PER_NODE - 1))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert "host memory budget" in exc_info.value.reason
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0

    monkeypatch.setenv(BUDGET_ENV_VAR, str(10**9))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="ticket 33"):
            clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=10,
            )
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0


def test_edge_cap_refusal_cleans_staging_and_never_projects(monkeypatch):
    rng = np.random.default_rng(71)
    shape = (3, 8, 8)
    superpixels = _block_labels_3d(shape)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 4, 4)
    _, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=chunks
    )
    _, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=chunks,
    )
    node_count = int(superpixels.max()) + 1
    node_cost = node_count * _GASP_BYTES_PER_NODE
    monkeypatch.setenv(BUDGET_ENV_VAR, str(node_cost + 2 * _GASP_BYTES_PER_EDGE))
    staging_calls = []
    monkeypatch.setattr(
        gasp_streaming_module,
        "_write_projection_staging",
        lambda *args, **kwargs: staging_calls.append(args),
    )
    before_staging = _staging_files()

    output = streaming_gasp(
        boundary_source.to_dask(chunks=chunks),
        superpixel_source.to_dask(chunks=chunks),
        beta=0.5,
        post_minsize=0,
        task_name="clustering_segmentation_task",
        streaming_enabled=True,
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        output.compute()

    assert "edge cap" in exc_info.value.reason
    assert "node range" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert staging_calls == []
    assert _staging_files() == before_staging
    # Reads are bounded even on the partial sweep before refusal.
    _assert_bounded_plane_requests(boundary_source, shape, max_request_volume=16)
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=16)


def test_non_seekable_lazy_source_refused_before_reads():
    rng = np.random.default_rng(81)
    shape = (2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(1, 2, 2)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 2, 2),
    )
    derived_boundary = boundary_image.derive_new(
        boundary_image.lazy_data * 2.0,
        name="derived_boundary",
    )
    derived_superpixels = superpixel_image.derive_new(
        superpixel_image.lazy_data * 2,
        name="derived_superpixels",
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="seekable materialized"):
            clustering_segmentation_task(
                image=derived_boundary,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
        with pytest.raises(StreamingUnsupportedError, match="seekable materialized"):
            clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=derived_superpixels,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0


def test_task_refuses_unsupported_modes_params_and_shapes_before_reads():
    rng = np.random.default_rng(91)
    shape = (2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(1, 2, 2)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 2, 2),
    )
    mismatch_image, mismatch_source = _make_lazy_image(
        rng.random((2, 5, 4)).astype(np.float32),
        "ZYX",
        name="mismatch",
        chunks=(1, 2, 2),
    )
    cases = [
        (
            {
                "image": boundary_image,
                "over_segmentation": superpixel_image,
                "mode": "multicut",
                "post_min_size": 0,
            },
            "mode='gasp'",
        ),
        (
            {
                "image": boundary_image,
                "over_segmentation": superpixel_image,
                "mode": "gasp",
                "post_min_size": 10,
            },
            "ticket 33",
        ),
        (
            {
                "image": boundary_image,
                "over_segmentation": None,
                "mode": "gasp",
                "post_min_size": 0,
            },
            "over_segmentation",
        ),
        (
            {
                "image": boundary_image,
                "over_segmentation": superpixel_image,
                "mode": "gasp",
                "beta": 1.5,
                "post_min_size": 0,
            },
            "beta",
        ),
        (
            {
                "image": mismatch_image,
                "over_segmentation": superpixel_image,
                "mode": "gasp",
                "post_min_size": 0,
            },
            "same shape",
        ),
    ]
    with streaming_mode(True):
        for kwargs, reason_fragment in cases:
            with pytest.raises(StreamingUnsupportedError) as exc_info:
                clustering_segmentation_task(**kwargs)
            assert reason_fragment in exc_info.value.reason
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0
    assert mismatch_source.request_count == 0


def test_component_bounding_box_seam_refusal_and_fit(monkeypatch):
    box_shape = (10, 10, 10)
    working_set = gasp_component_working_set(box_shape, halo=1)
    assert working_set.total_bytes > 0
    monkeypatch.setenv(BUDGET_ENV_VAR, str(working_set.total_bytes - 1))
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        check_gasp_component_bounding_box(box_shape, halo=1, streaming_enabled=True)
    assert "component bounding box" in exc_info.value.reason
    assert "host memory budget" in exc_info.value.reason

    monkeypatch.setenv(BUDGET_ENV_VAR, str(working_set.total_bytes))
    checked = check_gasp_component_bounding_box(
        box_shape, halo=1, streaming_enabled=True
    )
    assert checked.total_bytes == working_set.total_bytes


def test_timepoint_failure_discards_previous_staging_and_orders_reads(
    monkeypatch,
):
    rng = np.random.default_rng(111)
    shape = (2, 2, 4, 4)
    superpixels = np.zeros(shape, dtype=np.uint32)
    superpixels[0] = rng.integers(0, 3, size=(2, 4, 4)).astype(np.uint32)
    superpixels[1] = rng.integers(0, 16, size=(2, 4, 4)).astype(np.uint32)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 1, 2, 2)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "TZYX", name="boundary", chunks=chunks
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "TZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=chunks,
    )
    monkeypatch.setenv(BUDGET_ENV_VAR, str(3 * _GASP_BYTES_PER_NODE + 1000))
    before_staging = _staging_files()
    with streaming_mode(True):
        output = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    with pytest.raises(StreamingUnsupportedError, match="node range"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output.lazy_data.compute()
    assert _staging_files() == before_staging
    # Timepoint 0 is solved (and its staging discarded on timepoint 1 failure)
    # before timepoint 1 is read; source read order is deterministic.
    first_t1 = next(
        index
        for index, region in enumerate(superpixel_source.requests)
        if region[0].start == 1
    )
    assert all(region[0].start == 0 for region in superpixel_source.requests[:first_t1])
    assert all(region[0].start == 1 for region in superpixel_source.requests[first_t1:])
    assert all(region[0].start == 0 for region in boundary_source.requests)
    _assert_bounded_plane_requests(boundary_source, shape, max_request_volume=16)
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=16)


def test_failure_in_pass2_discards_private_staging(monkeypatch):
    rng = np.random.default_rng(101)
    shape = (2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    monkeypatch.setenv(BUDGET_ENV_VAR, str(10**9))
    before_staging = _staging_files()

    def fail_write(*args, **kwargs):
        raise RuntimeError("injected pass-2 failure")

    monkeypatch.setattr(gasp_streaming_module, "_write_projection_staging", fail_write)
    output = streaming_gasp(
        boundary,
        superpixels,
        beta=0.5,
        post_minsize=0,
        task_name="clustering_segmentation_task",
        streaming_enabled=True,
    )
    with pytest.raises(RuntimeError, match="injected pass-2 failure"):
        output.compute()
    assert _staging_files() == before_staging
