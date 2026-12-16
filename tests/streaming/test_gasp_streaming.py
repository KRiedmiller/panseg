"""Task, structural, and refusal tests for streaming GASP (ticket 32)."""

import gc
import glob
import os
import tempfile
import threading
import warnings
from pathlib import Path

import dask
import dask.array as da
import h5py
import numpy as np
import pytest
import yaml

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    crop_to_stack_layout,
)
from panseg.core.streaming import (
    BUDGET_ENV_VAR,
    StreamingUnsupportedError,
    streaming_mode,
)
from panseg.functionals.segmentation import aio_streaming as aio_streaming_module
from panseg.functionals.segmentation import gasp
from panseg.functionals.segmentation import gasp_streaming as gasp_streaming_module
from panseg.functionals.segmentation import streaming as streaming_module
from panseg.functionals.segmentation.aio_streaming import (
    check_aio_watershed_streaming,
)
from panseg.functionals.segmentation.gasp_streaming import (
    _GASP_BBOX_BYTES_PER_NODE,
    _GASP_BBOX_PLANE_BYTES_PER_VOXEL,
    _GASP_BYTES_PER_EDGE,
    _GASP_BYTES_PER_NODE,
    _GASP_PLANE_BYTES_PER_VOXEL,
    accumulate_streaming_gasp_rag,
    check_gasp_component_bounding_box,
    gasp_component_working_set,
    gasp_graph_working_set,
    streaming_gasp,
)
from panseg.headless.headless import run_headless_workflow
from panseg.io import h5 as h5_module
from panseg.io import zarr_streaming as zarr_module
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.segmentation_tasks import (
    aio_watershed_task,
    clustering_segmentation_task,
    dt_watershed_task,
)
from panseg.tasks.workflow_handler import StreamingFrameContext, workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource
from tests.streaming.zarr_fixtures import write_ome_zarr_image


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
    # A 2D image is a single XY plane, so a full-plane read is the one bounded
    # plane request; 3D/4D sources still reject a whole-volume read.
    source = SliceLoggedSource(data, reject_full_read=data.ndim > 2)
    if chunks is None:
        # Plane-aligned: one bounded YX plane chunk and extent 1 on leading
        # T/Z axes.
        chunks = tuple(1 for _ in data.shape[:-2]) + tuple(data.shape[-2:])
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


def _record_staging_lifecycle(monkeypatch):
    """Record GASP staging create/unlink order and peak live file count."""
    real_mkstemp = tempfile.mkstemp
    real_unlink = gasp_streaming_module._unlink_staging_path
    events = []
    live = set()
    max_live = [0]

    def recording_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        for stale in tuple(live):
            if not os.path.exists(stale):
                live.discard(stale)
        live.add(str(path))
        max_live[0] = max(max_live[0], len(live))
        events.append(("create", str(path)))
        return fd, path

    def recording_unlink(path):
        existed = path is not None and os.path.exists(path)
        result = real_unlink(path)
        if existed:
            live.discard(str(path))
            events.append(("unlink", str(path)))
        return result

    monkeypatch.setattr(gasp_streaming_module.tempfile, "mkstemp", recording_mkstemp)
    monkeypatch.setattr(gasp_streaming_module, "_unlink_staging_path", recording_unlink)
    return events, live, max_live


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
        if len(shape) > 2:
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
    chunks = (shape[-2], shape[-1]) if layout == "YX" else (1, shape[-2], shape[-1])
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

    max_volume = int(np.prod(shape[-2:]))
    _assert_bounded_plane_requests(
        boundary_source, shape, max_request_volume=max_volume
    )
    _assert_bounded_plane_requests(
        superpixel_source, shape, max_request_volume=max_volume
    )
    result.release_runtime_resources()
    assert _staging_files() == before_staging


def test_streaming_task_timeseries_independent_label_spaces():
    rng = np.random.default_rng(41)
    shape = (2, 3, 8, 8)
    superpixels = rng.integers(0, 5, size=(2, 3, 8, 8)).astype(np.int64)
    # Give the second timepoint a different label space and -1 background.
    superpixels[1] = rng.integers(0, 11, size=(3, 8, 8)).astype(np.int64)
    superpixels[1, :, 0, 0] = -1
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 1, 8, 8)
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
    _assert_bounded_plane_requests(boundary_source, shape, max_request_volume=64)
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=64)
    result.release_runtime_resources()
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
        chunks = (1, 8, 8)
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
            boundary_source, shape, max_request_volume=64, max_z_extent=1
        )
        _assert_bounded_plane_requests(
            superpixel_source, shape, max_request_volume=64, max_z_extent=1
        )
        max_request_volumes[z_count] = max(
            _request_volume(region) for region in boundary_source.requests
        )
        result.release_runtime_resources()
        assert _staging_files() == before_staging
        max_superpixel_request = max(
            _request_volume(region) for region in superpixel_source.requests
        )
        assert max_superpixel_request <= 64

    assert max_request_volumes[2] == max_request_volumes[6] == 64


def test_node_range_refusal_reads_no_boundary_and_cleans_staging(monkeypatch):
    rng = np.random.default_rng(61)
    shape = (3, 8, 8)
    superpixels = _block_labels_3d(shape)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 8, 8)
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
    node_cost = gasp_graph_working_set(node_count, 0, plane_shape=(8, 8)).total_bytes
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
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=64)
    assert _staging_files() == before_staging


def test_task_dispatch_lower_bound_refusal_zero_reads_and_ticket33_param(
    monkeypatch,
):
    rng = np.random.default_rng(62)
    shape = (2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(1, 4, 4)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 4, 4),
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
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=10,
        )
    assert result.is_lazy
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0


def test_edge_cap_refusal_cleans_staging_and_never_projects(monkeypatch):
    rng = np.random.default_rng(71)
    shape = (3, 8, 8)
    superpixels = _block_labels_3d(shape)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 8, 8)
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
    node_cost = gasp_graph_working_set(node_count, 0, plane_shape=(8, 8)).total_bytes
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
    _assert_bounded_plane_requests(boundary_source, shape, max_request_volume=64)
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=64)


def test_non_seekable_lazy_source_refused_before_reads():
    rng = np.random.default_rng(81)
    shape = (2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(1, 4, 4)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 4, 4),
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
        boundary, "ZYX", name="boundary", chunks=(1, 4, 4)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 4, 4),
    )
    mismatch_image, mismatch_source = _make_lazy_image(
        rng.random((2, 5, 4)).astype(np.float32),
        "ZYX",
        name="mismatch",
        chunks=(1, 5, 4),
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
                "post_min_size": -1,
            },
            "non-negative",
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
    chunks = (1, 1, 4, 4)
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
    # Timepoint 0 has a 3-node label space and fits with plane scratch;
    # timepoint 1 has 16 nodes and must refuse after t0 is solved/consumed.
    monkeypatch.setenv(
        BUDGET_ENV_VAR,
        str(gasp_graph_working_set(3, 0, plane_shape=(4, 4)).total_bytes + 1000),
    )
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


@pytest.mark.parametrize(
    "shape,layout,chunks",
    [
        ((4, 4, 4), "ZYX", (2, 4, 4)),
        ((4, 4, 4), "ZYX", (4, 4, 4)),
        ((8, 8), "YX", (4, 4)),
    ],
)
def test_plane_chunk_alignment_refused_before_reads(shape, layout, chunks):
    rng = np.random.default_rng(201)
    boundary = rng.random(shape).astype(np.float32)
    if layout == "YX":
        superpixels = _block_labels_2d(shape)
    else:
        superpixels = _block_labels_3d(shape)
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

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert "plane-aligned" in exc_info.value.reason
    assert "chunk" in exc_info.value.reason
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0

    with pytest.raises(StreamingUnsupportedError, match="plane-aligned"):
        streaming_gasp(
            boundary_image.lazy_data,
            superpixel_image.lazy_data,
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0


def test_coarse_materialized_source_rechunked_refused_before_reads():
    rng = np.random.default_rng(221)
    shape = (4, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(2, 4, 4)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 4, 4),
    )
    # Rechunking the coarse Z=2 source to a plane-aligned Z=1 grid must not
    # pass: every plane read would still materialize the original coarse block.
    rechunked_boundary = boundary_image.derive_new(
        boundary_image.lazy_data.rechunk((1, 4, 4)),
        name="boundary_rechunked",
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            clustering_segmentation_task(
                image=rechunked_boundary,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert "rechunk" in exc_info.value.reason or "granularity" in exc_info.value.reason
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            boundary_image.lazy_data.rechunk((1, 4, 4)),
            superpixel_image.lazy_data,
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "rechunk" in exc_info.value.reason or "granularity" in exc_info.value.reason
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0


def test_sliced_coarse_materialized_leaf_refused_before_reads():
    rng = np.random.default_rng(222)
    shape = (4, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_source = SliceLoggedSource(boundary)
    coarse_boundary = boundary_source.to_dask(chunks=(2, 4, 4))
    # Slicing down to one plane makes the final Dask chunk grid look
    # plane-aligned while the leaf delayed task still reads the coarse Z=2
    # source block.
    sliced_boundary = coarse_boundary[0:1]

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            sliced_boundary,
            superpixels[0:1],
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    assert "materialized reader task" in exc_info.value.reason
    assert boundary_source.request_count == 0


def test_t_spanning_chunk_refused_at_dispatch_before_reads():
    rng = np.random.default_rng(223)
    shape = (2, 2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = rng.integers(0, 3, size=shape).astype(np.uint32)
    chunks = (2, 1, 4, 4)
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

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert "plane-aligned" in exc_info.value.reason
    assert "chunk" in exc_info.value.reason
    assert "axis 0" in exc_info.value.reason or "T" in exc_info.value.reason
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0


def test_real_hdf5_and_zarr_coarse_storage_chunks_refused_with_plane_lazy_chunks(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(224)
    shape = (3, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    z, y, x = np.indices(shape)
    superpixels = (z * 4 + (y // 2) * 2 + x // 2).astype(np.uint32)
    h5_reads = []
    zarr_reads = []
    original_h5_read = h5_module.read_h5_region
    original_zarr_read = zarr_module.read_zarr_region

    def spy_h5_read(path, key, selection):
        h5_reads.append(selection)
        return original_h5_read(path, key, selection)

    def spy_zarr_read(path, array_path, selection):
        zarr_reads.append(selection)
        return original_zarr_read(path, array_path, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy_h5_read)
    monkeypatch.setattr(zarr_module, "read_zarr_region", spy_zarr_read)

    h5_path = tmp_path / "coarse.h5"
    _write_h5_dataset(h5_path, "boundary", boundary, (2, 4, 4))
    _write_h5_dataset(h5_path, "superpixels", superpixels, (2, 4, 4))
    h5_boundary_reader = h5_module.H5StreamingReader(
        h5_path, key="boundary", layout="ZYX"
    )
    h5_superpixel_reader = h5_module.H5StreamingReader(
        h5_path, key="superpixels", layout="ZYX"
    )
    h5_boundary = h5_boundary_reader.lazy_array(chunks=(1, 4, 4))
    h5_superpixels = h5_superpixel_reader.lazy_array(chunks=(1, 4, 4))

    zarr_boundary_path = tmp_path / "boundary.ome.zarr"
    zarr_superpixels_path = tmp_path / "superpixels.ome.zarr"
    for path, data in (
        (zarr_boundary_path, boundary),
        (zarr_superpixels_path, superpixels),
    ):
        write_ome_zarr_image(
            path,
            data,
            layout="zyx",
            version="0.5",
            pixel_size=(1.0, 1.0, 1.0),
            unit=("um", "um", "um"),
            chunks=(2, 4, 4),
        )
    zarr_boundary_reader = zarr_module.OMEZarrStreamingReader(
        zarr_boundary_path, task_name="test_zarr_boundary"
    )
    zarr_superpixel_reader = zarr_module.OMEZarrStreamingReader(
        zarr_superpixels_path, task_name="test_zarr_superpixels"
    )
    zarr_boundary = zarr_boundary_reader.lazy_array(chunks=(1, 4, 4))
    zarr_superpixels = zarr_superpixel_reader.lazy_array(chunks=(1, 4, 4))

    for boundary_array, superpixel_array in (
        (h5_boundary, h5_superpixels),
        (zarr_boundary, zarr_superpixels),
    ):
        # Final Dask chunks are plane aligned, but the physical storage chunk
        # is Z=2 and would decode two planes per plane read.
        assert all(length == 1 for length in boundary_array.chunks[0])
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            streaming_gasp(
                boundary_array,
                superpixel_array,
                beta=0.5,
                post_minsize=0,
                streaming_enabled=True,
            )
        assert "plane-aligned" in exc_info.value.reason
        assert "storage block shape (2, 4, 4)" in exc_info.value.reason
    assert h5_reads == []
    assert zarr_reads == []


def _make_coarse_storage_lazy(
    tmp_path, monkeypatch, backend, reads, *, shape=(3, 4, 4)
):
    boundary = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    if backend == "h5":
        path = tmp_path / "coarse_storage.h5"
        _write_h5_dataset(path, "boundary", boundary, (2, 4, 4))
        original_read = h5_module.read_h5_region

        def spy_read(path, key, selection):
            reads.append(selection)
            return original_read(path, key, selection)

        spy_read.__module__ = "panseg.io.h5"
        spy_read.__qualname__ = "read_h5_region"
        monkeypatch.setattr(h5_module, "read_h5_region", spy_read)
        reader = h5_module.H5StreamingReader(path, key="boundary", layout="ZYX")
    else:
        path = tmp_path / "coarse_storage.ome.zarr"
        write_ome_zarr_image(
            path,
            boundary,
            layout="zyx",
            version="0.5",
            pixel_size=(1.0, 1.0, 1.0),
            unit=("um", "um", "um"),
            chunks=(2, 4, 4),
        )
        original_read = zarr_module.read_zarr_region

        def spy_read(path, array_path, selection):
            reads.append(selection)
            return original_read(path, array_path, selection)

        spy_read.__module__ = "panseg.io.zarr_streaming"
        spy_read.__qualname__ = "read_zarr_region"
        monkeypatch.setattr(zarr_module, "read_zarr_region", spy_read)
        reader = zarr_module.OMEZarrStreamingReader(
            path, task_name="test_coarse_storage"
        )
    return reader.lazy_array(chunks=(1, 4, 4))


@pytest.mark.parametrize("backend", ["h5", "zarr"])
def test_merge_split_propagates_coarse_storage_marker_and_refuses(
    tmp_path, monkeypatch, backend
):
    reads = []
    coarse = _make_coarse_storage_lazy(tmp_path, monkeypatch, backend, reads)
    left = PanSegImage(coarse, _properties("ZYX", name="boundary_left"))
    right = PanSegImage(coarse, _properties("ZYX", name="boundary_right"))

    merged = left.merge_with(right)
    assert getattr(merged.lazy_data, "_panseg_source_block_shape", None) == (
        1,
        2,
        4,
        4,
    )
    channels = merged.split_channels()
    assert len(channels) == 2
    assert getattr(channels[0].lazy_data, "_panseg_source_block_shape", None) == (
        2,
        4,
        4,
    )

    superpixels = _block_labels_3d((3, 4, 4))
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            channels[0].lazy_data,
            superpixels,
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    assert "storage block shape (2, 4, 4)" in exc_info.value.reason
    assert reads == []


@pytest.mark.parametrize("backend", ["h5", "zarr"])
@pytest.mark.parametrize("operation", ["flip", "transpose"])
def test_direct_dask_flip_and_transpose_drop_marker_and_refuse_coarse_storage(
    tmp_path, monkeypatch, backend, operation
):
    reads = []
    coarse = _make_coarse_storage_lazy(tmp_path, monkeypatch, backend, reads)
    if operation == "flip":
        transformed = da.flip(coarse, axis=0)
    else:
        transformed = da.transpose(coarse, axes=(0, 2, 1))
    assert not hasattr(transformed, "_panseg_source_block_shape")

    superpixels = _block_labels_3d((3, 4, 4))
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            transformed,
            superpixels,
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    assert reads == []


def _known_h5_leaf_spy(tmp_path, monkeypatch, reads):
    boundary = np.zeros((3, 4, 4), dtype=np.float32)
    path = tmp_path / "leaf_selection.h5"
    _write_h5_dataset(path, "boundary", boundary, (1, 4, 4))
    original_read = h5_module.read_h5_region

    def spy_read(path, key, selection=None, **kwargs):
        reads.append((selection, kwargs))
        return original_read(path, key, selection)

    spy_read.__module__ = "panseg.io.h5"
    spy_read.__qualname__ = "read_h5_region"
    monkeypatch.setattr(h5_module, "read_h5_region", spy_read)
    return path, spy_read


@pytest.mark.parametrize("case", ["short", "kwargs", "nested_kwargs", "missing"])
def test_short_kwargs_and_missing_leaf_selections_refused_before_reads(
    tmp_path, monkeypatch, case
):
    reads = []
    path, spy_read = _known_h5_leaf_spy(tmp_path, monkeypatch, reads)
    if case == "short":
        leaf = da.from_delayed(
            dask.delayed(spy_read)(str(path), "boundary", (slice(0, 2),)),
            shape=(2, 4, 4),
            dtype=np.float32,
        )[0:1]
    elif case == "kwargs":
        leaf = da.from_delayed(
            dask.delayed(spy_read)(
                str(path),
                "boundary",
                selection=(slice(0, 2), slice(0, 4), slice(0, 4)),
            ),
            shape=(1, 4, 4),
            dtype=np.float32,
        )
    elif case == "nested_kwargs":
        leaf = da.from_delayed(
            dask.delayed(spy_read)(
                str(path),
                "boundary",
                options={"selection": (slice(0, 2), slice(0, 4), slice(0, 4))},
            ),
            shape=(1, 4, 4),
            dtype=np.float32,
        )
    else:
        leaf = da.from_delayed(
            dask.delayed(spy_read)(str(path), "boundary"),
            shape=(1, 4, 4),
            dtype=np.float32,
        )

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            leaf,
            np.zeros((1, 4, 4), dtype=np.uint32),
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    if case == "missing":
        assert "no extractable region selection" in exc_info.value.reason
    else:
        assert "materialized reader task" in exc_info.value.reason
    assert reads == []


def test_short_zarr_leaf_selection_refused_before_reads(tmp_path, monkeypatch):
    boundary = np.zeros((3, 4, 4), dtype=np.float32)
    path = tmp_path / "leaf_selection.ome.zarr"
    write_ome_zarr_image(
        path,
        boundary,
        layout="zyx",
        version="0.5",
        pixel_size=(1.0, 1.0, 1.0),
        unit=("um", "um", "um"),
        chunks=(1, 4, 4),
    )
    reads = []
    original_read = zarr_module.read_zarr_region

    def spy_read(path, array_path, selection):
        reads.append(selection)
        return original_read(path, array_path, selection)

    spy_read.__module__ = "panseg.io.zarr_streaming"
    spy_read.__qualname__ = "read_zarr_region"
    monkeypatch.setattr(zarr_module, "read_zarr_region", spy_read)
    leaf = da.from_delayed(
        dask.delayed(spy_read)(str(path), "s0", (slice(0, 2),)),
        shape=(2, 4, 4),
        dtype=np.float32,
    )[0:1]
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            leaf,
            np.zeros((1, 4, 4), dtype=np.uint32),
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    assert reads == []


def test_padded_plane_aligned_zarr_chunks_accepted_and_decoded_footprint_accounted(
    tmp_path,
):
    rng = np.random.default_rng(226)
    shape = (3, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_path = tmp_path / "padded_boundary.ome.zarr"
    superpixel_path = tmp_path / "padded_superpixels.ome.zarr"
    for path, data in (
        (boundary_path, boundary),
        (superpixel_path, superpixels),
    ):
        write_ome_zarr_image(
            path,
            data,
            layout="zyx",
            version="0.5",
            pixel_size=(1.0, 1.0, 1.0),
            unit=("um", "um", "um"),
            chunks=(1, 8, 8),
        )
    boundary_reader = zarr_module.OMEZarrStreamingReader(
        boundary_path, task_name="test_padded_boundary"
    )
    superpixel_reader = zarr_module.OMEZarrStreamingReader(
        superpixel_path, task_name="test_padded_superpixels"
    )
    boundary_chunk_bytes = 1 * 8 * 8 * np.dtype(np.float32).itemsize
    superpixel_chunk_bytes = 1 * 8 * 8 * np.dtype(np.uint32).itemsize
    assert boundary_reader.working_set().decoded_input == boundary_chunk_bytes
    assert superpixel_reader.working_set().decoded_input == superpixel_chunk_bytes
    boundary_array = boundary_reader.lazy_array(chunks=(1, 4, 4))
    superpixel_array = superpixel_reader.lazy_array(chunks=(1, 4, 4))

    dispatch_working_set = (
        gasp_streaming_module.check_clustering_segmentation_streaming(
            {
                "image": PanSegImage(
                    boundary_array, _properties("ZYX", name="padded_boundary")
                ),
                "over_segmentation": PanSegImage(
                    superpixel_array,
                    _properties(
                        "ZYX",
                        name="padded_superpixels",
                        semantic_type=SemanticType.SEGMENTATION,
                    ),
                ),
                "mode": "gasp",
                "beta": 0.5,
                "post_min_size": 0,
            }
        )
    )
    assert dispatch_working_set.decoded_input >= (
        boundary_chunk_bytes + superpixel_chunk_bytes
    )

    output = streaming_gasp(
        boundary_array,
        superpixel_array,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(output)
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    np.testing.assert_array_equal(computed, expected)
    for resource in getattr(output, "_panseg_runtime_resources", ()):
        resource.release()


@pytest.mark.parametrize("view_kind", ["squeeze_z", "timepoint"])
def test_singleton_dropped_axis_coarse_zarr_refused_zero_reads(
    tmp_path, monkeypatch, view_kind
):
    reads = []
    original_read = zarr_module.read_zarr_region

    def spy_read(path, array_path, selection):
        reads.append((str(path), selection))
        return original_read(path, array_path, selection)

    spy_read.__module__ = "panseg.io.zarr_streaming"
    spy_read.__qualname__ = "read_zarr_region"
    monkeypatch.setattr(zarr_module, "read_zarr_region", spy_read)

    if view_kind == "squeeze_z":
        shape = (1, 4, 4)
        zarr_layout = "zyx"
        image_layout = "ZYX"
        boundary = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
        superpixels = _block_labels_2d((4, 4))[None, :, :]
    else:
        shape = (2, 4, 4)
        zarr_layout = "tyx"
        image_layout = "TYX"
        boundary = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
        superpixels = np.stack(
            [_block_labels_2d((4, 4)), _block_labels_2d((4, 4)) + 4], axis=0
        ).astype(np.uint32)

    boundary_path = tmp_path / f"coarse_{view_kind}_boundary.ome.zarr"
    superpixel_path = tmp_path / f"coarse_{view_kind}_superpixels.ome.zarr"
    units = ("second", "um", "um") if view_kind == "timepoint" else ("um", "um", "um")
    for path, data in ((boundary_path, boundary), (superpixel_path, superpixels)):
        write_ome_zarr_image(
            path,
            data,
            layout=zarr_layout,
            version="0.5",
            pixel_size=(1.0, 1.0, 1.0),
            unit=units,
            chunks=(2, 4, 4),
        )
    boundary_reader = zarr_module.OMEZarrStreamingReader(
        boundary_path, task_name="test_coarse_singleton_boundary"
    )
    superpixel_reader = zarr_module.OMEZarrStreamingReader(
        superpixel_path, task_name="test_coarse_singleton_superpixels"
    )
    boundary_image = PanSegImage(
        boundary_reader.lazy_array(chunks=(1, 4, 4)),
        _properties(image_layout, name="coarse_singleton_boundary"),
    )
    superpixel_image = PanSegImage(
        superpixel_reader.lazy_array(chunks=(1, 4, 4)),
        _properties(
            image_layout,
            name="coarse_singleton_superpixels",
            semantic_type=SemanticType.SEGMENTATION,
        ),
    )
    if view_kind == "timepoint":
        boundary_view = boundary_image.timepoint_view(0)
        superpixel_view = superpixel_image.timepoint_view(0)
    else:
        boundary_view = boundary_image
        superpixel_view = superpixel_image

    assert boundary_view.shape == (4, 4)
    assert superpixel_view.shape == (4, 4)
    assert getattr(boundary_view.lazy_data, "_panseg_source_block_shape", None) is None
    assert (
        getattr(superpixel_view.lazy_data, "_panseg_source_block_shape", None) is None
    )
    assert getattr(
        boundary_view.lazy_data, "_panseg_source_dropped_chunk_spans", None
    ) == (2,)
    assert getattr(
        superpixel_view.lazy_data, "_panseg_source_dropped_chunk_spans", None
    ) == (2,)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            boundary_view.lazy_data,
            superpixel_view.lazy_data,
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    assert "storage block metadata is unavailable" in exc_info.value.reason
    assert reads == []


def test_inline_integer_slice_padded_singleton_z_custom_reader_refused_zero_reads():
    reads = []

    def marked_plane_reader(z_index):
        reads.append(z_index)
        return np.ones((4, 4), dtype=np.float32)

    marked_plane_reader.__panseg_seekable_reader__ = "test-padded-singleton-reader"
    boundary = da.stack(
        [
            da.from_delayed(
                dask.delayed(marked_plane_reader)(z_index),
                shape=(4, 4),
                dtype=np.float32,
            )
            for z_index in range(1)
        ],
        axis=0,
    )
    boundary._panseg_source_block_shape = (2, 8, 8)
    assert boundary.shape == (1, 4, 4)

    # The padded Z storage extent makes the 3D source unaligned.
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            boundary,
            _block_labels_2d((4, 4))[None, :, :],
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "storage block shape (2, 8, 8)" in exc_info.value.reason
    assert reads == []

    # Inline integer slicing drops Z through _take_axis: the marker must not
    # silently disappear and let the 2D result bypass admission checks.
    layout, selected = crop_to_stack_layout(boundary, "ZYX", "0,:,:")
    assert layout == "YX"
    assert selected.shape == (4, 4)
    assert hasattr(selected, "_panseg_source_block_shape")
    assert selected._panseg_source_block_shape is None
    assert selected._panseg_source_dropped_chunk_spans == (2,)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            selected,
            _block_labels_2d((4, 4)),
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    assert "storage block metadata is unavailable" in exc_info.value.reason
    assert reads == []


def test_edge_cap_refusal_reports_admitted_node_working_set_consistently(
    monkeypatch,
):
    rng = np.random.default_rng(225)
    shape = (3, 8, 8)
    superpixels = _block_labels_3d(shape)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 8, 8)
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
    boundary_array = boundary_source.to_dask(chunks=chunks)
    superpixel_array = superpixel_source.to_dask(chunks=chunks)
    boundary_array._panseg_source_block_shape = (1, 8, 8)
    superpixel_array._panseg_source_block_shape = (1, 8, 8)

    node_count = int(superpixels.max()) + 1
    plane_cost = gasp_graph_working_set(
        node_count,
        0,
        collect_bboxes=True,
        plane_shape=shape[-2:],
    ).total_bytes
    decoded_bytes = 2 * 1 * 8 * 8 * np.dtype(np.float32).itemsize
    assert (
        gasp_graph_working_set(node_count, 0, collect_bboxes=True).total_bytes
        + decoded_bytes
        < plane_cost + decoded_bytes
    )
    node_working_set_bytes = plane_cost + decoded_bytes
    monkeypatch.setenv(BUDGET_ENV_VAR, str(node_working_set_bytes))

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        accumulate_streaming_gasp_rag(
            boundary_array,
            superpixel_array,
            collect_bboxes=True,
            task_name="clustering_segmentation_task",
            streaming_enabled=True,
        )

    reason = exc_info.value.reason
    assert "edge cap" in reason
    assert "node range" in reason
    assert f"needs {node_working_set_bytes} bytes" in reason
    assert f"of {node_working_set_bytes} bytes" in reason
    assert f"including {decoded_bytes} decoded source bytes" in reason


@pytest.mark.parametrize("path", ["direct", "post_dispatch"])
def test_padded_source_decode_bytes_counted_in_runtime_node_budget(
    tmp_path, monkeypatch, path
):
    rng = np.random.default_rng(227)
    shape = (3, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_path = tmp_path / "budget_boundary.ome.zarr"
    superpixel_path = tmp_path / "budget_superpixels.ome.zarr"
    for zarr_path, data in (
        (boundary_path, boundary),
        (superpixel_path, superpixels),
    ):
        write_ome_zarr_image(
            zarr_path,
            data,
            layout="zyx",
            version="0.5",
            pixel_size=(1.0, 1.0, 1.0),
            unit=("um", "um", "um"),
            chunks=(1, 8, 8),
        )

    reads = []
    original_read = zarr_module.read_zarr_region

    def spy_read(zarr_path, array_path, selection):
        reads.append((str(zarr_path), selection))
        return original_read(zarr_path, array_path, selection)

    spy_read.__module__ = "panseg.io.zarr_streaming"
    spy_read.__qualname__ = "read_zarr_region"
    monkeypatch.setattr(zarr_module, "read_zarr_region", spy_read)

    boundary_array = zarr_module.OMEZarrStreamingReader(
        boundary_path, task_name="test_budget_boundary"
    ).lazy_array(chunks=(1, 4, 4))
    superpixel_array = zarr_module.OMEZarrStreamingReader(
        superpixel_path, task_name="test_budget_superpixels"
    ).lazy_array(chunks=(1, 4, 4))
    boundary_image = PanSegImage(
        boundary_array, _properties("ZYX", name="budget_boundary")
    )
    superpixel_image = PanSegImage(
        superpixel_array,
        _properties(
            "ZYX",
            name="budget_superpixels",
            semantic_type=SemanticType.SEGMENTATION,
        ),
    )

    decoded_source_bytes = 2 * 1 * 8 * 8 * np.dtype(np.float32).itemsize
    node_count = int(superpixels.max()) + 1
    node_cost = gasp_graph_working_set(
        node_count, 0, plane_shape=shape[-2:]
    ).total_bytes
    # One byte below the padded source decode footprint plus the graph working
    # set: dispatch's one-node lower bound still fits, runtime node admission
    # must refuse including the decoded source storage blocks.
    monkeypatch.setenv(BUDGET_ENV_VAR, str(node_cost + decoded_source_bytes - 1))

    if path == "direct":
        output = streaming_gasp(
            boundary_array,
            superpixel_array,
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            output.compute(scheduler="single-threaded")
    else:
        with streaming_mode(True):
            result = clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            result.lazy_data.compute(scheduler="single-threaded")
        result.release_runtime_resources()

    reason = exc_info.value.reason
    assert "node range" in reason
    assert f"node range {node_count}" in reason
    assert f"decoded_input={decoded_source_bytes}" in reason
    assert "budget" in reason
    assert all("budget_boundary.ome.zarr" not in zarr_path for zarr_path, _ in reads)
    # Pass 0 may scan superpixels to learn the node range before refusing.
    assert any("budget_superpixels.ome.zarr" in zarr_path for zarr_path, _ in reads)


def test_known_reader_allowlist_coarse_leaf_selection_refused_before_reads(tmp_path):
    boundary = np.zeros((3, 4, 4), dtype=np.float32)
    path = tmp_path / "known_reader.h5"
    _write_h5_dataset(path, "boundary", boundary, (1, 4, 4))
    reads = []
    original_read = h5_module.read_h5_region

    def reader(path, key, selection):
        reads.append(selection)
        return original_read(path, key, selection)

    # Match the HDF5 known-reader allowlist provenance without adding the
    # explicit seekable-source marker to the Dask array.
    reader.__module__ = "panseg.io.h5"
    reader.__qualname__ = "read_h5_region"
    coarse_selection = (slice(0, 2), slice(0, 4), slice(0, 4))
    coarse_boundary = da.from_delayed(
        dask.delayed(reader)(str(path), "boundary", coarse_selection),
        shape=(1, 4, 4),
        dtype=np.float32,
    )
    assert not hasattr(coarse_boundary, "_panseg_seekable_source")

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        streaming_gasp(
            coarse_boundary,
            np.zeros((1, 4, 4), dtype=np.uint32),
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
    assert "plane-aligned" in exc_info.value.reason
    assert "materialized reader task" in exc_info.value.reason
    assert reads == []


def test_dependency_free_delayed_closure_and_unmarked_reader_refused_before_reads():
    shape = (2, 4, 4)
    rng = np.random.default_rng(202)
    superpixels = _block_labels_3d(shape)
    boundary = rng.random(shape).astype(np.float32)
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 4, 4),
    )
    whole_reads = []

    def recompute():
        whole_reads.append("called")
        return boundary.copy()

    closure_boundary = da.from_delayed(
        dask.delayed(lambda: recompute())(), shape=shape, dtype=np.float32
    )
    closure_image = PanSegImage(
        closure_boundary, _properties("ZYX", name="closure_boundary")
    )
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="seekable materialized"):
            clustering_segmentation_task(
                image=closure_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert whole_reads == []
    assert superpixel_source.request_count == 0

    plane_reads = []

    def unmarked_reader(z_index):
        plane_reads.append(z_index)
        return np.zeros((4, 4), dtype=np.float32)

    unmarked_array = da.stack(
        [
            da.from_delayed(
                dask.delayed(unmarked_reader)(z_index),
                shape=(4, 4),
                dtype=np.float32,
            )
            for z_index in range(shape[0])
        ],
        axis=0,
    )
    unmarked_image = PanSegImage(
        unmarked_array, _properties("ZYX", name="unmarked_boundary")
    )
    with streaming_mode(True):
        with pytest.raises(
            StreamingUnsupportedError, match="marker|known reader provenance"
        ):
            clustering_segmentation_task(
                image=unmarked_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert plane_reads == []
    assert superpixel_source.request_count == 0


def test_explicit_seekable_reader_marker_accepted():
    shape = (2, 4, 4)
    rng = np.random.default_rng(203)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)

    def marked_plane_reader(z_index):
        return boundary[z_index].copy()

    marked_plane_reader.__panseg_seekable_reader__ = "test-marked-reader"
    boundary_array = da.stack(
        [
            da.from_delayed(
                dask.delayed(marked_plane_reader)(z_index),
                shape=(4, 4),
                dtype=np.float32,
            )
            for z_index in range(shape[0])
        ],
        axis=0,
    )
    output = streaming_gasp(
        boundary_array,
        superpixels,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(output)
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    np.testing.assert_array_equal(computed, expected)
    for resource in getattr(output, "_panseg_runtime_resources", ()):
        resource.release()


def test_ticket25_staged_plane_reader_contract_accepted():
    shape = (2, 4, 4)
    rng = np.random.default_rng(212)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)

    def _staged_plane_reader(plane_data, z_index):
        return plane_data[z_index].copy()

    # Match ticket-25's known staged plane reader provenance (module +
    # qualname) even though its branch is not merged in this worktree.
    _staged_plane_reader.__module__ = "panseg.functionals.segmentation.streaming"
    _staged_plane_reader.__qualname__ = "_read_staged_plane_task"

    boundary_array = da.stack(
        [
            da.from_delayed(
                dask.delayed(_staged_plane_reader)(boundary, z_index),
                shape=(4, 4),
                dtype=np.float32,
            )
            for z_index in range(shape[0])
        ],
        axis=0,
    )
    superpixel_array = da.stack(
        [
            da.from_delayed(
                dask.delayed(_staged_plane_reader)(superpixels, z_index),
                shape=(4, 4),
                dtype=superpixels.dtype,
            )
            for z_index in range(shape[0])
        ],
        axis=0,
    )
    output = streaming_gasp(
        boundary_array,
        superpixel_array,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(output)
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    np.testing.assert_array_equal(computed, expected)
    for resource in getattr(output, "_panseg_runtime_resources", ()):
        resource.release()


def _write_h5_dataset(path, key, data, chunks):
    with h5py.File(path, "a") as h5_file:
        dataset = h5_file.create_dataset(key, data=np.asarray(data), chunks=chunks)
        dataset.attrs["axis_order"] = "ZYX"
        dataset.attrs["element_size_um"] = (1.0, 1.0, 1.0)


def _selection_volume(selection, shape):
    total = 1
    for entry, extent in zip(selection, shape):
        if isinstance(entry, slice):
            start, stop, step = entry.indices(extent)
            total *= len(range(start, stop, step))
        else:
            total *= 1
    return total


def test_hdf5_adapter_plane_aligned_accepted_and_nonaligned_refused(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(204)
    shape = (3, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    z, y, x = np.indices(shape)
    superpixels = (z * 4 + (y // 2) * 2 + x // 2).astype(np.uint32)
    aligned_path = tmp_path / "aligned.h5"
    _write_h5_dataset(aligned_path, "boundary", boundary, (1, 4, 4))
    _write_h5_dataset(aligned_path, "superpixels", superpixels, (1, 4, 4))
    reads = []
    original_read = h5_module.read_h5_region

    def spy_read(path, key, selection):
        reads.append(selection)
        return original_read(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy_read)
    with streaming_mode(True):
        boundary_image = import_image_task(
            input_path=aligned_path,
            key="boundary",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="boundary",
        )
        superpixel_image = import_image_task(
            input_path=aligned_path,
            key="superpixels",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="superpixels",
        )
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(result.lazy_data)
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    np.testing.assert_array_equal(computed, expected)
    assert reads
    for selection in reads:
        assert _selection_volume(selection, shape) <= 16
        z_entry = selection[0]
        if isinstance(z_entry, slice):
            assert z_entry.stop - z_entry.start <= 1
    result.release_runtime_resources()

    nonaligned_path = tmp_path / "nonaligned.h5"
    _write_h5_dataset(nonaligned_path, "boundary", boundary, (2, 4, 4))
    _write_h5_dataset(nonaligned_path, "superpixels", superpixels, (2, 4, 4))
    reads.clear()
    with streaming_mode(True):
        bad_boundary = import_image_task(
            input_path=nonaligned_path,
            key="boundary",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="boundary_bad",
        )
        bad_superpixels = import_image_task(
            input_path=nonaligned_path,
            key="superpixels",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="superpixels_bad",
        )
        with pytest.raises(StreamingUnsupportedError, match="plane-aligned"):
            clustering_segmentation_task(
                image=bad_boundary,
                over_segmentation=bad_superpixels,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert reads == []


def test_ome_zarr_adapter_plane_aligned_accepted_and_nonaligned_refused(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(205)
    shape = (3, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    z, y, x = np.indices(shape)
    superpixels = (z * 4 + (y // 2) * 2 + x // 2).astype(np.uint32)

    def write_zarr(path, data, chunks):
        write_ome_zarr_image(
            path,
            data,
            layout="zyx",
            version="0.5",
            pixel_size=(1.0, 1.0, 1.0),
            unit=("um", "um", "um"),
            chunks=chunks,
        )

    aligned_boundary = tmp_path / "boundary.ome.zarr"
    aligned_superpixels = tmp_path / "superpixels.ome.zarr"
    write_zarr(aligned_boundary, boundary, (1, 4, 4))
    write_zarr(aligned_superpixels, superpixels, (1, 4, 4))
    reads = []
    original_read = zarr_module.read_zarr_region

    def spy_read(path, array_path, selection):
        reads.append(selection)
        return original_read(path, array_path, selection)

    monkeypatch.setattr(zarr_module, "read_zarr_region", spy_read)
    with streaming_mode(True):
        boundary_image = import_image_task(
            input_path=aligned_boundary,
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="boundary",
        )
        superpixel_image = import_image_task(
            input_path=aligned_superpixels,
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="superpixels",
        )
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(result.lazy_data)
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    np.testing.assert_array_equal(computed, expected)
    assert reads
    for selection in reads:
        assert _selection_volume(selection, shape) <= 16
        z_entry = selection[0]
        if isinstance(z_entry, slice):
            assert z_entry.stop - z_entry.start <= 1
    result.release_runtime_resources()

    nonaligned_boundary = tmp_path / "boundary_bad.ome.zarr"
    nonaligned_superpixels = tmp_path / "superpixels_bad.ome.zarr"
    write_zarr(nonaligned_boundary, boundary, (2, 4, 4))
    write_zarr(nonaligned_superpixels, superpixels, (2, 4, 4))
    reads.clear()
    with streaming_mode(True):
        bad_boundary = import_image_task(
            input_path=nonaligned_boundary,
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="boundary_bad",
        )
        bad_superpixels = import_image_task(
            input_path=nonaligned_superpixels,
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="superpixels_bad",
        )
        with pytest.raises(StreamingUnsupportedError, match="plane-aligned"):
            clustering_segmentation_task(
                image=bad_boundary,
                over_segmentation=bad_superpixels,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
    assert reads == []


def _make_result_images(shape=(3, 8, 8), *, rng=None):
    rng = rng or np.random.default_rng(206)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(1, shape[-2], shape[-1])
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, shape[-2], shape[-1]),
    )
    return boundary_image, superpixel_image, boundary_source, superpixel_source


def test_partial_compute_release_and_cancel_cleanup():
    boundary_image, superpixel_image, boundary_source, superpixel_source = (
        _make_result_images()
    )
    before = _staging_files()
    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    assert result.runtime_resources
    assert "runtime_resources" not in result.properties.model_dump()
    result.lazy_data[0].compute(scheduler="single-threaded")
    active = _staging_files() - before
    assert len(active) == 1
    result.release_runtime_resources()
    result.release_runtime_resources()
    assert _staging_files() == before
    boundary_requests = boundary_source.request_count
    superpixel_requests = superpixel_source.request_count
    with pytest.raises(StreamingUnsupportedError, match="released"):
        result.lazy_data[1].compute(scheduler="single-threaded")
    assert boundary_source.request_count == boundary_requests
    assert superpixel_source.request_count == superpixel_requests

    with streaming_mode(True):
        cancelled = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    cancelled.lazy_data[0].compute(scheduler="single-threaded")
    active = _staging_files() - before
    assert len(active) == 1
    for resource in cancelled.runtime_resources:
        resource.cancel()
    assert _staging_files() == before
    with pytest.raises(StreamingUnsupportedError, match="cancelled"):
        cancelled.lazy_data[1].compute(scheduler="single-threaded")
    cancelled.release_runtime_resources()


def test_partial_compute_dropped_output_and_gc_cleanup():
    boundary_image, superpixel_image, _, _ = _make_result_images()
    boundary = boundary_image.lazy_data
    superpixels = superpixel_image.lazy_data
    before = _staging_files()

    def produce_image_and_drop():
        with streaming_mode(True):
            result = clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
        result.lazy_data[0].compute(scheduler="single-threaded")
        assert len(_staging_files() - before) == 1

    def produce_array_and_drop():
        output = streaming_gasp(
            boundary,
            superpixels,
            beta=0.5,
            post_minsize=0,
            streaming_enabled=True,
        )
        output[0].compute(scheduler="single-threaded")
        assert len(_staging_files() - before) == 1

    produce_image_and_drop()
    gc.collect()
    gc.collect()
    assert _staging_files() == before
    produce_array_and_drop()
    gc.collect()
    gc.collect()
    assert _staging_files() == before


def test_repeated_plane_reads_retain_staging_and_cleanup_release_and_gc():
    boundary_image, superpixel_image, boundary_source, superpixel_source = (
        _make_result_images(shape=(3, 8, 8))
    )
    before = _staging_files()
    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    # Partial read + repeated request + full consumption must keep the seekable
    # projection staging alive instead of re-solving or erroring on later
    # export writer blocks.
    result.lazy_data[0].compute(scheduler="single-threaded")
    result.lazy_data[0].compute(scheduler="single-threaded")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(result.lazy_data)
    eager = gasp(
        np.asarray(boundary_image.lazy_data),
        superpixels=np.asarray(superpixel_image.lazy_data),
        beta=0.5,
        post_minsize=0,
    )
    np.testing.assert_array_equal(computed, eager)
    state = result.runtime_resources[0]
    assert state.has_active_staging()
    assert len(_staging_files() - before) == 1
    boundary_requests = boundary_source.request_count
    superpixel_requests = superpixel_source.request_count
    result.release_runtime_resources()
    assert not state.has_active_staging()
    assert _staging_files() == before
    with pytest.raises(StreamingUnsupportedError, match="released"):
        result.lazy_data[1].compute(scheduler="single-threaded")
    assert boundary_source.request_count == boundary_requests
    assert superpixel_source.request_count == superpixel_requests

    def produce_and_drop():
        with streaming_mode(True):
            dropped = clustering_segmentation_task(
                image=boundary_image,
                over_segmentation=superpixel_image,
                mode="gasp",
                beta=0.5,
                post_min_size=0,
            )
        dropped.lazy_data[0].compute(scheduler="single-threaded")
        dropped.lazy_data[0].compute(scheduler="single-threaded")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.asarray(dropped.lazy_data)
            assert _staging_files() != before

    produce_and_drop()
    gc.collect()
    gc.collect()
    assert _staging_files() == before


def test_single_plane_yx_repeated_subplane_reads_retain_staging():
    rng = np.random.default_rng(215)
    shape = (8, 8)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_2d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "YX", name="boundary", chunks=shape
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "YX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=shape,
    )
    before = _staging_files()
    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    first = result.lazy_data[0:4, 0:4].compute(scheduler="single-threaded")
    second = result.lazy_data[4:8, 4:8].compute(scheduler="single-threaded")
    expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    np.testing.assert_array_equal(first, expected[0:4, 0:4])
    np.testing.assert_array_equal(second, expected[4:8, 4:8])
    state = result.runtime_resources[0]
    assert state.has_active_staging()
    assert len(_staging_files() - before) == 1
    boundary_requests = boundary_source.request_count
    superpixel_requests = superpixel_source.request_count
    result.release_runtime_resources()
    assert _staging_files() == before
    assert boundary_source.request_count == boundary_requests
    assert superpixel_source.request_count == superpixel_requests


def test_exhausted_composite_staging_second_compute_raises_structured_refusal():
    _data, image, source = _aio_lazy_fixture(shape=(3, 8, 8), seed=216)
    before = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with streaming_mode(True):
            result = aio_watershed_task(
                image=image,
                nuclei=None,
                stacked=True,
                blockwise=False,
                min_size=1,
                beta=0.5,
                mode="gasp",
            )
            np.asarray(result.lazy_data)
    assert _staging_files() == before
    reads = source.request_count
    with pytest.raises(StreamingUnsupportedError, match="exhausted"):
        result.lazy_data.compute(scheduler="single-threaded")
    assert source.request_count == reads
    result.release_runtime_resources()


def test_projection_cancellation_cleans_staging_and_aborts_state(monkeypatch):
    class _Cancelled(BaseException):
        pass

    boundary_image, superpixel_image, _, _ = _make_result_images()
    before = _staging_files()

    def cancel_write(*args, **kwargs):
        raise _Cancelled()

    monkeypatch.setattr(
        gasp_streaming_module, "_write_projection_staging", cancel_write
    )
    output = streaming_gasp(
        boundary_image.lazy_data,
        superpixel_image.lazy_data,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
    )
    with pytest.raises(_Cancelled):
        output.compute(scheduler="single-threaded")
    assert _staging_files() == before
    state = getattr(output, "_panseg_runtime_resources")[0]
    assert state.is_aborted
    with pytest.raises(StreamingUnsupportedError, match="aborted"):
        output.compute(scheduler="single-threaded")


def test_plane_read_cancellation_cleans_staging_and_never_returns_zeros(monkeypatch):
    class _Cancelled(BaseException):
        pass

    boundary_image, superpixel_image, _, _ = _make_result_images()
    before = _staging_files()
    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    result.lazy_data[0].compute(scheduler="single-threaded")
    assert len(_staging_files() - before) == 1
    state = result.runtime_resources[0]
    original_read = state.read_plane

    def cancel_index_one(index):
        if index == 1:
            raise _Cancelled()
        return original_read(index)

    monkeypatch.setattr(state, "read_plane", cancel_index_one)
    with pytest.raises(_Cancelled):
        result.lazy_data[1].compute(scheduler="single-threaded")
    assert _staging_files() == before
    assert state.is_aborted
    with pytest.raises(StreamingUnsupportedError, match="aborted"):
        result.lazy_data[2].compute(scheduler="single-threaded")
    result.release_runtime_resources()


def test_concurrent_failure_isolation_keeps_unrelated_run_valid():
    rng = np.random.default_rng(207)
    shape = (3, 8, 8)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    before = _staging_files()

    output_a = streaming_gasp(
        boundary,
        superpixels,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
    )
    output_a[0].compute(scheduler="single-threaded")
    state_a = getattr(output_a, "_panseg_runtime_resources")[0]
    assert state_a.has_active_staging()
    assert len(_staging_files() - before) == 1

    invalid_superpixels = superpixels.astype(np.int64).copy()
    invalid_superpixels[0, 0, 0] = -5
    output_b = streaming_gasp(
        boundary,
        invalid_superpixels,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
    )
    errors = []
    a_results = []

    def run_failing_b():
        try:
            output_b.compute(scheduler="single-threaded")
        except BaseException as error:  # noqa: BLE001 - test records the error
            errors.append(error)

    def finish_valid_a():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a_results.append(np.asarray(output_a))
        except BaseException as error:  # noqa: BLE001 - test records the error
            errors.append(error)

    thread_b = threading.Thread(target=run_failing_b)
    thread_a = threading.Thread(target=finish_valid_a)
    thread_a.start()
    thread_b.start()
    thread_a.join(timeout=30)
    thread_b.join(timeout=30)
    assert not thread_a.is_alive() and not thread_b.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert len(a_results) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
    np.testing.assert_array_equal(a_results[0], expected)
    # Completing the partially consumed result repeated plane 0, so the
    # seekable projection staging is retained until explicit release/GC.
    assert state_a.has_active_staging()
    assert len(_staging_files() - before) == 1
    for resource in getattr(output_a, "_panseg_runtime_resources", ()):
        resource.release()
    assert not state_a.has_active_staging()
    assert _staging_files() == before


def test_aborted_sibling_staging_read_raises_not_zeros():
    rng = np.random.default_rng(208)
    shape = (3, 8, 8)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    before = _staging_files()
    context = StreamingFrameContext()
    output_valid = streaming_gasp(
        boundary,
        superpixels,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
        timepoint_context=context,
    )
    output_valid[0].compute(scheduler="single-threaded")
    state_valid = getattr(output_valid, "_panseg_runtime_resources")[0]
    assert state_valid.has_active_staging()
    assert len(_staging_files() - before) == 1

    # Same-run failure group without the ordering barrier: failure of the
    # sibling must abort the active state and reads must raise, not return
    # zero labels.
    context.previous = None
    invalid_superpixels = superpixels.astype(np.int64).copy()
    invalid_superpixels[0, 0, 0] = -5
    output_failing = streaming_gasp(
        boundary,
        invalid_superpixels,
        beta=0.5,
        post_minsize=0,
        streaming_enabled=True,
        timepoint_context=context,
    )
    with pytest.raises(ValueError):
        output_failing.compute(scheduler="single-threaded")
    assert state_valid.is_aborted
    assert not state_valid.has_active_staging()
    assert _staging_files() == before
    with pytest.raises(StreamingUnsupportedError, match="aborted"):
        output_valid[1].compute(scheduler="single-threaded")


def test_multi_timepoint_staging_file_count_and_disk_bound(tmp_path, monkeypatch):
    rng = np.random.default_rng(209)
    shape = (4, 2, 4, 4)
    superpixels = rng.integers(0, 5, size=shape).astype(np.uint32)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 1, 4, 4)
    boundary_image, _ = _make_lazy_image(
        boundary, "TZYX", name="boundary_t", chunks=chunks
    )
    superpixel_image, _ = _make_lazy_image(
        superpixels,
        "TZYX",
        name="superpixels_t",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=chunks,
    )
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

    before = _staging_files()
    real_mkstemp = tempfile.mkstemp
    real_write = gasp_streaming_module._write_projection_staging
    created = set()
    max_live = [0]
    max_file_size = [0]

    def recording_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created.add(path)
        for live_path in list(created):
            if not os.path.exists(live_path):
                created.discard(live_path)
        max_live[0] = max(max_live[0], len(created))
        return fd, path

    def recording_write(superpixel_source, out_shape, lut, background_value, path):
        result = real_write(superpixel_source, out_shape, lut, background_value, path)
        if os.path.exists(path):
            max_file_size[0] = max(max_file_size[0], os.path.getsize(path))
        return result

    monkeypatch.setattr(gasp_streaming_module.tempfile, "mkstemp", recording_mkstemp)
    monkeypatch.setattr(
        gasp_streaming_module, "_write_projection_staging", recording_write
    )

    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(result.lazy_data)
    np.testing.assert_array_equal(computed, expected)
    assert max_live[0] == 1
    assert (
        max_file_size[0] <= shape[1] * shape[2] * shape[3] * np.dtype(np.int64).itemsize
    )
    assert _staging_files() == before
    result.release_runtime_resources()

    # Lazy timepoint independence/ordering: each timepoint can be requested
    # separately without deadlock, still with bounded staging files.
    max_live[0] = 0
    max_file_size[0] = 0
    with streaming_mode(True):
        result_separate = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    for t_index in range(shape[0]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            computed_t = np.asarray(result_separate.lazy_data[t_index])
        np.testing.assert_array_equal(computed_t, expected[t_index])
    assert max_live[0] == 1
    assert (
        max_file_size[0] <= shape[1] * shape[2] * shape[3] * np.dtype(np.int64).itemsize
    )
    result_separate.release_runtime_resources()
    assert _staging_files() == before


def test_multi_timepoint_repeated_read_exhausts_prior_staging_before_next_solve(
    monkeypatch,
):
    rng = np.random.default_rng(211)
    shape = (2, 2, 4, 4)
    superpixels = rng.integers(0, 6, size=shape).astype(np.uint32)
    boundary = rng.random(shape).astype(np.float32)
    chunks = (1, 1, 4, 4)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "TZYX", name="boundary_t", chunks=chunks
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "TZYX",
        name="superpixels_t",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=chunks,
    )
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

    before = _staging_files()
    events, _live, max_live = _record_staging_lifecycle(monkeypatch)
    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
    states = [
        resource
        for resource in result.runtime_resources
        if hasattr(resource, "has_active_staging")
    ]
    assert len(states) == 2
    state_t0, state_t1 = states

    # Partial read followed by a full pass repeats plane 0 of T0, so T0 keeps
    # its seekable staging file alive for repeated reads.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result.lazy_data[0, 0].compute(scheduler="single-threaded")
        assert state_t0.has_active_staging()
        assert len(_staging_files() - before) == 1
        t0_path = next(iter(_staging_files() - before))
        computed_t0 = result.lazy_data[0].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed_t0, expected[0])
    assert state_t0.has_active_staging()
    assert not state_t1.has_active_staging()
    assert events == [("create", t0_path)]

    # Requesting T1 solves it after the T0 plane barrier. T0's retained file
    # must be unlinked and T0 marked exhausted before T1's file is created.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed_t1 = result.lazy_data[1].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed_t1, expected[1])
    assert max_live[0] == 1
    assert state_t0.is_exhausted
    assert not state_t0.is_released
    assert not state_t0.is_aborted
    assert not state_t0.has_active_staging()
    assert not os.path.exists(t0_path)
    assert not state_t1.has_active_staging()
    assert _staging_files() == before
    creates = [
        (index, path) for index, (kind, path) in enumerate(events) if kind == "create"
    ]
    assert len(creates) == 2
    assert creates[0] == (0, t0_path)
    t1_path = creates[1][1]
    assert ("unlink", t0_path) in events
    assert events.index(("unlink", t0_path)) < creates[1][0]
    assert ("unlink", t1_path) in events

    # An exhausted state refuses direct reads, while a sequential timepoint
    # can still be re-solved by a later separate compute.
    with pytest.raises(StreamingUnsupportedError, match="already consumed"):
        state_t0.read_plane(0)
    boundary_requests = boundary_source.request_count
    superpixel_requests = superpixel_source.request_count
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resolved_t0 = result.lazy_data[0].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(resolved_t0, expected[0])
    assert boundary_source.request_count > boundary_requests
    assert superpixel_source.request_count > superpixel_requests
    assert not state_t0.has_active_staging()
    assert _staging_files() == before
    assert max_live[0] == 1
    result.release_runtime_resources()
    assert _staging_files() == before

    # Dropping a partially requested T1 after T0's repeated-read staging was
    # superseded leaves only T1's live staging file, cleaned by GC.
    def produce_and_drop():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with streaming_mode(True):
                dropped = clustering_segmentation_task(
                    image=boundary_image,
                    over_segmentation=superpixel_image,
                    mode="gasp",
                    beta=0.5,
                    post_min_size=0,
                )
        dropped_states = [
            resource
            for resource in dropped.runtime_resources
            if hasattr(resource, "has_active_staging")
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dropped.lazy_data[0, 0].compute(scheduler="single-threaded")
            dropped.lazy_data[0].compute(scheduler="single-threaded")
            assert dropped_states[0].has_active_staging()
            dropped.lazy_data[1, 0].compute(scheduler="single-threaded")
        assert dropped_states[0].is_exhausted
        assert not dropped_states[0].has_active_staging()
        assert dropped_states[1].has_active_staging()
        assert len(_staging_files() - before) == 1

    produce_and_drop()
    gc.collect()
    gc.collect()
    assert max_live[0] == 1
    assert _staging_files() == before


def test_plane_and_bbox_scratch_working_set_and_seam_refusal(monkeypatch):
    plane_shape = (8, 8)
    plane_voxels = int(np.prod(plane_shape))
    base = gasp_graph_working_set(5, 3).total_bytes
    with_plane = gasp_graph_working_set(5, 3, plane_shape=plane_shape).total_bytes
    assert with_plane == base + plane_voxels * _GASP_PLANE_BYTES_PER_VOXEL
    with_bboxes = gasp_graph_working_set(
        5, 3, collect_bboxes=True, plane_shape=plane_shape
    ).total_bytes
    assert with_bboxes == (
        base
        + plane_voxels
        * (_GASP_PLANE_BYTES_PER_VOXEL + _GASP_BBOX_PLANE_BYTES_PER_VOXEL)
        + 5 * _GASP_BBOX_BYTES_PER_NODE
    )

    rng = np.random.default_rng(210)
    shape = (2, 8, 8)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    boundary_image, boundary_source = _make_lazy_image(
        boundary, "ZYX", name="boundary", chunks=(1, 8, 8)
    )
    superpixel_image, superpixel_source = _make_lazy_image(
        superpixels,
        "ZYX",
        name="superpixels",
        semantic_type=SemanticType.SEGMENTATION,
        chunks=(1, 8, 8),
    )
    node_count = int(superpixels.max()) + 1
    base_budget = gasp_graph_working_set(
        node_count, 0, plane_shape=plane_shape
    ).total_bytes
    bbox_budget = gasp_graph_working_set(
        node_count, 0, collect_bboxes=True, plane_shape=plane_shape
    ).total_bytes
    assert bbox_budget > base_budget
    monkeypatch.setenv(BUDGET_ENV_VAR, str(base_budget))

    bbox_calls = []
    monkeypatch.setattr(
        gasp_streaming_module,
        "_update_bboxes",
        lambda *args, **kwargs: bbox_calls.append(args),
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        accumulate_streaming_gasp_rag(
            boundary_image.lazy_data,
            superpixel_image.lazy_data,
            collect_bboxes=True,
            streaming_enabled=True,
        )
    assert "budget" in exc_info.value.reason
    assert "plane shape" in exc_info.value.reason
    assert bbox_calls == []
    assert boundary_source.request_count == 0
    _assert_bounded_plane_requests(superpixel_source, shape, max_request_volume=64)


def test_headless_streaming_gasp_workflow_dispatch(tmp_path, monkeypatch):
    rng = np.random.default_rng(211)
    shape = (2, 4, 4)
    boundary = rng.random(shape).astype(np.float32)
    superpixels = _block_labels_3d(shape)
    input_path = tmp_path / "input.h5"
    _write_h5_dataset(input_path, "boundary", boundary, (1, 4, 4))
    _write_h5_dataset(input_path, "superpixels", superpixels, (1, 4, 4))

    workflow_handler.clean_dag()
    with streaming_mode(False):
        boundary_image = import_image_task(
            input_path=input_path,
            key="boundary",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="boundary",
        )
        superpixel_image = import_image_task(
            input_path=input_path,
            key="superpixels",
            semantic_type="segmentation",
            stack_layout="ZYX",
            image_name="superpixels",
        )
        segmentation = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=0,
        )
        export_image_task(
            image=segmentation,
            export_directory=tmp_path / "expected",
            name_pattern="result",
            key="result",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint16",
        )
    workflow_handler.set_streaming(True)
    workflow_path = tmp_path / "workflow.yaml"
    workflow_handler.save_to_yaml(workflow_path)
    config = yaml.safe_load(workflow_path.read_text())
    assert config["streaming"] is True
    output_dir = tmp_path / "streamed"
    inputs = {}
    for key in config["infos"]["inputs_schema"]:
        if key.startswith("input_path"):
            inputs[key] = str(input_path)
        elif key.startswith("export_directory"):
            inputs[key] = str(output_dir)
        elif key.startswith("name_pattern"):
            inputs[key] = "result"
        else:  # pragma: no cover - workflow schema assertion
            raise AssertionError(f"unexpected workflow input {key}")
    config["inputs"] = inputs
    workflow_path.write_text(yaml.safe_dump(config))

    calls = []
    from panseg.tasks import segmentation_tasks as segmentation_tasks_module

    original_streaming_gasp = segmentation_tasks_module.streaming_gasp

    def spy_streaming_gasp(*args, **kwargs):
        calls.append(kwargs.get("task_name"))
        return original_streaming_gasp(*args, **kwargs)

    monkeypatch.setattr(segmentation_tasks_module, "streaming_gasp", spy_streaming_gasp)
    before_staging = _staging_files()
    run_headless_workflow(workflow_path)
    assert calls == ["clustering_segmentation_task"]
    gc.collect()
    gc.collect()
    assert _staging_files() == before_staging

    output_path = output_dir / "result.h5"
    assert output_path.exists()
    with (
        h5py.File(tmp_path / "expected" / "result.h5", "r") as expected_file,
        h5py.File(output_path, "r") as output_file,
    ):
        expected_data = expected_file["result"][...]
        output_data = output_file["result"][...]
        np.testing.assert_array_equal(output_data, expected_data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eager = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=0)
        np.testing.assert_array_equal(output_data, eager.astype(np.uint16))


def _record_temp_dirs(monkeypatch):
    created = []
    real_mkdtemp = streaming_module.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(Path(path))
        return path

    monkeypatch.setattr(streaming_module.tempfile, "mkdtemp", recording_mkdtemp)
    return created


def _post_minsize_lazy_fixture(shape=(3, 8, 8), seed=51, layout="ZYX"):
    rng = np.random.default_rng(seed)
    boundary = rng.random(shape).astype(np.float32)
    if layout == "YX":
        superpixels = _block_labels_2d(shape)
    else:
        superpixels = _block_labels_3d(shape)
    chunks = tuple(1 for _ in shape[:-2]) + tuple(shape[-2:])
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
    return (
        boundary,
        superpixels,
        boundary_image,
        boundary_source,
        superpixel_image,
        superpixel_source,
    )


def test_post_minsize_task_parity_uint32_metadata_and_cleanup():
    (
        boundary,
        superpixels,
        boundary_image,
        boundary_source,
        superpixel_image,
        superpixel_source,
    ) = _post_minsize_lazy_fixture(shape=(3, 8, 8), seed=52)
    before_staging = _staging_files()
    with streaming_mode(True):
        result = clustering_segmentation_task(
            image=boundary_image,
            over_segmentation=superpixel_image,
            mode="gasp",
            beta=0.5,
            post_min_size=8,
        )
    assert result.is_lazy
    assert result.dtype == np.dtype("uint32")
    assert result.shape == (3, 8, 8)
    assert result.name == "boundary_gasp"
    assert result.semantic_type == SemanticType.SEGMENTATION
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(result.lazy_data)
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=8)
    assert computed.dtype == np.uint32
    np.testing.assert_array_equal(computed, expected)
    assert not np.any(computed == 0)
    _assert_bounded_plane_requests(boundary_source, (3, 8, 8), max_request_volume=64)
    _assert_bounded_plane_requests(superpixel_source, (3, 8, 8), max_request_volume=64)
    result.release_runtime_resources()
    assert _staging_files() == before_staging


def test_post_minsize_structural_fixed_xy_plane_while_z_grows():
    rng = np.random.default_rng(53)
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
        chunks = (1, 8, 8)
        boundary_image, boundary_source = _make_lazy_image(
            boundary, "ZYX", name=f"boundary_p{z_count}", chunks=chunks
        )
        superpixel_image, superpixel_source = _make_lazy_image(
            superpixels,
            "ZYX",
            name=f"superpixels_p{z_count}",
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
                post_min_size=8,
            )
        assert result.lazy_data.dtype == np.uint32
        assert all(chunk == 1 for chunk in result.lazy_data.chunks[0])
        sink = _CountingSink()
        da.store(result.lazy_data, sink, lock=False)
        assert sink.total_voxels == int(np.prod(shape))
        assert sink.max_chunk_voxels == int(np.prod(yx_shape))
        _assert_bounded_plane_requests(
            boundary_source, shape, max_request_volume=64, max_z_extent=1
        )
        _assert_bounded_plane_requests(
            superpixel_source, shape, max_request_volume=64, max_z_extent=1
        )
        max_request_volumes[z_count] = max(
            _request_volume(region) for region in boundary_source.requests
        )
        result.release_runtime_resources()
        assert _staging_files() == before_staging

    assert max_request_volumes[2] == max_request_volumes[6] == 64


def _fallback_fixture(z_count=8):
    shape = (z_count, 8, 8)
    z, y, x = np.indices(shape)
    superpixels = (z * 2 + (x >= 3)).astype(np.uint32)
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[:, :, 2] = 1.0
    return boundary, superpixels


def _fallback_budget(boundary, superpixels, plane_shape=(8, 8)):
    features = accumulate_streaming_gasp_rag(boundary, superpixels, collect_bboxes=True)
    return (
        gasp_graph_working_set(
            features.node_range,
            len(features.uv),
            collect_bboxes=True,
            plane_shape=plane_shape,
        ).total_bytes
        + 100
    )


def test_post_minsize_component_bbox_exceeded_uses_checkerboard_slabs(monkeypatch):
    boundary, superpixels = _fallback_fixture(z_count=8)
    budget = _fallback_budget(boundary, superpixels)
    assert gasp_component_working_set((8, 8, 3), halo=1).total_bytes > budget
    monkeypatch.setenv(BUDGET_ENV_VAR, str(budget))
    before_staging = _staging_files()

    def forbid_local(*args, **kwargs):
        raise AssertionError("component fill should use checkerboard slabs")

    monkeypatch.setattr(gasp_streaming_module, "_fill_component_local", forbid_local)
    watershed_shapes = []
    real_watershed = gasp_streaming_module.bic.segmentation.watershed

    def spy_watershed(height, markers):
        watershed_shapes.append(tuple(np.asarray(height).shape))
        return real_watershed(height, markers)

    monkeypatch.setattr(
        gasp_streaming_module.bic.segmentation, "watershed", spy_watershed
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=200,
                streaming_enabled=True,
            )
        )
        expected = gasp(boundary, superpixels=superpixels, beta=0.5, post_minsize=200)
    np.testing.assert_array_equal(computed, expected)
    assert not np.any(computed == 0)
    assert len(watershed_shapes) >= 2
    assert all(shape[1:] == (8, 8) for shape in watershed_shapes)
    assert _staging_files() == before_staging


def test_post_minsize_checkerboard_bounded_retries_refuse_and_cleanup(monkeypatch):
    boundary, superpixels = _fallback_fixture(z_count=8)
    budget = _fallback_budget(boundary, superpixels)
    monkeypatch.setenv(BUDGET_ENV_VAR, str(budget))
    before_staging = _staging_files()
    monkeypatch.setattr(
        gasp_streaming_module,
        "_fill_component_local",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("component fill should use checkerboard slabs")
        ),
    )

    def stalled_watershed(_height, markers):
        # No component pixel is flooded: the bounded checkerboard fill must
        # detect the lack of progress and refuse instead of looping forever.
        return np.array(markers, dtype=np.uint32, copy=True)

    monkeypatch.setattr(
        gasp_streaming_module.bic.segmentation,
        "watershed",
        stalled_watershed,
    )
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=200,
                streaming_enabled=True,
            )
        )
    assert "checkerboard" in exc_info.value.reason
    assert (
        "no progress" in exc_info.value.reason or "zero pixel" in exc_info.value.reason
    )
    assert _staging_files() == before_staging


def test_post_minsize_component_bbox_refusal_before_fill_reads(monkeypatch):
    boundary, superpixels = _fallback_fixture(z_count=8)
    budget = _fallback_budget(boundary, superpixels)
    monkeypatch.setenv(BUDGET_ENV_VAR, str(budget))
    monkeypatch.setattr(
        gasp_streaming_module, "_GASP_COMPONENT_FILL_BYTES_PER_VOXEL", 10**6
    )

    def forbid_read(*args, **kwargs):
        raise AssertionError("component fill must not read after bbox refusal")

    monkeypatch.setattr(gasp_streaming_module, "_read_height_roi", forbid_read)
    before_staging = _staging_files()
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=200,
                streaming_enabled=True,
            )
        )
    assert "component" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert _staging_files() == before_staging


def _multi_seed_cross_slab_fixture():
    shape = (8, 8, 8)
    superpixels = np.zeros(shape, dtype=np.uint32)
    superpixels[:, :, 0:2] = 1
    superpixels[:, :, 2:3] = 2
    superpixels[:, :, 3:8] = 3
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[:, :, 1] = 1.0
    boundary[:, :, 2] = 1.0
    return boundary, superpixels


def _two_dimensional_fallback_fixture():
    shape = (16, 16)
    superpixels = np.zeros(shape, dtype=np.uint32)
    superpixels[:, 0:5] = 1
    superpixels[:, 5:6] = 2
    superpixels[:, 6:16] = 3
    boundary = np.zeros(shape, dtype=np.float32)
    boundary[:, 4] = 1.0
    boundary[:, 5] = 1.0
    return boundary, superpixels


def _multi_round_slab_fixture(z_count=100, side=16):
    """Middle full planes of small removed clusters between two outer seed planes."""
    shape = (z_count, side, side)
    superpixels = np.zeros(shape, dtype=np.uint32)
    middle_labels = (np.arange(side * side, dtype=np.uint32) + 1).reshape(side, side)
    for z_index in range(1, z_count - 1):
        superpixels[z_index] = middle_labels
    superpixels[0, :, : side // 2] = side * side + 1
    superpixels[0, :, side // 2 :] = side * side + 2
    superpixels[-1, :, : side // 2] = side * side + 3
    superpixels[-1, :, side // 2 :] = side * side + 4
    boundary = np.zeros(shape, dtype=np.float32)
    for z_index in range(z_count):
        plane = superpixels[z_index]
        boundary[z_index, :, :-1] = np.maximum(
            boundary[z_index, :, :-1],
            (plane[:, :-1] != plane[:, 1:]).astype(np.float32),
        )
        boundary[z_index, :-1, :] = np.maximum(
            boundary[z_index, :-1, :],
            (plane[:-1, :] != plane[1:, :]).astype(np.float32),
        )
    boundary[0] = np.where(superpixels[0] != superpixels[1], 1.0, boundary[0]).astype(
        np.float32
    )
    boundary[-2] = np.where(
        superpixels[-2] != superpixels[-1], 1.0, boundary[-2]
    ).astype(np.float32)
    return boundary, superpixels


def _eager_before_post_minsize(boundary, superpixels, beta):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gasp(boundary, superpixels=superpixels, beta=beta, post_minsize=0)


def _assert_fallback_invariants(before, streamed, repeated, *, post_minsize):
    ids, counts = np.unique(before, return_counts=True)
    surviving = ids[(counts >= post_minsize) & (ids != 0)]
    assert surviving.size >= 2
    surviving_mask = np.isin(before, surviving)
    assert streamed.dtype == np.uint32
    assert not np.any(streamed == 0)
    np.testing.assert_array_equal(streamed[surviving_mask], before[surviving_mask])
    assert np.all(np.isin(streamed[~surviving_mask], surviving))
    np.testing.assert_array_equal(streamed, repeated)


def _forbid_local_component_fill(monkeypatch):
    monkeypatch.setattr(
        gasp_streaming_module,
        "_fill_component_local",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("component fill should use checkerboard fallback")
        ),
    )


def test_post_minsize_checkerboard_multiseed_cross_slab_fallback_invariants(
    monkeypatch,
):
    boundary, superpixels = _multi_seed_cross_slab_fixture()
    budget = _fallback_budget(boundary, superpixels)
    assert gasp_component_working_set((8, 8, 1), halo=1).total_bytes > budget
    monkeypatch.setenv(BUDGET_ENV_VAR, str(budget))
    _forbid_local_component_fill(monkeypatch)
    before = _eager_before_post_minsize(boundary, superpixels, beta=0.5)

    tile_counts = []
    real_tiles = gasp_streaming_module._checkerboard_tiles_3d

    def recording_tiles(*args, **kwargs):
        tiles = real_tiles(*args, **kwargs)
        tile_counts.append(len(tiles))
        return tiles

    monkeypatch.setattr(
        gasp_streaming_module, "_checkerboard_tiles_3d", recording_tiles
    )
    watershed_shapes = []
    real_watershed = gasp_streaming_module.bic.segmentation.watershed

    def spy_watershed(height, markers):
        watershed_shapes.append(tuple(np.asarray(height).shape))
        return real_watershed(height, markers)

    monkeypatch.setattr(
        gasp_streaming_module.bic.segmentation, "watershed", spy_watershed
    )
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=100,
                streaming_enabled=True,
            )
        )
        second = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=100,
                streaming_enabled=True,
            )
        )
    assert _staging_files() == before_staging
    _assert_fallback_invariants(before, first, second, post_minsize=100)
    assert len(tile_counts) == 2
    assert all(count > 1 for count in tile_counts)
    assert len(watershed_shapes) >= sum(tile_counts)
    assert all(len(shape) == 3 for shape in watershed_shapes)
    assert all(shape[1:] == (8, 8) for shape in watershed_shapes)
    # The cross-slab component is flooded per slab, not as the full 8-plane box.
    assert max(shape[0] for shape in watershed_shapes) < 8


def test_post_minsize_checkerboard_2d_block_fallback_invariants(monkeypatch):
    boundary, superpixels = _two_dimensional_fallback_fixture()
    budget = _fallback_budget(boundary, superpixels, plane_shape=(16, 16))
    monkeypatch.setenv(BUDGET_ENV_VAR, str(budget))
    monkeypatch.setattr(
        gasp_streaming_module, "_GASP_COMPONENT_FILL_BYTES_PER_VOXEL", 2048
    )
    assert gasp_component_working_set((16, 1), halo=1).total_bytes > budget
    _forbid_local_component_fill(monkeypatch)
    before = _eager_before_post_minsize(boundary, superpixels, beta=0.5)

    tile_counts = []
    real_tiles = gasp_streaming_module._checkerboard_tiles_2d

    def recording_tiles(*args, **kwargs):
        tiles = real_tiles(*args, **kwargs)
        tile_counts.append(len(tiles))
        return tiles

    monkeypatch.setattr(
        gasp_streaming_module, "_checkerboard_tiles_2d", recording_tiles
    )
    watershed_shapes = []
    real_watershed = gasp_streaming_module.bic.segmentation.watershed

    def spy_watershed(height, markers):
        watershed_shapes.append(tuple(np.asarray(height).shape))
        return real_watershed(height, markers)

    monkeypatch.setattr(
        gasp_streaming_module.bic.segmentation, "watershed", spy_watershed
    )
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=40,
                streaming_enabled=True,
            )
        )
        second = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=40,
                streaming_enabled=True,
            )
        )
    assert _staging_files() == before_staging
    _assert_fallback_invariants(before, first, second, post_minsize=40)
    assert len(tile_counts) == 2
    assert all(count > 1 for count in tile_counts)
    assert len(watershed_shapes) >= sum(tile_counts)
    assert all(len(shape) == 2 for shape in watershed_shapes)
    assert max(max(shape) for shape in watershed_shapes) < 16


def test_post_minsize_checkerboard_multiround_3d_slab_convergence(monkeypatch):
    boundary, superpixels = _multi_round_slab_fixture()
    budget = _fallback_budget(boundary, superpixels, plane_shape=(16, 16))
    monkeypatch.setenv(BUDGET_ENV_VAR, str(budget))
    assert gasp_component_working_set((98, 16, 16), halo=1).total_bytes > budget
    _forbid_local_component_fill(monkeypatch)
    before = _eager_before_post_minsize(boundary, superpixels, beta=0.5)

    tile_counts = []
    real_tiles = gasp_streaming_module._checkerboard_tiles_3d

    def recording_tiles(*args, **kwargs):
        tiles = real_tiles(*args, **kwargs)
        tile_counts.append(len(tiles))
        return tiles

    monkeypatch.setattr(
        gasp_streaming_module, "_checkerboard_tiles_3d", recording_tiles
    )
    watershed_shapes = []
    real_watershed = gasp_streaming_module.bic.segmentation.watershed

    def spy_watershed(height, markers):
        watershed_shapes.append(tuple(np.asarray(height).shape))
        return real_watershed(height, markers)

    monkeypatch.setattr(
        gasp_streaming_module.bic.segmentation, "watershed", spy_watershed
    )
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=110,
                streaming_enabled=True,
            )
        )
        second = np.asarray(
            streaming_gasp(
                boundary,
                superpixels,
                beta=0.5,
                post_minsize=110,
                streaming_enabled=True,
            )
        )
    assert _staging_files() == before_staging
    _assert_fallback_invariants(before, first, second, post_minsize=110)
    assert len(tile_counts) == 2
    assert all(count > 1 for count in tile_counts)
    # Interior slabs cannot flood until neighboring parity slabs have
    # converged, so more than one bounded checkerboard retry pass is required.
    assert len(watershed_shapes) > sum(tile_counts)
    assert len(watershed_shapes) <= sum(count * (count + 1) for count in tile_counts)
    assert all(len(shape) == 3 for shape in watershed_shapes)


def test_clustering_streaming_capability_accepts_post_minsize_metadata_only(
    monkeypatch,
):
    (
        _boundary,
        _superpixels,
        boundary_image,
        boundary_source,
        superpixel_image,
        superpixel_source,
    ) = _post_minsize_lazy_fixture(shape=(2, 4, 4), seed=54)
    kwargs = {
        "image": boundary_image,
        "over_segmentation": superpixel_image,
        "mode": "gasp",
        "beta": 0.5,
        "post_min_size": 5,
    }
    working_set = gasp_streaming_module.check_clustering_segmentation_streaming(kwargs)
    expected_scratch = gasp_graph_working_set(
        1, 0, collect_bboxes=True, plane_shape=(4, 4)
    ).total_bytes
    assert working_set.task_scratch == expected_scratch
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0

    monkeypatch.setenv(BUDGET_ENV_VAR, str(working_set.total_bytes - 1))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            clustering_segmentation_task(**kwargs)
    assert "host memory budget" in exc_info.value.reason
    assert boundary_source.request_count == 0
    assert superpixel_source.request_count == 0


def _aio_lazy_fixture(shape=(3, 8, 8), layout="ZYX", seed=55, t_spacing=None):
    rng = np.random.default_rng(seed)
    data = (rng.random(shape) * 0.8 + 0.1).astype(np.float32)
    chunks = tuple(1 for _ in shape[:-2]) + tuple(shape[-2:])
    image, source = _make_lazy_image(
        data,
        layout,
        name="boundary",
        chunks=chunks,
        t_spacing=t_spacing,
    )
    return data, image, source


def _eager_aio(data, layout, **kwargs):
    image = _eager_image(data, layout, name="boundary")
    with streaming_mode(False):
        return aio_watershed_task(image=image, nuclei=None, **kwargs).get_data()


@pytest.mark.slow
@pytest.mark.parametrize(
    "shape,layout,min_size",
    [
        ((10, 10), "YX", 2),
        ((3, 8, 8), "ZYX", 1),
        ((4, 8, 8), "ZYX", 2),
    ],
)
def test_streaming_aio_watershed_gasp_matches_eager_and_sequential(
    shape, layout, min_size
):
    data, image, source = _aio_lazy_fixture(shape=shape, layout=layout, seed=56)
    stacked = layout == "ZYX"
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with streaming_mode(True):
            composite = aio_watershed_task(
                image=image,
                nuclei=None,
                stacked=stacked,
                blockwise=False,
                min_size=min_size,
                beta=0.5,
                mode="gasp",
            )
            assert composite.is_lazy
            assert composite.dtype == np.dtype("uint32")
            assert composite.shape == shape
            assert composite.name == "boundary_gasp"
            assert composite.semantic_type == SemanticType.SEGMENTATION
            assert source.request_count == 0
            sequence_watershed = dt_watershed_task(
                image=image,
                stacked=stacked,
                blockwise=False,
                min_size=min_size,
            )
            sequence = clustering_segmentation_task(
                image=image,
                over_segmentation=sequence_watershed,
                mode="gasp",
                beta=0.5,
                post_min_size=min_size,
            )
            computed = np.asarray(composite.lazy_data)
            computed_sequence = np.asarray(sequence.lazy_data)
            expected = _eager_aio(
                data,
                layout,
                stacked=stacked,
                blockwise=False,
                min_size=min_size,
                beta=0.5,
                mode="gasp",
            )
    np.testing.assert_array_equal(computed, expected)
    np.testing.assert_array_equal(computed, computed_sequence)
    assert not np.any(computed == 0)
    max_volume = int(np.prod(shape[-2:]))
    _assert_bounded_plane_requests(source, shape, max_request_volume=max_volume)
    composite.release_runtime_resources()
    sequence.release_runtime_resources()
    sequence_watershed.release_runtime_resources()
    assert _staging_files() == before_staging


def test_streaming_aio_watershed_gasp_store_cleanup_success_and_failure(
    monkeypatch,
):
    data, image, source = _aio_lazy_fixture(seed=57)
    created_dirs = _record_temp_dirs(monkeypatch)
    before_staging = _staging_files()
    with streaming_mode(True):
        result = aio_watershed_task(
            image=image,
            nuclei=None,
            stacked=True,
            blockwise=False,
            min_size=1,
            beta=0.5,
            mode="gasp",
        )
    assert source.request_count == 0
    assert created_dirs == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed = np.asarray(result.lazy_data)
    assert created_dirs
    assert all(not path.exists() for path in created_dirs)
    assert _staging_files() == before_staging
    result.release_runtime_resources()

    # Failure while producing the watershed plane stream into the
    # task-private store must delete the store and leave no GASP staging behind.
    created_dirs.clear()
    original_compute = streaming_module._StackedWatershedState._compute_plane
    calls = {"count": 0}

    def fail_second_plane(self, index):
        calls["count"] += 1
        if index == 1:
            raise RuntimeError("injected watershed store failure")
        return original_compute(self, index)

    monkeypatch.setattr(
        streaming_module._StackedWatershedState,
        "_compute_plane",
        fail_second_plane,
    )
    with streaming_mode(True):
        failing = aio_watershed_task(
            image=image,
            nuclei=None,
            stacked=True,
            blockwise=False,
            min_size=1,
            beta=0.5,
            mode="gasp",
        )
    with pytest.raises(RuntimeError, match="injected watershed store failure"):
        np.asarray(failing.lazy_data)
    assert calls["count"] == 2
    assert created_dirs
    assert all(not path.exists() for path in created_dirs)
    assert _staging_files() == before_staging
    assert failing.runtime_resources[0].is_aborted
    failing.release_runtime_resources()

    # Failure during the GASP projection/fill stage must delete the complete
    # task-private store and the unpublished GASP staging file.
    created_dirs.clear()
    monkeypatch.setattr(
        streaming_module._StackedWatershedState,
        "_compute_plane",
        original_compute,
    )
    monkeypatch.setattr(
        gasp_streaming_module,
        "_write_projection_staging",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("injected GASP projection failure")
        ),
    )
    with streaming_mode(True):
        failing_gasp = aio_watershed_task(
            image=image,
            nuclei=None,
            stacked=True,
            blockwise=False,
            min_size=1,
            beta=0.5,
            mode="gasp",
        )
    with pytest.raises(RuntimeError, match="injected GASP projection failure"):
        np.asarray(failing_gasp.lazy_data)
    assert created_dirs
    assert all(not path.exists() for path in created_dirs)
    assert _staging_files() == before_staging
    assert failing_gasp.runtime_resources[0].is_aborted
    failing_gasp.release_runtime_resources()
    del data


def test_streaming_aio_watershed_gasp_incremental_bounded_superpixel_store(
    monkeypatch,
):
    data, image, source = _aio_lazy_fixture(shape=(4, 8, 8), seed=58)
    plane_bytes = 8 * 8 * np.dtype(np.uint64).itemsize
    recorded = []
    real_write = streaming_module._StagedPlaneStore.write_plane

    def recording_write(self, index, labels):
        real_write(self, index, labels)
        directory = self.directory
        files = sorted(directory.glob("*.bin"))
        recorded.append(
            (
                directory,
                self.written_planes,
                len(files),
                sum(path.stat().st_size for path in files),
            )
        )

    monkeypatch.setattr(
        streaming_module._StagedPlaneStore, "write_plane", recording_write
    )
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with streaming_mode(True):
            result = aio_watershed_task(
                image=image,
                nuclei=None,
                stacked=True,
                blockwise=False,
                min_size=1,
                beta=0.5,
                mode="gasp",
            )
            computed = np.asarray(result.lazy_data)
    assert computed.shape == (4, 8, 8)
    assert recorded
    directories = {path for path, _written, _count, _bytes in recorded}
    assert directories
    for _path, written, file_count, total_bytes in recorded:
        assert file_count == written
        assert total_bytes == written * plane_bytes
    # Every staged store grew one plane at a time (no upfront full-volume
    # allocation), reaching every intermediate plane count.
    for directory in directories:
        counts = {
            count for path, _written, count, _bytes in recorded if path == directory
        }
        assert {1, 2, 3, 4}.issubset(counts)
    assert all(not path.exists() for path in directories)
    assert _staging_files() == before_staging
    result.release_runtime_resources()
    del data


def test_streaming_aio_watershed_gasp_timeseries_independent_and_cleanup(
    monkeypatch,
):
    shape = (2, 2, 8, 8)
    rng = np.random.default_rng(59)
    data = (rng.random(shape) * 0.8 + 0.1).astype(np.float32)
    chunks = (1, 1, 8, 8)
    image, source = _make_lazy_image(
        data,
        "TZYX",
        name="boundary_t",
        chunks=chunks,
        t_spacing=2.0,
    )
    created_dirs = _record_temp_dirs(monkeypatch)
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with streaming_mode(True):
            result = aio_watershed_task(
                image=image,
                nuclei=None,
                stacked=True,
                blockwise=False,
                min_size=1,
                beta=0.5,
                mode="gasp",
            )
            assert result.is_lazy
            assert result.is_timeseries
            assert result.image_layout == ImageLayout.TZYX
            assert result.shape == shape
            assert result.properties.t_spacing == 2.0
            assert result.name == "boundary_t_gasp"
            assert source.request_count == 0
            computed = np.asarray(result.lazy_data)
    expected = np.stack(
        [
            _eager_aio(
                data[t],
                "ZYX",
                stacked=True,
                blockwise=False,
                min_size=1,
                beta=0.5,
                mode="gasp",
            )
            for t in range(shape[0])
        ]
    )
    np.testing.assert_array_equal(computed, expected)
    assert not np.any(computed == 0)
    _assert_bounded_plane_requests(source, shape, max_request_volume=64)
    assert created_dirs
    assert all(not path.exists() for path in created_dirs)
    assert _staging_files() == before_staging
    result.release_runtime_resources()


def test_streaming_aio_watershed_gasp_timeseries_repeated_read_prior_release(
    monkeypatch,
):
    shape = (2, 2, 4, 4)
    data, image, source = _aio_lazy_fixture(
        shape=shape, layout="TZYX", seed=63, t_spacing=2.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = np.stack(
            [
                _eager_aio(
                    data[t],
                    "ZYX",
                    stacked=True,
                    blockwise=False,
                    min_size=1,
                    beta=0.5,
                    mode="gasp",
                )
                for t in range(shape[0])
            ]
        )

    created_dirs = _record_temp_dirs(monkeypatch)
    events, _live, max_live = _record_staging_lifecycle(monkeypatch)
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with streaming_mode(True):
            result = aio_watershed_task(
                image=image,
                nuclei=None,
                stacked=True,
                blockwise=False,
                min_size=1,
                beta=0.5,
                mode="gasp",
            )
    states = [
        resource
        for resource in result.runtime_resources
        if hasattr(resource, "has_active_staging")
    ]
    assert len(states) == 2
    state_t0, state_t1 = states

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result.lazy_data[0, 0].compute(scheduler="single-threaded")
        assert state_t0.has_active_staging()
        assert len(_staging_files() - before_staging) == 1
        t0_path = next(iter(_staging_files() - before_staging))
        computed_t0 = result.lazy_data[0].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed_t0, expected[0])
    assert state_t0.has_active_staging()
    assert events == [("create", t0_path)]
    # The task-private superpixel store is still deleted after the solve.
    assert created_dirs
    assert all(not path.exists() for path in created_dirs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        computed_t1 = result.lazy_data[1].compute(scheduler="single-threaded")
    np.testing.assert_array_equal(computed_t1, expected[1])
    assert max_live[0] == 1
    assert state_t0.is_exhausted
    assert not state_t0.is_released
    assert not state_t0.is_aborted
    assert not state_t0.has_active_staging()
    assert not os.path.exists(t0_path)
    assert not state_t1.has_active_staging()
    assert _staging_files() == before_staging
    assert all(not path.exists() for path in created_dirs)
    creates = [
        (index, path) for index, (kind, path) in enumerate(events) if kind == "create"
    ]
    assert len(creates) == 2
    assert creates[0] == (0, t0_path)
    assert events.index(("unlink", t0_path)) < creates[1][0]

    with pytest.raises(StreamingUnsupportedError, match="already consumed"):
        state_t0.read_plane(0)
    # The composite superpixel store was released after T0's solve, so a
    # later separate compute of exhausted T0 refuses before any new reads.
    reads_before_refusal = source.request_count
    dirs_before_refusal = list(created_dirs)
    with pytest.raises(StreamingUnsupportedError, match="exhausted"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result.lazy_data[0].compute(scheduler="single-threaded")
    assert source.request_count == reads_before_refusal
    assert created_dirs == dirs_before_refusal
    assert _staging_files() == before_staging
    result.release_runtime_resources()
    assert _staging_files() == before_staging

    def produce_and_drop():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with streaming_mode(True):
                dropped = aio_watershed_task(
                    image=image,
                    nuclei=None,
                    stacked=True,
                    blockwise=False,
                    min_size=1,
                    beta=0.5,
                    mode="gasp",
                )
        dropped_states = [
            resource
            for resource in dropped.runtime_resources
            if hasattr(resource, "has_active_staging")
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dropped.lazy_data[0, 0].compute(scheduler="single-threaded")
            dropped.lazy_data[0].compute(scheduler="single-threaded")
            assert dropped_states[0].has_active_staging()
            dropped.lazy_data[1, 0].compute(scheduler="single-threaded")
        assert dropped_states[0].is_exhausted
        assert not dropped_states[0].has_active_staging()
        assert dropped_states[1].has_active_staging()
        assert len(_staging_files() - before_staging) == 1
        assert all(not path.exists() for path in created_dirs)

    produce_and_drop()
    gc.collect()
    gc.collect()
    assert max_live[0] == 1
    assert _staging_files() == before_staging
    del data


def test_streaming_aio_watershed_capability_and_refusals_before_reads(
    monkeypatch,
):
    data, image, source = _aio_lazy_fixture(shape=(2, 4, 4), seed=60)
    before_staging = _staging_files()
    created_dirs = _record_temp_dirs(monkeypatch)
    good = {
        "image": image,
        "nuclei": None,
        "stacked": True,
        "blockwise": False,
        "min_size": 2,
        "beta": 0.5,
        "mode": "gasp",
    }
    cases = [
        ({**good, "mode": "multicut"}, "mode='gasp'"),
        ({**good, "blockwise": True}, "blockwise"),
        ({**good, "stacked": False}, "stacked"),
        ({**good, "beta": 1.5}, "beta"),
        ({**good, "pixel_pitch": (1.0,)}, "pixel_pitch"),
    ]
    with streaming_mode(True):
        for kwargs, reason_fragment in cases:
            with pytest.raises(StreamingUnsupportedError) as exc_info:
                aio_watershed_task(**kwargs)
            assert reason_fragment in exc_info.value.reason
            assert exc_info.value.task_name == "aio_watershed_task"
    assert source.request_count == 0
    assert created_dirs == []
    assert _staging_files() == before_staging

    derived_image = image.derive_new(
        image.lazy_data * 2.0,
        name="derived_boundary",
    )
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="seekable materialized"):
            aio_watershed_task(**{**good, "image": derived_image})
    assert source.request_count == 0
    assert created_dirs == []

    working_set = check_aio_watershed_streaming(good)
    monkeypatch.setenv(BUDGET_ENV_VAR, str(working_set.total_bytes - 1))
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as wrapper_exc:
            aio_watershed_task(**good)
        assert "host memory budget" in wrapper_exc.value.reason
        assert wrapper_exc.value.task_name == "aio_watershed_task"
        registered = workflow_handler.func_registry.get_func("aio_watershed_task")
        with pytest.raises(StreamingUnsupportedError) as headless_exc:
            registered(**good)
        assert headless_exc.value.task_name == "aio_watershed_task"
    assert source.request_count == 0
    assert created_dirs == []
    assert _staging_files() == before_staging
    del data


def test_streaming_aio_cancellation_cleans_private_store_and_gasp_staging(
    monkeypatch,
):
    data, image, source = _aio_lazy_fixture(shape=(3, 8, 8), seed=61)
    created_dirs = _record_temp_dirs(monkeypatch)
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with streaming_mode(True):
            result = aio_watershed_task(
                image=image,
                nuclei=None,
                stacked=True,
                blockwise=False,
                min_size=1,
                beta=0.5,
                mode="gasp",
            )
    result.lazy_data[0].compute(scheduler="single-threaded")
    # The task-private superpixel store is deleted as soon as the solve
    # completes; only the bounded output GASP staging remains for the result.
    assert created_dirs
    assert all(not path.exists() for path in created_dirs)
    assert len(_staging_files() - before_staging) == 1
    result.cancel_runtime_resources()
    assert _staging_files() == before_staging
    with pytest.raises(StreamingUnsupportedError, match="cancelled"):
        result.lazy_data[1].compute(scheduler="single-threaded")
    assert source.request_count > 0
    del data


def test_streaming_aio_bounded_export_repeated_plane_chunks(tmp_path):
    data, image, source = _aio_lazy_fixture(shape=(3, 8, 8), seed=62)
    before_staging = _staging_files()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with streaming_mode(True):
            result = aio_watershed_task(
                image=image,
                nuclei=None,
                stacked=True,
                blockwise=False,
                min_size=1,
                beta=0.5,
                mode="gasp",
            )
            export_image_task(
                image=result,
                export_directory=tmp_path / "exported",
                name_pattern="result",
                key="result",
                scale_to_origin=False,
                export_format="h5",
                data_type="uint32",
            )
    with h5py.File(tmp_path / "exported" / "result.h5", "r") as output_file:
        exported = output_file["result"][...]
    expected = _eager_aio(
        data,
        "ZYX",
        stacked=True,
        blockwise=False,
        min_size=1,
        beta=0.5,
        mode="gasp",
    )
    np.testing.assert_array_equal(exported, expected)
    assert exported.dtype == np.uint32
    assert not np.any(exported == 0)
    # Sub-plane export chunks requested staged planes repeatedly, so the
    # seekable staging file stays alive until the result releases it.
    assert len(_staging_files() - before_staging) == 1
    _assert_bounded_plane_requests(source, (3, 8, 8), max_request_volume=64)
    result.release_runtime_resources()
    assert _staging_files() == before_staging
