"""Ticket 36: narrow napari scrolling test for a streaming result image.

The result is produced outside napari by the streaming task/import chain and
published through PanSeg's guarded publishing path.  Stepping the Z axis reads
only the requested plane (both from the staged watershed result and its
source), and a denied over-budget view reads zero pixels.
"""

from __future__ import annotations

import gc

import h5py
import numpy as np
import pytest

import panseg.functionals.segmentation.streaming as watershed_streaming_module
import panseg.io.h5 as h5_module
from panseg.core.streaming import streaming_mode
from panseg.tasks.io_tasks import import_image_task
from panseg.tasks.segmentation_tasks import dt_watershed_task
from panseg.tasks.workflow_handler import workflow_handler
from panseg.viewer_napari.streaming_display import (
    blocked_reason,
    display_guard,
    is_view_blocked,
    prepare_guarded_layer,
)


@pytest.fixture(autouse=True)
def _clean_workflow_and_cache():
    from napari.utils._dask_utils import _DASK_CACHE

    before = int(_DASK_CACHE.cache.available_bytes)
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    _DASK_CACHE.cache.resize(before)


def test_scrolling_streaming_reference_result_reads_only_requested_plane(
    make_napari_viewer, tmp_path, monkeypatch, low_budget
):
    shape = (5, 8, 10)
    rng = np.random.default_rng(3636)
    data = (rng.random(shape) * 0.8 + 0.1).astype(np.float32)
    input_path = tmp_path / "reference_input.h5"
    with h5py.File(input_path, "w") as h5_file:
        dataset = h5_file.create_dataset(
            "raw", data=data, chunks=(1, shape[-2], shape[-1])
        )
        dataset.attrs["axis_order"] = "ZYX"
        dataset.attrs["element_size_um"] = (1.0, 1.0, 1.0)

    read_calls = []
    original_read = h5_module.read_h5_region

    def spy_read(path, key, selection):
        read_calls.append((path, key, selection))
        return original_read(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy_read)
    staged_reads = []
    original_staged_read = watershed_streaming_module._StackedWatershedState.read_plane

    def spy_staged_read(self, plane_index):
        staged_reads.append(plane_index)
        return original_staged_read(self, plane_index)

    monkeypatch.setattr(
        watershed_streaming_module._StackedWatershedState,
        "read_plane",
        spy_staged_read,
    )

    # Generate a lazy streaming result outside napari; no workflow runs in
    # napari itself.
    with streaming_mode(True):
        imported = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="reference_boundary",
            semantic_type="segmentation",
            stack_layout="ZYX",
        )
        result = dt_watershed_task(
            image=imported,
            stacked=True,
            min_size=2,
            pixel_pitch=(1.0, 2.0, 3.0),
            blockwise=False,
        )
    assert result.is_lazy
    assert read_calls == []
    assert staged_reads == []
    assert result.lazy_data.chunks[0] == (1,) * shape[0]

    budget = 12_000
    low_budget(budget)
    viewer = make_napari_viewer()
    # PanSeg's guarded publishing path: prepare the hidden layer with its
    # guard installed, add it hidden, position the viewer at Z=0, then show it.
    # (Using publish_guarded_layer directly would let napari reset the initial
    # view to the middle slice before the first slice request.)
    prepared = prepare_guarded_layer(result, initial_dims=viewer.dims)
    layer = prepared.layer
    guard = prepared.guard
    viewer.add_layer(layer)
    viewer.dims.point = (0.0, shape[1] / 2, shape[2] / 2)
    layer.visible = True
    assert display_guard(layer) is guard
    try:
        assert not is_view_blocked(layer)
        assert layer._slice.empty is False
        # Publishing shows the first admitted plane, reading only plane 0.
        assert staged_reads and set(staged_reads) == {0}
        assert read_calls
        assert {region[0].start for _path, _key, region in read_calls} == {0}
        assert all(
            region[0].stop - region[0].start == 1 for _path, _key, region in read_calls
        )

        for z_index in range(1, shape[0] - 1):
            read_calls.clear()
            staged_reads.clear()
            viewer.dims.point = (float(z_index), shape[1] / 2, shape[2] / 2)
            assert not is_view_blocked(layer)
            assert layer._slice.empty is False
            assert staged_reads
            assert set(staged_reads) == {z_index}
            assert read_calls
            for _path, _key, region in read_calls:
                assert region[0].start == z_index
                assert region[0].stop == z_index + 1
            assert all(
                region[1:] == (slice(0, shape[1]), slice(0, shape[2]))
                for _path, _key, region in read_calls
            )

        # Denied over-budget view reads zero source and zero staged pixels.
        read_calls.clear()
        staged_reads.clear()
        low_budget(10)
        viewer.dims.point = (float(shape[0] - 1), shape[1] / 2, shape[2] / 2)
        assert is_view_blocked(layer)
        reason = blocked_reason(layer)
        assert reason is not None
        assert "budget" in reason
        assert layer._slice.empty is True
        assert read_calls == []
        assert staged_reads == []

        # Restoring the budget recovers and reads only the requested plane.
        low_budget(budget)
        layer.set_view_slice()
        assert not is_view_blocked(layer)
        assert layer._slice.empty is False
        assert staged_reads
        assert set(staged_reads) == {shape[0] - 1}
        assert read_calls
        assert {region[0].start for _path, _key, region in read_calls} == {shape[0] - 1}
    finally:
        guard.retire()
        result.release_runtime_resources()
        imported.release_runtime_resources()
        gc.collect()
