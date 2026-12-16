"""Ticket 22: shared time selection and pre-read validation for time series.

Covers T-axis datasets (HDF5 and OME-Zarr) and explicitly grouped file
sequences with the same frame-selection rules, singleton squeezing, channel
sharing, known/unknown spacing, selected-member validation before pixel reads,
unselected member skipping, and headless flat-directory batch vs explicit
grouping replay.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

import panseg.core.image as image_module
import panseg.io.h5 as h5_module
import panseg.io.zarr_streaming as zarr_streaming
from panseg.core.image import (
    ImageLayout,
    PanSegImage,
    import_image,
    plan_streaming_import,
)
from panseg.core.streaming import StreamingUnsupportedError, streaming_mode
from panseg.headless.headless import run_headless_workflow
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.workflow_handler import workflow_handler
from tests.conftest import write_still_tiff
from tests.streaming.zarr_fixtures import write_ome_zarr_image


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


@pytest.fixture
def h5_read_spy(monkeypatch):
    calls = []
    original = h5_module.read_h5_region

    def spy(path, key, selection):
        calls.append((Path(path), key, selection))
        return original(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy)
    return calls


@pytest.fixture
def zarr_read_spy(monkeypatch):
    calls = []
    original = zarr_streaming.read_zarr_region

    def spy(path, array_path, selection):
        calls.append((Path(path), array_path, selection))
        return original(path, array_path, selection)

    monkeypatch.setattr(zarr_streaming, "read_zarr_region", spy)
    return calls


def _write_h5(
    path: Path,
    data,
    *,
    key: str = "raw",
    axis_order: str = "TZYX",
    voxel_size=(0.5, 0.25, 0.25),
    t_spacing: float | None = None,
    chunks=None,
) -> Path:
    data = np.asarray(data)
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset(key, data=data, chunks=chunks)
        dataset.attrs["axis_order"] = axis_order
        dataset.attrs["element_size_um"] = voxel_size
        if t_spacing is not None:
            dataset.attrs["t_spacing"] = t_spacing
            dataset.attrs["t_spacing_unit"] = "s"
    return path


def _t_slice(selection) -> slice:
    entry = selection[0]
    assert isinstance(entry, slice)
    return entry


def test_streaming_h5_t_dataset_selects_metadata_only_and_bounded_chunks(
    tmp_path, h5_read_spy
):
    data = np.arange(5 * 2 * 4 * 6, dtype=np.uint16).reshape(5, 2, 4, 6)
    path = _write_h5(
        tmp_path / "timeseries.h5",
        data,
        axis_order="TZYX",
        voxel_size=(0.5, 0.25, 0.125),
        t_spacing=2.5,
        chunks=(2, 1, 3, 3),
    )
    with streaming_mode(True):
        selected = import_image(
            path=path,
            key="raw",
            image_name="selected",
            semantic_type="segmentation",
            stack_layout="TZYX[1:4,:,:,:]",
        )
    assert isinstance(selected, PanSegImage)
    assert selected.is_lazy
    assert selected.image_layout == ImageLayout.TZYX
    assert selected.shape == (3, 2, 4, 6)
    assert selected.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    assert selected.properties.t_spacing == 2.5
    assert h5_read_spy == []

    # Storage chunks spanning extra frames are allowed, but chunks wholly
    # outside the selected T range must not be decoded.
    np.testing.assert_array_equal(selected.lazy_data.compute(), data[1:4])
    assert h5_read_spy
    for _path, _key, selection in h5_read_spy:
        t_entry = _t_slice(selection)
        start = t_entry.start or 0
        stop = t_entry.stop if t_entry.stop is not None else data.shape[0]
        assert start < 4 and stop <= 4
        assert start < 4 and stop > 1
        assert any(
            (entry.indices(extent)[1] - entry.indices(extent)[0]) < extent
            for entry, extent in zip(selection, data.shape)
        )


def test_streaming_h5_t_dataset_unknown_spacing_and_singleton_still(
    tmp_path, h5_read_spy
):
    data = np.arange(4 * 2 * 3 * 4, dtype=np.uint16).reshape(4, 2, 3, 4)
    path = _write_h5(
        tmp_path / "unknown_spacing.h5",
        data,
        axis_order="TZYX",
        t_spacing=None,
        chunks=(2, 1, 2, 2),
    )
    with streaming_mode(True):
        selected = import_image(
            path=path,
            key="raw",
            image_name="unknown",
            semantic_type="segmentation",
            stack_layout="TZYX[1:3,:,:,:]",
        )
        singleton = import_image(
            path=path,
            key="raw",
            image_name="singleton",
            semantic_type="segmentation",
            stack_layout="TZYX[1:2,:,:,:]",
        )
        integer_singleton = import_image(
            path=path,
            key="raw",
            image_name="integer",
            semantic_type="segmentation",
            stack_layout="TZYX[2,:,:,:]",
        )
    assert selected.properties.t_spacing is None
    assert selected.shape == (2, 2, 3, 4)
    assert isinstance(singleton, PanSegImage)
    assert singleton.image_layout == ImageLayout.ZYX
    assert singleton.shape == (2, 3, 4)
    assert singleton.properties.t_spacing is None
    assert isinstance(integer_singleton, PanSegImage)
    assert integer_singleton.image_layout == ImageLayout.ZYX
    assert integer_singleton.properties.t_spacing is None
    assert h5_read_spy == []
    np.testing.assert_array_equal(singleton.lazy_data.compute(), data[1])
    np.testing.assert_array_equal(integer_singleton.lazy_data.compute(), data[2])


def test_streaming_h5_channels_share_selected_timepoints(tmp_path, h5_read_spy):
    data = np.arange(5 * 3 * 4 * 3 * 4, dtype=np.uint16).reshape(5, 3, 4, 3, 4)
    path = _write_h5(
        tmp_path / "channels.h5",
        data,
        axis_order="TCZYX",
        t_spacing=4.0,
        chunks=(2, 1, 2, 2, 2),
    )
    with streaming_mode(True):
        images = import_image(
            path=path,
            key="raw",
            image_name="multi",
            semantic_type="segmentation",
            stack_layout="TCZYX[1:3,:,:,:,:]",
        )
    assert isinstance(images, list)
    assert len(images) == 3
    assert h5_read_spy == []
    for channel, image in enumerate(images):
        assert image.is_lazy
        assert image.image_layout == ImageLayout.TZYX
        assert image.shape == (2, 4, 3, 4)
        assert image.properties.t_spacing == 4.0
        np.testing.assert_array_equal(image.lazy_data.compute(), data[1:3, channel])


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_streaming_ome_zarr_t_dataset_selects_metadata_only_and_spacing(
    tmp_path, zarr_read_spy, version
):
    data = np.arange(5 * 2 * 4 * 6, dtype=np.uint16).reshape(5, 2, 4, 6)
    path = write_ome_zarr_image(
        tmp_path / f"selected-{version}.ome.zarr",
        data,
        layout="tzyx",
        version=version,
        pixel_size=[2.5, 0.5, 0.25, 0.125],
        unit=["second", "micrometer", "micrometer", "micrometer"],
        chunks=(2, 1, 2, 2),
        key="raw",
    )
    with streaming_mode(True):
        selected = import_image(
            path=path,
            key="raw",
            image_name="selected",
            semantic_type="segmentation",
            stack_layout="TZYX[1:3]",
        )
    assert isinstance(selected, PanSegImage)
    assert selected.is_lazy
    assert selected.shape == (2, 2, 4, 6)
    assert selected.properties.t_spacing == 2.5
    assert selected.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    assert zarr_read_spy == []
    np.testing.assert_array_equal(selected.lazy_data.compute(), data[1:3])
    assert zarr_read_spy
    for _path, array_path, selection in zarr_read_spy:
        assert array_path == "raw/s0"
        t_entry = _t_slice(selection)
        start = t_entry.start or 0
        stop = t_entry.stop if t_entry.stop is not None else data.shape[0]
        assert start < 3 and stop <= 4
    with streaming_mode(True):
        singleton = import_image(
            path=path,
            key="raw",
            image_name="single",
            semantic_type="segmentation",
            stack_layout="TZYX[2:3]",
        )
    assert isinstance(singleton, PanSegImage)
    assert singleton.image_layout == ImageLayout.ZYX
    assert singleton.shape == (2, 4, 6)
    assert singleton.properties.t_spacing is None


def test_streaming_grouped_h5_sequence_selection_skips_unselected_members(
    tmp_path, h5_read_spy
):
    bad = tmp_path / "a2.h5"
    bad.write_bytes(b"not an hdf5 file")
    first = _write_h5(
        tmp_path / "a1.h5",
        np.full((4, 5), 1, dtype=np.uint16),
        axis_order="YX",
    )
    third = _write_h5(
        tmp_path / "a3.h5",
        np.full((4, 5), 3, dtype=np.uint16),
        axis_order="YX",
    )
    fourth = _write_h5(
        tmp_path / "a4.h5",
        np.full((4, 5), 4, dtype=np.uint16),
        axis_order="YX",
    )

    with streaming_mode(True):
        working_sets = plan_streaming_import(
            [fourth, bad, first, third],
            key="raw",
            stack_layout="TYX[2:4,:,:]",
            task_name="import_image_task",
        )
        image = import_image(
            path=[fourth, bad, first, third],
            key="raw",
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout="TYX[2:4,:,:]",
        )
    assert working_sets
    assert isinstance(image, PanSegImage)
    assert image.is_lazy
    assert image.image_layout == ImageLayout.TYX
    assert image.shape == (2, 4, 5)
    assert image.properties.t_spacing is None
    assert h5_read_spy == []
    np.testing.assert_array_equal(
        image.lazy_data.compute(),
        np.stack(
            [np.full((4, 5), 3, dtype=np.uint16), np.full((4, 5), 4, dtype=np.uint16)]
        ),
    )
    assert {path.name for path, _key, _selection in h5_read_spy} == {"a3.h5", "a4.h5"}


def test_streaming_grouped_sequence_selection_skips_missing_unselected_member(
    tmp_path, h5_read_spy
):
    existing = _write_h5(
        tmp_path / "a1.h5",
        np.full((4, 6), 7, dtype=np.uint16),
        axis_order="YX",
    )
    missing = tmp_path / "a2.h5"  # never created or touched
    with streaming_mode(True):
        image = import_image(
            path=[missing, existing],
            key="raw",
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout="TYX[:1,:,:]",
        )
    assert isinstance(image, PanSegImage)
    assert image.image_layout == ImageLayout.YX
    assert image.shape == (4, 6)
    assert h5_read_spy == []
    np.testing.assert_array_equal(image.lazy_data.compute(), np.full((4, 6), 7))


def test_streaming_grouped_ome_zarr_sequence_selection_and_channels(
    tmp_path, zarr_read_spy
):
    good_paths = []
    channel_values = []
    for index, stem in enumerate(("a2", "a3")):
        data = np.stack(
            [
                np.full((4, 5), index + 1, dtype=np.uint16),
                np.full((4, 5), index + 101, dtype=np.uint16),
            ]
        )
        channel_values.append(data)
        good_paths.append(
            write_ome_zarr_image(
                tmp_path / f"{stem}.ome.zarr",
                data,
                layout="cyx",
                version="0.5",
                pixel_size=[0.5, 0.25, 0.25],
                unit=["micrometer", "micrometer", "micrometer"],
                chunks=(1, 2, 2),
                key="raw",
            )
        )
    stopped = write_ome_zarr_image(
        tmp_path / "a1.ome.zarr",
        np.zeros((2, 4, 5), dtype=np.uint16),
        layout="cyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(1, 2, 2),
        key="raw",
    )
    # a1 is unselected and its store is valid, while a2/a3 are the selected
    # natural-order members; only a2/a3 may be read.
    with streaming_mode(True):
        images = import_image(
            path=[good_paths[1], stopped, good_paths[0]],
            key="raw",
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout="TCYX[1:3,:,:,:]",
        )
    assert isinstance(images, list)
    assert len(images) == 2
    assert zarr_read_spy == []
    for channel, image in enumerate(images):
        assert image.is_lazy
        assert image.image_layout == ImageLayout.TYX
        assert image.shape == (2, 4, 5)
        assert image.properties.t_spacing is None
        np.testing.assert_array_equal(
            image.lazy_data.compute(),
            np.stack([values[channel] for values in channel_values], axis=0),
        )
    assert {path.name for path, _array, _selection in zarr_read_spy} == {
        "a2.ome.zarr",
        "a3.ome.zarr",
    }


def test_streaming_sequence_selection_singleton_still_and_channel_sharing(
    tmp_path, h5_read_spy
):
    paths = []
    expected = []
    for index, stem in enumerate(("a1", "a2", "a3")):
        data = np.zeros((2, 4, 6), dtype=np.uint16)
        data[0] = index + 1
        data[1] = index + 101
        expected.append(data)
        paths.append(
            _write_h5(
                tmp_path / f"{stem}.h5", data, axis_order="CYX", voxel_size=(1, 1, 1)
            )
        )
    with streaming_mode(True):
        selected_channels = import_image(
            path=paths,
            key="raw",
            image_name="multi",
            semantic_type="segmentation",
            stack_layout="TCYX[1:3,:,:,:]",
        )
        still_channels = import_image(
            path=paths,
            key="raw",
            image_name="single",
            semantic_type="segmentation",
            stack_layout="TCYX[2:3,:,:,:]",
        )
        integer_channels = import_image(
            path=paths,
            key="raw",
            image_name="integer",
            semantic_type="segmentation",
            stack_layout="TCYX[1,:,:,:]",
        )
    assert isinstance(selected_channels, list)
    assert isinstance(still_channels, list)
    assert isinstance(integer_channels, list)
    assert h5_read_spy == []
    for channel in range(2):
        selected = selected_channels[channel]
        assert selected.shape == (2, 4, 6)
        assert selected.image_layout == ImageLayout.TYX
        assert selected.properties.t_spacing is None
        np.testing.assert_array_equal(
            selected.lazy_data.compute(),
            np.stack([expected[1][channel], expected[2][channel]], axis=0),
        )
        still = still_channels[channel]
        assert still.shape == (4, 6)
        assert still.image_layout == ImageLayout.YX
        assert still.properties.t_spacing is None
        np.testing.assert_array_equal(still.lazy_data.compute(), expected[2][channel])
        integer = integer_channels[channel]
        assert integer.image_layout == ImageLayout.YX
        np.testing.assert_array_equal(integer.lazy_data.compute(), expected[1][channel])


@pytest.mark.parametrize(
    "case,stack_layout,second_data,second_layout,second_voxel,field_fragment",
    [
        (
            "shape",
            "TYX",
            np.zeros((3, 6), dtype=np.uint16),
            "YX",
            (0.5, 0.25, 0.25),
            "shape",
        ),
        (
            "channel count",
            "TCYX",
            np.zeros((3, 4, 6), dtype=np.uint16),
            "CYX",
            (0.5, 0.25, 0.25),
            "channel count",
        ),
        (
            "voxel_size",
            "TYX",
            np.zeros((4, 6), dtype=np.uint16),
            "YX",
            (1.0, 0.25, 0.25),
            "voxel_size",
        ),
        (
            "layout",
            "",
            np.zeros((4, 6), dtype=np.uint16),
            "XY",
            (0.5, 0.25, 0.25),
            "layout",
        ),
    ],
)
def test_streaming_sequence_selected_member_validation_before_reads(
    tmp_path,
    h5_read_spy,
    case,
    stack_layout,
    second_data,
    second_layout,
    second_voxel,
    field_fragment,
):
    if case == "channel count":
        first_data = np.zeros((2, 4, 6), dtype=np.uint16)
        first_axis_order = "CYX"
        second_axis_order = "CYX"
    else:
        first_data = np.zeros((4, 6), dtype=np.uint16)
        first_axis_order = "YX"
        second_axis_order = second_layout
    first = _write_h5(
        tmp_path / "a1.h5",
        first_data,
        axis_order=first_axis_order,
        voxel_size=(0.5, 0.25, 0.25),
    )
    second = _write_h5(
        tmp_path / "second_bad.h5",
        second_data,
        axis_order=second_axis_order,
        voxel_size=second_voxel,
    )
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image(
                path=[first, second],
                key="raw",
                image_name="sequence",
                semantic_type="segmentation",
                stack_layout=stack_layout,
            )
        assert exc_info.value.task_name == "import_image"
        assert "second_bad.h5" in exc_info.value.reason
        assert field_fragment in exc_info.value.reason
    assert h5_read_spy == []


def test_streaming_sequence_out_of_range_selection_pre_read(tmp_path, h5_read_spy):
    first = _write_h5(
        tmp_path / "a1.h5", np.zeros((4, 6), dtype=np.uint16), axis_order="YX"
    )
    second = tmp_path / "a2.h5"
    second.write_bytes(b"unreadable")
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            import_image(
                path=[first, second],
                key="raw",
                image_name="sequence",
                semantic_type="segmentation",
                stack_layout="TYX[5:6,:,:]",
            )
        assert exc_info.value.task_name == "import_image"
        assert "out of range" in exc_info.value.reason
        with pytest.raises(StreamingUnsupportedError):
            import_image_task(
                input_path=[first, second],
                key="raw",
                image_name="sequence",
                semantic_type="segmentation",
                stack_layout="TYX[1:1,:,:]",
            )
    assert h5_read_spy == []


@pytest.mark.parametrize(
    "stack_layout",
    [
        "TYX[0:4,:,:]",
        "TYX[3,:,:]",
        "TYX[:,:,0:7]",
        "TYX[1:1,:,:]",
    ],
)
def test_eager_single_dataset_invalid_slice_prevalidated_metadata_only(
    tmp_path, monkeypatch, stack_layout
):
    load_calls = []

    def spy_load(path, key=None):
        load_calls.append(path)
        raise AssertionError("pixel load must not be reached for invalid slices")

    monkeypatch.setattr(image_module, "smart_load_with_vs", spy_load)
    path = _write_h5(
        tmp_path / "series.h5",
        np.zeros((3, 4, 6), dtype=np.uint16),
        axis_order="TYX",
    )
    with pytest.raises(ValueError, match="out of range|selects no elements"):
        import_image(
            path=path,
            key="raw",
            image_name="series",
            semantic_type="segmentation",
            stack_layout=stack_layout,
        )
    assert load_calls == []


@pytest.mark.parametrize("streaming", [False, True])
def test_sequence_recorded_layout_mismatch_with_explicit_layout_prevalidated(
    tmp_path, monkeypatch, h5_read_spy, streaming
):
    load_calls = []

    def spy_load(path, key=None):
        load_calls.append(path)
        raise AssertionError("pixel load must not be reached for layout mismatch")

    monkeypatch.setattr(image_module, "smart_load_with_vs", spy_load)
    first = _write_h5(
        tmp_path / "a1.h5",
        np.zeros((4, 6), dtype=np.uint16),
        axis_order="YX",
    )
    second = _write_h5(
        tmp_path / "bad_member.h5",
        np.zeros((4, 6), dtype=np.uint16),
        axis_order="XY",
    )
    if streaming:
        with streaming_mode(True):
            with pytest.raises(StreamingUnsupportedError) as exc_info:
                import_image(
                    path=[first, second],
                    key="raw",
                    image_name="sequence",
                    semantic_type="segmentation",
                    stack_layout="TYX",
                )
            assert exc_info.value.task_name == "import_image"
            message = exc_info.value.reason
    else:
        with pytest.raises(ValueError) as exc_info:
            import_image(
                path=[first, second],
                key="raw",
                image_name="sequence",
                semantic_type="segmentation",
                stack_layout="TYX",
            )
        message = str(exc_info.value)
    assert "bad_member.h5" in message
    assert "layout" in message
    assert load_calls == []
    assert h5_read_spy == []


def test_eager_sequence_selection_skips_unselected_corrupt_member(tmp_path):
    first = write_still_tiff(tmp_path / "a1.tiff", (8, 8), 1)
    corrupt = tmp_path / "a2.tiff"
    corrupt.write_bytes(b"not a tiff")
    third = write_still_tiff(tmp_path / "a3.tiff", (8, 8), 3)
    image = import_image(
        path=[third, corrupt, first],
        semantic_type="segmentation",
        stack_layout="TYX[:1,:,:]",
    )
    assert isinstance(image, PanSegImage)
    assert image.image_layout == ImageLayout.YX
    np.testing.assert_array_equal(image.get_data(), np.full((8, 8), 1))


@pytest.mark.parametrize(
    "case,stack_layout,first_data,second_data,second_layout,field_fragment,old_fragment",
    [
        (
            "shape",
            "ZYX",
            np.zeros((2, 8, 8), dtype=np.uint16),
            np.zeros((3, 8, 8), dtype=np.uint16),
            "ZYX",
            "shape",
            "incompatible with chosen layout",
        ),
        (
            "channel count",
            "CYX",
            np.zeros((2, 8, 8), dtype=np.uint16),
            np.zeros((3, 8, 8), dtype=np.uint16),
            "CYX",
            "channel count",
            "different channel counts",
        ),
        (
            "voxel_size",
            "YX",
            np.zeros((8, 8), dtype=np.uint16),
            np.zeros((8, 8), dtype=np.uint16),
            "YX",
            "voxel_size",
            "can't be restacked",
        ),
    ],
)
def test_eager_sequence_validation_before_pixel_loads(
    tmp_path,
    monkeypatch,
    case,
    stack_layout,
    first_data,
    second_data,
    second_layout,
    field_fragment,
    old_fragment,
):
    load_calls = []

    def spy_load(path, key=None):
        load_calls.append(path)
        raise AssertionError("pixel load must not be reached for invalid members")

    monkeypatch.setattr(image_module, "smart_load_with_vs", spy_load)
    if case == "channel count":
        axis_order = "CYX"
    else:
        axis_order = "ZYX" if case == "shape" else "YX"
    if case == "shape":
        # stack layout ZYX is applied to both 3D members.
        first_data = np.zeros((2, 8, 8), dtype=np.uint16)
        second_data = np.zeros((3, 8, 8), dtype=np.uint16)
    first = _write_h5(
        tmp_path / "a1.h5",
        first_data,
        axis_order=axis_order,
        voxel_size=(0.5, 0.25, 0.25),
    )
    voxel = (1.0, 0.25, 0.25) if case == "voxel_size" else (0.5, 0.25, 0.25)
    second = _write_h5(
        tmp_path / "bad_member.h5",
        second_data,
        axis_order=axis_order,
        voxel_size=voxel,
    )
    with pytest.raises(ValueError) as exc_info:
        import_image(
            path=[first, second],
            key="raw",
            image_name="sequence",
            semantic_type="segmentation",
            stack_layout=stack_layout,
        )
    message = str(exc_info.value)
    assert "bad_member.h5" in message
    assert field_fragment in message
    assert old_fragment in message
    assert load_calls == []


def _record_import_export_workflow(
    tmp_path: Path,
    *,
    recording_input: Path,
    stack_layout: str,
    streaming: bool,
) -> tuple[Path, dict]:
    workflow_handler.clean_dag()
    with streaming_mode(False):
        imported = import_image_task(
            input_path=recording_input,
            key="raw",
            semantic_type="segmentation",
            stack_layout=stack_layout,
            image_name="recording",
        )
        assert isinstance(imported, PanSegImage)
        export_image_task(
            image=imported,
            export_directory=tmp_path / "recording_out",
            name_pattern="{file_name}_export",
            key="raw",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint16",
        )
    workflow_handler.set_streaming(streaming)
    workflow_path = tmp_path / "workflow.yaml"
    workflow_handler.save_to_yaml(workflow_path)
    config = yaml.safe_load(workflow_path.read_text())
    return workflow_path, config


def _run_recorded_workflow(
    workflow_path: Path,
    config: dict,
    *,
    input_path,
    output_dir: Path,
) -> None:
    config = dict(config)
    config["inputs"] = {
        "input_path": input_path,
        "export_directory": str(output_dir),
        "name_pattern": "{file_name}_export",
    }
    workflow_path.write_text(yaml.safe_dump(config))
    run_headless_workflow(workflow_path)


def test_headless_streaming_flat_directory_remains_batch(tmp_path):
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    data_a = np.full((2, 4, 6), 1, dtype=np.uint16)
    data_b = np.full((2, 4, 6), 2, dtype=np.uint16)
    _write_h5(flat_dir / "a1.h5", data_a, axis_order="ZYX", chunks=(1, 2, 3))
    _write_h5(flat_dir / "a2.h5", data_b, axis_order="ZYX", chunks=(1, 2, 3))
    recording = _write_h5(
        tmp_path / "record.h5", np.zeros((2, 4, 6), dtype=np.uint16), axis_order="ZYX"
    )
    workflow_path, config = _record_import_export_workflow(
        tmp_path,
        recording_input=recording,
        stack_layout="ZYX",
        streaming=True,
    )
    output_dir = tmp_path / "batch_out"
    _run_recorded_workflow(
        workflow_path,
        config,
        input_path=str(flat_dir),
        output_dir=output_dir,
    )
    outputs = sorted(output_dir.glob("*_export.h5"))
    assert [path.name for path in outputs] == ["a1_export.h5", "a2_export.h5"]
    for output, expected in zip(outputs, (data_a, data_b)):
        with h5py.File(output, "r") as h5_file:
            dataset = h5_file["raw"]
            assert dataset.attrs["axis_order"] == "ZYX"
            np.testing.assert_array_equal(dataset[...], expected)


def test_headless_streaming_explicit_subdirectory_series_with_time_selection(
    tmp_path,
):
    top = tmp_path / "inputs"
    series_dir = top / "series_a"
    series_dir.mkdir(parents=True)
    # Natural order is a1 (unselected corrupt), a2, a3; the time slice
    # selects the two valid members without touching a1.
    (series_dir / "a1.h5").write_bytes(b"not an hdf5 file")
    expected = []
    for stem, value in (("a2", 2), ("a3", 3)):
        data = np.full((2, 4, 6), value, dtype=np.uint16)
        expected.append(data)
        _write_h5(series_dir / f"{stem}.h5", data, axis_order="ZYX", chunks=(1, 2, 3))

    recording = _write_h5(
        tmp_path / "record_t.h5",
        np.zeros((3, 2, 4, 6), dtype=np.uint16),
        axis_order="TZYX",
    )
    workflow_path, config = _record_import_export_workflow(
        tmp_path,
        recording_input=recording,
        stack_layout="TZYX[1:3]",
        streaming=True,
    )
    output_dir = tmp_path / "series_out"
    _run_recorded_workflow(
        workflow_path,
        config,
        input_path=str(top),
        output_dir=output_dir,
    )
    outputs = list(output_dir.glob("*_export.h5"))
    assert len(outputs) == 1, outputs
    with h5py.File(outputs[0], "r") as h5_file:
        dataset = h5_file["raw"]
        assert dataset.attrs["axis_order"] == "TZYX"
        np.testing.assert_array_equal(dataset[...], np.stack(expected, axis=0))
        assert "t_spacing" not in dataset.attrs


def test_direct_import_task_streaming_list_selection_matches_direct_import(
    tmp_path, h5_read_spy
):
    paths = []
    for stem, value in (("a1", 1), ("a2", 2), ("a3", 3)):
        paths.append(
            _write_h5(
                tmp_path / f"{stem}.h5",
                np.full((3, 5), value, dtype=np.uint16),
                axis_order="YX",
            )
        )
    with streaming_mode(True):
        from_task = import_image_task(
            input_path=paths,
            key="raw",
            semantic_type="segmentation",
            stack_layout="TYX[1:3]",
            image_name="from_task",
        )
        from_direct = import_image(
            path=paths,
            key="raw",
            semantic_type="segmentation",
            stack_layout="TYX[1:3]",
            image_name="from_direct",
        )
    assert isinstance(from_task, PanSegImage)
    assert isinstance(from_direct, PanSegImage)
    assert h5_read_spy == []
    np.testing.assert_array_equal(
        from_task.lazy_data.compute(), from_direct.lazy_data.compute()
    )
    assert from_task.shape == (2, 3, 5)
    assert from_task.properties.t_spacing is None
