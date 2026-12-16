import uuid

import dask.array as da
import h5py
import numpy as np
import pytest
from napari.layers import Image
from napari.utils.notifications import (
    ErrorNotification,
    NotificationSeverity,
    notification_manager,
)

from panseg.core.image import SemanticType
from panseg.core.streaming import (
    ExecutionMode,
    StreamingUnsupportedError,
    current_mode,
    is_streaming,
    streaming_mode,
)
from panseg.io.ome_zarr import list_ome_zarr_keys, load_ome_zarr
from panseg.io.tiff import create_tiff
from panseg.io.voxelsize import VoxelSize
from panseg.tasks import task_tracker
from panseg.tasks.workflow_handler import workflow_handler
from panseg.viewer_napari.widgets import utils
from panseg.viewer_napari.widgets.input import Input_Tab, InputType
from panseg.viewer_napari.widgets.output import Output_Tab


@pytest.fixture(autouse=True)
def _clean_streaming_state():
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
def input_tab():
    return Input_Tab()


@pytest.fixture
def output_tab():
    return Output_Tab()


def test_input_tab_has_streaming_checkbox_before_import(input_tab):
    assert input_tab.widget_streaming is input_tab.widget_open_file.streaming
    assert input_tab.widget_streaming.label == "Streaming"
    assert input_tab.widget_streaming.value is False

    input_tab.widget_streaming.value = True
    assert workflow_handler.streaming is True
    assert is_streaming() is True

    input_tab.widget_streaming.value = False
    assert workflow_handler.streaming is False
    assert is_streaming() is False


def test_open_file_schedules_import_in_streaming_mode_without_serializing_it(
    input_tab, mocker, tmp_path
):
    path = tmp_path / "image.tiff"
    create_tiff(
        path,
        np.zeros((4, 4), dtype=np.float32),
        VoxelSize(),
        layout="YX",
    )
    captured = {}

    def fake_schedule_task(task, task_kwargs):
        captured["mode"] = current_mode()
        captured["kwargs"] = dict(task_kwargs)

    mocker.patch(
        "panseg.viewer_napari.widgets.input.schedule_task",
        side_effect=fake_schedule_task,
    )
    input_tab.path_changed_once = True
    input_tab.widget_open_file(
        path_mode=True,
        path=path,
        stack_layout="YX",
        layer_type=InputType.RAW.value,
        new_layer_name="",
        streaming=True,
    )

    assert captured["mode"] is ExecutionMode.STREAMING
    assert "streaming" not in captured["kwargs"]
    assert workflow_handler.streaming is True


def test_output_export_streaming_refusal_is_presented_without_writing(
    output_tab, mocker, napari_raw, tmp_path
):
    presenter = mocker.patch(
        "panseg.viewer_napari.widgets.output.present_streaming_refusal"
    )
    output_tab.widget_export_image.n_channels.value = 1

    with streaming_mode(True):
        output_tab.widget_export_image(
            image=napari_raw,
            directory=tmp_path,
            export_format="tiff",
            export_mesh="glb",
            scale_to_origin=False,
        )

    presenter.assert_called_once()
    error = presenter.call_args.args[0]
    assert isinstance(error, StreamingUnsupportedError)
    assert error.task_name == "export_image_task"
    assert error.reason
    assert list(tmp_path.iterdir()) == []


def test_output_export_hdf5_streaming_success_writes_fresh_file(
    output_tab, napari_raw, tmp_path
):
    output_tab.widget_export_image.n_channels.value = 1

    with streaming_mode(True):
        output_tab.widget_export_image(
            image=napari_raw,
            directory=tmp_path,
            name_pattern="gui_out",
            export_format="h5",
            key="raw",
            scale_to_origin=False,
            data_type="uint16",
        )

    output_path = tmp_path / "gui_out.h5"
    assert output_path.exists()
    with h5py.File(output_path, "r") as h5_file:
        dataset = h5_file["raw"]
        assert dataset.shape == napari_raw.data.shape
        assert dataset.chunks is not None
        assert dataset.attrs["axis_order"] == "ZYX"


def test_output_export_tiff_streaming_success_writes_tiled_ome(
    output_tab, mocker, napari_raw, tmp_path
):
    import tifffile

    presenter = mocker.patch(
        "panseg.viewer_napari.widgets.output.present_streaming_refusal"
    )
    question = mocker.patch("panseg.viewer_napari.widgets.output.QMessageBox.question")
    output_tab.widget_export_image.n_channels.value = 1

    with streaming_mode(True):
        output_tab.widget_export_image(
            image=napari_raw,
            directory=tmp_path,
            name_pattern="gui_tiff",
            export_format="tiff",
            key="raw",
            scale_to_origin=False,
            data_type="uint16",
        )

    presenter.assert_not_called()
    question.assert_not_called()
    destination = tmp_path / "gui_tiff.ome.tiff"
    assert destination.exists()
    assert list(tmp_path.iterdir()) == [destination]
    with tifffile.TiffFile(destination) as tiff:
        assert tiff.series[0].axes == "ZYX"
        assert tiff.series[0].shape == napari_raw.data.shape
        assert tiff.series[0].keyframe.is_tiled is True
        assert tiff.ome_metadata is not None
        assert tiff.imagej_metadata is None


def test_output_export_zarr_streaming_refuses_existing_without_overwrite_prompt(
    output_tab, mocker, napari_raw, tmp_path
):
    presenter = mocker.patch(
        "panseg.viewer_napari.widgets.output.present_streaming_refusal"
    )
    question = mocker.patch("panseg.viewer_napari.widgets.output.QMessageBox.question")
    destination = tmp_path / "gui_existing.ome.zarr"
    destination.mkdir()
    marker = destination / "marker.txt"
    marker.write_bytes(b"existing")
    output_tab.widget_export_image.n_channels.value = 1

    with streaming_mode(True):
        output_tab.widget_export_image(
            image=napari_raw,
            directory=tmp_path,
            name_pattern="gui_existing",
            export_format="ome.zarr",
            key="raw",
            scale_to_origin=False,
            data_type="uint16",
        )

    question.assert_not_called()
    presenter.assert_called_once()
    error = presenter.call_args.args[0]
    assert isinstance(error, StreamingUnsupportedError)
    assert error.task_name == "export_image_task"
    assert "fresh destination" in error.reason
    assert marker.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


def test_output_export_zarr_streaming_fresh_destination_succeeds(
    output_tab, mocker, napari_raw, tmp_path
):
    presenter = mocker.patch(
        "panseg.viewer_napari.widgets.output.present_streaming_refusal"
    )
    question = mocker.patch("panseg.viewer_napari.widgets.output.QMessageBox.question")
    output_tab.widget_export_image.n_channels.value = 1

    with streaming_mode(True):
        output_tab.widget_export_image(
            image=napari_raw,
            directory=tmp_path,
            name_pattern="gui_fresh",
            export_format="ome.zarr",
            key="raw",
            scale_to_origin=False,
            data_type="uint16",
        )

    question.assert_not_called()
    presenter.assert_not_called()
    destination = tmp_path / "gui_fresh.ome.zarr"
    assert destination.exists()
    assert list(tmp_path.iterdir()) == [destination]
    assert list_ome_zarr_keys(destination) == ["raw"]
    assert load_ome_zarr(destination, "raw").shape == napari_raw.data.shape


def test_output_merge_streaming_refusal_is_presented(
    output_tab, mocker, napari_raw, napari_prediction
):
    presenter = mocker.patch(
        "panseg.viewer_napari.widgets.output.present_streaming_refusal"
    )
    output_tab.widget_export_image.image.choices = [
        napari_raw,
        napari_prediction,
    ]
    output_tab.widget_export_image.image.value = napari_raw
    output_tab.widget_export_image.n_channels.value = 1
    output_tab.widget_export_image.n_channels.value = 2
    output_tab.additional_layers[0].value = napari_prediction

    with streaming_mode(True):
        output_tab.widget_export_image(image=napari_raw, n_channels=2)

    presenter.assert_called_once()
    error = presenter.call_args.args[0]
    assert isinstance(error, StreamingUnsupportedError)
    assert error.task_name == "merge_channels_task"


def _lazy_raw_layer(name: str, data: np.ndarray) -> Image:
    voxel_size = (1.0, 1.0, 1.0)
    metadata = {
        "semantic_type": SemanticType.RAW,
        "voxel_size": {"voxels_size": voxel_size, "unit": "um"},
        "original_voxel_size": {"voxels_size": voxel_size, "unit": "um"},
        "image_layout": "ZYX",
        "id": uuid.uuid4(),
    }
    array = da.from_array(data, chunks=(2, 2, 2))
    return Image(array, metadata=metadata, name=name)


def test_output_merge_streaming_compatible_lazy_layers_succeeds(
    output_tab, mocker, tmp_path
):
    presenter = mocker.patch(
        "panseg.viewer_napari.widgets.output.present_streaming_refusal"
    )
    first_data = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    second_data = first_data + 100.0
    first = _lazy_raw_layer("lazy_left", first_data)
    second = _lazy_raw_layer("lazy_right", second_data)
    output_tab.widget_export_image.image.choices = [first, second]
    output_tab.widget_export_image.image.value = first
    output_tab.widget_export_image.n_channels.value = 1
    output_tab.widget_export_image.n_channels.value = 2
    output_tab.additional_layers[0].value = second

    with streaming_mode(True):
        output_tab.widget_export_image(
            image=first,
            directory=tmp_path,
            n_channels=2,
            name_pattern="merged",
            export_format="h5",
            key="merged",
            scale_to_origin=False,
            data_type="uint16",
        )

    presenter.assert_not_called()
    output_path = tmp_path / "merged.h5"
    assert output_path.exists()
    with h5py.File(output_path, "r") as h5_file:
        dataset = h5_file["merged"]
        assert dataset.shape == (2, 4, 4, 4)
        assert dataset.chunks is not None
        assert dataset.attrs["axis_order"] == "CZYX"


def test_scheduled_task_streaming_refusal_is_presented(qtbot):
    body_calls = []

    @task_tracker
    def probe_scheduled_task(value: int) -> None:
        body_calls.append(value)

    before = len(notification_manager.records)

    def refusal_notifications():
        return [
            notification
            for notification in notification_manager.records[before:]
            if notification.severity == NotificationSeverity.ERROR
            and "probe_scheduled_task" in notification.message
        ]

    with qtbot.captureExceptions() as exceptions:
        with streaming_mode(True):
            utils.schedule_task(probe_scheduled_task, {"value": 1})
        qtbot.waitUntil(lambda: bool(refusal_notifications()), timeout=3000)
        # Let a duplicate generic relay notification from the worker's
        # errored signal arrive before asserting the notification surface.
        qtbot.wait(50)

    notifications = refusal_notifications()
    assert len(notifications) == 1
    notification = notifications[0]
    expected = utils.format_streaming_refusal(
        StreamingUnsupportedError(
            "probe_scheduled_task",
            "streaming mode is not supported for this task yet (no bounded "
            "streaming implementation is declared)",
        )
    )
    assert notification.message == expected
    assert not isinstance(notification, ErrorNotification)
    assert not hasattr(notification, "exception")
    assert body_calls == []
    assert exceptions == []
