"""Streaming OME-Zarr 0.5 export orchestration and task tests."""

import threading
import warnings
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import yaml
import zarr

import panseg.io.ome_zarr_writer as writer_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    plan_streaming_export,
    save_image,
)
from panseg.core.streaming import StreamingUnsupportedError, streaming_mode
from panseg.headless.headless import run_headless_workflow
from panseg.io.ome_zarr import (
    create_ome_zarr,
    list_ome_zarr_keys,
    load_ome_zarr,
    read_ome_zarr_time_spacing,
    read_ome_zarr_voxel_size,
)
from panseg.io.ome_zarr_writer import OmeZarrStreamingWriter
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.workflow_handler import Task_message, workflow_handler
from tests.streaming.lazy_source import SliceLoggedSource


@pytest.fixture(autouse=True)
def _clean_workflow_dag():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


class _TrackingSource(SliceLoggedSource):
    """Slice-logged source that also tracks maximum concurrent reads."""

    def __init__(self, data):
        super().__init__(data)
        self._active = 0
        self.max_active = 0
        self._active_lock = threading.Lock()

    def read(self, region):
        with self._active_lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            return super().read(region)
        finally:
            with self._active_lock:
                self._active -= 1


def _make_lazy_image(
    data,
    *,
    layout=ImageLayout.YX,
    semantic_type=SemanticType.RAW,
    chunks=None,
    voxel_size=None,
    original_voxel_size=None,
    t_spacing=None,
    name="lazy",
):
    data = np.asarray(data)
    source = _TrackingSource(data)
    if chunks is None:
        chunks = tuple(max(1, size // 2) for size in data.shape)
    array = source.to_dask(chunks=chunks)
    voxel_size = voxel_size or VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    properties = ImageProperties(
        name=name,
        semantic_type=semantic_type,
        voxel_size=voxel_size,
        original_voxel_size=original_voxel_size or voxel_size,
        image_layout=layout,
        t_spacing=t_spacing,
    )
    return PanSegImage(array, properties), source


def _normalize_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _normalize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _store_snapshot(path: Path) -> dict[str, Any]:
    root = zarr.open_group(store=str(path), mode="r")

    def node_snapshot(node) -> dict[str, Any]:
        if isinstance(node, zarr.Array):
            dimension_names = getattr(node.metadata, "dimension_names", None)
            return {
                "kind": "array",
                "shape": tuple(node.shape),
                "dtype": str(node.dtype),
                "attrs": _normalize_value(dict(node.attrs)),
                "dimension_names": (
                    tuple(dimension_names) if dimension_names is not None else None
                ),
                "values": np.asarray(node[...]).tolist(),
            }
        return {
            "kind": "group",
            "attrs": _normalize_value(dict(node.attrs)),
            "children": {name: node_snapshot(child) for name, child in node.members()},
        }

    return {
        "attrs": _normalize_value(dict(root.attrs)),
        "children": {name: node_snapshot(child) for name, child in root.members()},
    }


def _store_bytes(path: Path) -> list[tuple[str, bytes]]:
    return sorted(
        (str(entry.relative_to(path)), entry.read_bytes())
        for entry in path.rglob("*")
        if entry.is_file()
    )


def _walk_metadata(value: Any):
    if isinstance(value, Mapping):
        yield value
        for item in value.values():
            yield from _walk_metadata(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_metadata(item)


def _assert_only_scale_transforms_no_origin(metadata: Any):
    for mapping in _walk_metadata(metadata):
        assert "translation" not in mapping
        assert "origin" not in mapping
        transformations = mapping.get("coordinateTransformations")
        if transformations is not None:
            assert transformations
            for transform in transformations:
                assert transform["type"] == "scale"
                assert set(transform) == {"type", "scale"}


def _selection_shape(selection, shape):
    result = []
    for entry, extent in zip(selection, shape):
        start, stop, _step = entry.indices(extent)
        result.append(max(0, stop - start))
    return tuple(result)


def _is_full_region(selection, shape):
    return all(
        isinstance(entry, slice)
        and entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(selection, shape)
    )


def _selection_start(selection):
    return tuple(entry.start for entry in selection)


PARITY_CASES = [
    (
        "image_zyx",
        SemanticType.RAW,
        ImageLayout.ZYX,
        "uint16",
        None,
        (4, 6, 8),
    ),
    (
        "image_tzyx",
        SemanticType.PREDICTION,
        ImageLayout.TZYX,
        "float32",
        2.5,
        (2, 4, 6, 8),
    ),
    (
        "image_tzyx_unknown_time",
        SemanticType.RAW,
        ImageLayout.TZYX,
        "uint16",
        None,
        (2, 3, 5, 6),
    ),
    (
        "label_zyx",
        SemanticType.SEGMENTATION,
        ImageLayout.ZYX,
        "uint16",
        None,
        (3, 4, 6),
    ),
    (
        "label_tzyx",
        SemanticType.SEGMENTATION,
        ImageLayout.TZYX,
        "uint16",
        2.5,
        (2, 3, 4, 6),
    ),
]


@pytest.mark.parametrize(
    "case,semantic_type,layout,dtype,t_spacing,shape",
    PARITY_CASES,
)
def test_streaming_ome_zarr_metadata_and_values_match_eager(
    tmp_path,
    monkeypatch,
    case,
    semantic_type,
    layout,
    dtype,
    t_spacing,
    shape,
):
    size = int(np.prod(shape))
    if semantic_type == SemanticType.SEGMENTATION:
        data = (np.arange(size, dtype=np.uint16) % 13 + 5).reshape(shape)
    else:
        data = np.linspace(-1.5, 8.25, size, dtype=np.float32).reshape(shape)
    chunks = tuple(max(1, size // 2) for size in shape)
    voxel_size = VoxelSize(voxels_size=(0.5, 0.25, 0.125))
    lazy_image, source = _make_lazy_image(
        data,
        layout=layout,
        semantic_type=semantic_type,
        chunks=chunks,
        voxel_size=voxel_size,
        t_spacing=t_spacing,
        name="input",
    )
    eager_image = PanSegImage(
        np.asarray(data),
        ImageProperties(
            name="input",
            semantic_type=semantic_type,
            voxel_size=voxel_size,
            original_voxel_size=voxel_size,
            image_layout=layout,
            t_spacing=t_spacing,
        ),
    )

    eager_dir = tmp_path / "eager"
    streamed_dir = tmp_path / "streamed"
    with streaming_mode(False):
        save_image(
            eager_image,
            eager_dir,
            "out",
            key="raw",
            scale_to_origin=False,
            export_format="ome.zarr",
            data_type=dtype,
        )

    opened = []
    writes = []
    target_existed_during_write = []
    original_open = OmeZarrStreamingWriter.open
    original_write = OmeZarrStreamingWriter.write_region

    with monkeypatch.context() as patch:

        def spy_open(self):
            opened.append(self)
            return original_open(self)

        def spy_write(self, selection, block):
            writes.append((selection, np.asarray(block).copy()))
            target_existed_during_write.append((streamed_dir / "out.ome.zarr").exists())
            return original_write(self, selection, block)

        patch.setattr(OmeZarrStreamingWriter, "open", spy_open)
        patch.setattr(OmeZarrStreamingWriter, "write_region", spy_write)

        def _fail_get_data(self, *args, **kwargs):
            raise AssertionError("streaming OME-Zarr export called get_data()")

        patch.setattr(PanSegImage, "get_data", _fail_get_data)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with streaming_mode(True):
                export_image_task(
                    image=lazy_image,
                    export_directory=streamed_dir,
                    name_pattern="out",
                    key="raw",
                    scale_to_origin=False,
                    export_format="ome.zarr",
                    data_type=dtype,
                )
    assert not [
        warning
        for warning in caught
        if "origin" in str(warning.message).lower()
        or "translation" in str(warning.message).lower()
    ]

    assert len(opened) == 1
    writer = opened[0]
    assert writer.destination.semantic_type == semantic_type.value
    assert writer.destination.image_type == (
        "labels" if semantic_type == SemanticType.SEGMENTATION else "image"
    )
    assert writer.destination.label_name == (
        "segmentation" if semantic_type == SemanticType.SEGMENTATION else None
    )
    assert len(writes) > 1
    assert target_existed_during_write == [False] * len(writes)
    assert all(
        start % chunk == 0
        for selection, _block in writes
        for start, chunk in zip(_selection_start(selection), writer.chunk_shape)
    )
    assert source.request_count > 0
    assert source.max_active <= 1
    assert all(not _is_full_region(region, data.shape) for region in source.requests)

    eager_path = eager_dir / "out.ome.zarr"
    streamed_path = streamed_dir / "out.ome.zarr"
    assert list(streamed_dir.iterdir()) == [streamed_path]
    eager_snapshot = _store_snapshot(eager_path)
    streamed_snapshot = _store_snapshot(streamed_path)
    assert streamed_snapshot == eager_snapshot
    _assert_only_scale_transforms_no_origin(streamed_snapshot)

    expected_key = (
        "raw/labels/segmentation"
        if semantic_type == SemanticType.SEGMENTATION
        else "raw"
    )
    assert list_ome_zarr_keys(streamed_path) == [expected_key]
    root = zarr.open_group(store=str(streamed_path), mode="r")
    array_path = (
        f"raw/labels/segmentation/s0"
        if semantic_type == SemanticType.SEGMENTATION
        else "raw/s0"
    )
    array = root[array_path]
    assert tuple(array.metadata.dimension_names) == tuple(layout.value.lower())
    assert array.chunks == writer.chunk_shape
    assert array.shards is None
    assert str(array.dtype) == dtype

    # No pyramid levels and no source pixels on a label-only store.
    all_nodes = []

    def collect(node, prefix=""):
        for name, child in node.members():
            path_name = f"{prefix}/{name}" if prefix else name
            if isinstance(child, zarr.Array):
                all_nodes.append(path_name)
            else:
                collect(child, path_name)

    collect(root)
    assert all(path_name.endswith("/s0") for path_name in all_nodes)
    assert len(all_nodes) == 1
    if semantic_type == SemanticType.SEGMENTATION:
        assert "s0" not in root["raw"]

    np.testing.assert_array_equal(
        load_ome_zarr(streamed_path, expected_key),
        load_ome_zarr(eager_path, expected_key),
    )
    if semantic_type == SemanticType.SEGMENTATION:
        np.testing.assert_array_equal(load_ome_zarr(streamed_path, expected_key), data)
    assert read_ome_zarr_voxel_size(streamed_path, expected_key) == voxel_size
    assert read_ome_zarr_time_spacing(streamed_path, expected_key) == (
        (t_spacing if layout.is_timeseries else None),
        "s",
    )


def test_streaming_export_refuses_existing_store_before_reads_on_all_paths(tmp_path):
    image, source = _make_lazy_image(
        np.zeros((4, 6), dtype=np.float32), layout=ImageLayout.YX
    )
    destination = tmp_path / "existing.ome.zarr"
    create_ome_zarr(
        destination,
        np.ones((2, 2), dtype=np.uint16),
        "existing",
        VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        axis_order="YX",
    )
    before = _store_bytes(destination)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as direct_error:
            save_image(
                image,
                tmp_path,
                "existing",
                key="unused",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
            )
        assert direct_error.value.task_name == "export_image_task"
        assert "fresh destination" in direct_error.value.reason

        with pytest.raises(StreamingUnsupportedError) as task_error:
            export_image_task(
                image=image,
                export_directory=tmp_path,
                name_pattern="existing",
                key="unused",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
            )
        assert task_error.value.task_name == "export_image_task"

        registered = workflow_handler.func_registry.get_func("export_image_task")
        with pytest.raises(StreamingUnsupportedError) as headless_error:
            registered(
                image=image,
                export_directory=tmp_path,
                name_pattern="existing",
                key="unused",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
            )
        assert headless_error.value.task_name == "export_image_task"

    assert source.request_count == 0
    assert _store_bytes(destination) == before
    assert list(tmp_path.iterdir()) == [destination]


def test_streaming_export_refuses_existing_destination_even_with_overwrite_true(
    tmp_path,
):
    image, source = _make_lazy_image(
        np.zeros((4, 6), dtype=np.float32), layout=ImageLayout.YX
    )
    destination = tmp_path / "existing_overwrite.ome.zarr"
    destination.mkdir()
    marker = destination / "marker.txt"
    marker.write_bytes(b"existing")

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="fresh destination"):
            save_image(
                image,
                tmp_path,
                "existing_overwrite",
                key="raw",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
                overwrite=True,
            )

    assert source.request_count == 0
    assert marker.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("existing_kind", ["empty-dir", "symlink"])
def test_streaming_export_commit_refusal_cleans_staging_and_preserves_destination(
    tmp_path, monkeypatch, existing_kind
):
    image, _source = _make_lazy_image(
        np.zeros((4, 6), dtype=np.float32),
        layout=ImageLayout.YX,
        chunks=(2, 3),
    )
    export_dir = tmp_path / "export"
    destination = export_dir / "out.ome.zarr"
    symlink_target = tmp_path / "symlink_target.ome.zarr"
    real_rename = writer_module._rename_noreplace

    def racing_publish(source, target):
        if existing_kind == "empty-dir":
            target.mkdir()
        else:
            symlink_target.mkdir()
            target.symlink_to(symlink_target, target_is_directory=True)
        real_rename(source, target)

    monkeypatch.setattr(writer_module, "_rename_noreplace", racing_publish)

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError, match="fresh destination"):
            save_image(
                image,
                export_dir,
                "out",
                key="raw",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
            )

    assert list(export_dir.iterdir()) == [destination]
    if existing_kind == "empty-dir":
        assert destination.is_dir()
        assert not destination.is_symlink()
        assert list(destination.iterdir()) == []
    else:
        assert destination.is_symlink()
        assert list(symlink_target.iterdir()) == []


@pytest.mark.parametrize(
    "error_kind,via_task",
    [
        ("failure", False),
        ("cancellation", False),
        ("failure", True),
        ("cancellation", True),
    ],
)
def test_streaming_ome_zarr_failure_and_cancellation_cleanup(
    tmp_path, monkeypatch, error_kind, via_task
):
    image, _source = _make_lazy_image(
        np.linspace(0, 1, 4 * 6, dtype=np.float32).reshape(4, 6),
        layout=ImageLayout.YX,
        chunks=(2, 3),
    )
    export_dir = tmp_path / "export"
    calls = []
    original_write = OmeZarrStreamingWriter.write_region

    def failing_write(self, selection, block):
        calls.append(selection)
        if error_kind == "failure":
            raise RuntimeError("simulated write failure")
        raise KeyboardInterrupt("simulated cancellation")

    monkeypatch.setattr(OmeZarrStreamingWriter, "write_region", failing_write)
    try:
        with streaming_mode(True):
            if via_task:
                if error_kind == "failure":
                    # task_tracker reports ordinary task exceptions as a
                    # Task_message after the streaming body aborts staging.
                    result = export_image_task(
                        image=image,
                        export_directory=export_dir,
                        name_pattern="out",
                        key="raw",
                        scale_to_origin=False,
                        export_format="ome.zarr",
                        data_type="uint16",
                    )
                    assert isinstance(result, Task_message)
                else:
                    with pytest.raises(KeyboardInterrupt):
                        export_image_task(
                            image=image,
                            export_directory=export_dir,
                            name_pattern="out",
                            key="raw",
                            scale_to_origin=False,
                            export_format="ome.zarr",
                            data_type="uint16",
                        )
            else:
                expected = (
                    (RuntimeError, KeyboardInterrupt)
                    if error_kind == "failure"
                    else KeyboardInterrupt
                )
                with pytest.raises(expected):
                    save_image(
                        image,
                        export_dir,
                        "out",
                        key="raw",
                        scale_to_origin=False,
                        export_format="ome.zarr",
                        data_type="uint16",
                    )
    finally:
        monkeypatch.setattr(OmeZarrStreamingWriter, "write_region", original_write)

    assert calls
    assert not (export_dir / "out.ome.zarr").exists()
    if export_dir.exists():
        assert list(export_dir.iterdir()) == []


def test_streaming_ome_zarr_writer_commit_race_leaves_existing_store_untouched(
    tmp_path,
):
    destination = tmp_path / "race.ome.zarr"
    writer = OmeZarrStreamingWriter(
        destination,
        "raw",
        shape=(4, 6),
        dtype="uint16",
        axis_order="YX",
    )
    writer.open()
    staging = writer.staging_path
    assert staging is not None
    writer.write_region((slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16))
    destination.mkdir()
    marker = destination / "marker.txt"
    marker.write_bytes(b"appeared")
    with pytest.raises(StreamingUnsupportedError, match="fresh destination"):
        writer.commit()
    writer.abort()
    assert marker.read_bytes() == b"appeared"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(
    "semantic_type,layout,dtype,t_spacing",
    [
        (SemanticType.RAW, ImageLayout.YX, "uint16", None),
        (SemanticType.SEGMENTATION, ImageLayout.YX, "uint16", None),
    ],
)
def test_streaming_ome_zarr_bounded_aligned_writes_and_read_accounting(
    tmp_path,
    monkeypatch,
    semantic_type,
    layout,
    dtype,
    t_spacing,
):
    shape = (8, 12)
    size = int(np.prod(shape))
    if semantic_type == SemanticType.SEGMENTATION:
        data = (np.arange(size, dtype=np.uint16) % 29 + 3).reshape(shape)
    else:
        data = np.linspace(-1.5, 8.25, size, dtype=np.float32).reshape(shape)
    chunks = (2, 3)
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    lazy_image, source = _make_lazy_image(
        data,
        layout=layout,
        semantic_type=semantic_type,
        chunks=chunks,
        voxel_size=voxel_size,
        t_spacing=t_spacing,
        name="input",
    )
    export_dir = tmp_path / "streamed"

    opened = []
    writes = []
    active_writes = 0
    max_active_writes = 0
    original_open = OmeZarrStreamingWriter.open
    original_write = OmeZarrStreamingWriter.write_region

    with monkeypatch.context() as patch:

        def spy_open(self):
            opened.append(self)
            return original_open(self)

        def spy_write(self, selection, block):
            nonlocal active_writes, max_active_writes
            active_writes += 1
            max_active_writes = max(max_active_writes, active_writes)
            try:
                writes.append((selection, np.asarray(block).copy()))
                return original_write(self, selection, block)
            finally:
                active_writes -= 1

        patch.setattr(OmeZarrStreamingWriter, "open", spy_open)
        patch.setattr(OmeZarrStreamingWriter, "write_region", spy_write)
        with streaming_mode(True):
            export_image_task(
                image=lazy_image,
                export_directory=export_dir,
                name_pattern="out",
                key="raw",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type=dtype,
            )

    assert len(opened) == 1
    writer = opened[0]
    assert len(writes) > 1
    assert max_active_writes == 1
    assert source.max_active == 1
    chunk_bytes = int(np.prod(writer.chunk_shape)) * np.dtype(dtype).itemsize
    for selection, block in writes:
        assert block.shape == _selection_shape(selection, shape)
        assert block.nbytes <= chunk_bytes
        assert all(
            entry.start % chunk == 0
            for entry, chunk in zip(selection, writer.chunk_shape)
        )
        assert all(
            (entry.stop - entry.start) <= chunk
            for entry, chunk in zip(selection, writer.chunk_shape)
        )

    input_blocks = size // int(np.prod(chunks))
    if semantic_type == SemanticType.SEGMENTATION:
        assert source.request_count <= input_blocks
        max_reads_per_block = 1
    else:
        assert source.request_count <= 2 * input_blocks
        max_reads_per_block = 2
    region_counts = Counter(
        tuple((entry.start, entry.stop) for entry in region)
        for region in source.requests
    )
    assert region_counts
    assert max(region_counts.values()) <= max_reads_per_block
    assert all(not _is_full_region(region, shape) for region in source.requests)

    destination = export_dir / "out.ome.zarr"
    expected_key = (
        "raw/labels/segmentation"
        if semantic_type == SemanticType.SEGMENTATION
        else "raw"
    )
    array_path = f"{expected_key}/s0"
    assert list_ome_zarr_keys(destination) == [expected_key]
    root = zarr.open_group(store=str(destination), mode="r")
    array = root[array_path]
    assert array.chunks == writer.chunk_shape
    assert array.shards is None
    assert array.metadata.dimension_names == ("y", "x")
    if semantic_type == SemanticType.SEGMENTATION:
        np.testing.assert_array_equal(load_ome_zarr(destination, expected_key), data)


def test_streaming_ome_zarr_budget_refusal_before_reads_or_writes(
    tmp_path, low_budget, monkeypatch
):
    image, source = _make_lazy_image(
        np.zeros((8, 12), dtype=np.float32), layout=ImageLayout.YX, chunks=(2, 3)
    )
    low_budget(1)
    opened = []

    def fail_open(self):
        opened.append(self)
        raise AssertionError("writer must not open after budget refusal")

    monkeypatch.setattr(OmeZarrStreamingWriter, "open", fail_open)
    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            export_image_task(
                image=image,
                export_directory=tmp_path,
                name_pattern="out",
                key="raw",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
            )
        assert exc_info.value.task_name == "export_image_task"
        assert "budget" in exc_info.value.reason.lower()
        assert "OME-Zarr write block" in exc_info.value.reason

        with pytest.raises(StreamingUnsupportedError):
            save_image(
                image,
                tmp_path,
                "out",
                key="raw",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
            )
        with pytest.raises(StreamingUnsupportedError):
            plan_streaming_export(
                image,
                tmp_path,
                "out",
                key="raw",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="uint16",
            )

    assert opened == []
    assert source.request_count == 0
    assert list(tmp_path.iterdir()) == []


def test_streaming_ome_zarr_refuses_scale_to_origin_and_label_float_before_reads(
    tmp_path,
):
    data = np.linspace(0, 1, 4 * 6, dtype=np.float32).reshape(4, 6)
    scaled_image, scaled_source = _make_lazy_image(
        data,
        layout=ImageLayout.YX,
        voxel_size=VoxelSize(voxels_size=(0.5, 0.5, 0.5)),
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
    )
    identity_image, identity_source = _make_lazy_image(
        data,
        layout=ImageLayout.YX,
        voxel_size=VoxelSize(voxels_size=(0.5, 0.5, 0.5)),
        original_voxel_size=VoxelSize(voxels_size=(0.5, 0.5, 0.5)),
    )
    label_image, label_source = _make_lazy_image(
        np.arange(24, dtype=np.uint16).reshape(4, 6) + 3,
        layout=ImageLayout.YX,
        semantic_type=SemanticType.SEGMENTATION,
    )

    with streaming_mode(True):
        with pytest.raises(StreamingUnsupportedError) as scale_error:
            export_image_task(
                image=scaled_image,
                export_directory=tmp_path / "refused",
                name_pattern="out",
                key="raw",
                scale_to_origin=True,
                export_format="ome.zarr",
                data_type="uint16",
            )
        assert scale_error.value.task_name == "export_image_task"
        assert "resampling" in scale_error.value.reason.lower()

        with pytest.raises(StreamingUnsupportedError) as label_error:
            export_image_task(
                image=label_image,
                export_directory=tmp_path / "refused",
                name_pattern="out",
                key="raw",
                scale_to_origin=False,
                export_format="ome.zarr",
                data_type="float32",
            )
        assert "label" in label_error.value.reason.lower()

        # Identity scale-to-origin needs no resampling and works directly.
        save_image(
            identity_image,
            tmp_path / "identity",
            "out",
            key="raw",
            scale_to_origin=True,
            export_format="ome.zarr",
            data_type="uint16",
        )

    assert scaled_source.request_count == 0
    assert label_source.request_count == 0
    assert not (tmp_path / "refused").exists()
    assert (tmp_path / "identity" / "out.ome.zarr").exists()
    assert identity_source.request_count > 0


def _write_h5(path, data, key="raw", *, chunks=None, axis_order="ZYX"):
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset("raw", data=np.asarray(data), chunks=chunks)
        dataset.attrs["axis_order"] = axis_order
        dataset.attrs["element_size_um"] = (0.5, 0.25, 0.125)
    return path


def test_headless_streaming_h5_to_ome_zarr_workflow_roundtrip(tmp_path):
    data = np.linspace(0.5, 11.0, 4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    input_path = _write_h5(
        tmp_path / "input.h5", data, chunks=(2, 3, 3), axis_order="ZYX"
    )

    workflow_handler.clean_dag()
    with streaming_mode(False):
        eager_import = import_image_task(
            input_path=input_path,
            key="raw",
            semantic_type="raw",
            stack_layout="ZYX",
            image_name="input",
        )
        assert isinstance(eager_import, PanSegImage)
        export_image_task(
            image=eager_import,
            export_directory=tmp_path / "expected",
            name_pattern="result",
            key="raw",
            scale_to_origin=False,
            export_format="ome.zarr",
            data_type="uint16",
        )
    workflow_handler.set_streaming(True)
    workflow_path = tmp_path / "workflow.yaml"
    workflow_handler.save_to_yaml(workflow_path)
    config = yaml.safe_load(workflow_path.read_text())
    assert config["streaming"] is True
    output_dir = tmp_path / "streamed"
    config["inputs"] = {
        "input_path": str(input_path),
        "export_directory": str(output_dir),
        "name_pattern": "result",
    }
    workflow_path.write_text(yaml.safe_dump(config))

    run_headless_workflow(workflow_path)

    output_path = output_dir / "result.ome.zarr"
    assert output_path.exists()
    assert list_ome_zarr_keys(output_path) == ["raw"]
    assert _store_snapshot(output_path) == _store_snapshot(
        tmp_path / "expected" / "result.ome.zarr"
    )
    np.testing.assert_array_equal(
        load_ome_zarr(output_path, "raw"),
        load_ome_zarr(tmp_path / "expected" / "result.ome.zarr", "raw"),
    )
    assert read_ome_zarr_voxel_size(output_path, "raw") == VoxelSize(
        voxels_size=(0.5, 0.25, 0.125)
    )
