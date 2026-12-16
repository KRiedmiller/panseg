"""Adapter-level tests for streaming OME-Zarr and native Zarr readers."""

import gc
import pickle

import numpy as np
import pytest
import zarr
from clearscale import Multiscale, OmeZarrGroup, Scale
from clearscale.ome_zarr import LabelEntry

import panseg.io.zarr_streaming as zarr_streaming
from panseg.core.streaming import StreamingUnsupportedError, streaming_mode
from panseg.io.adapters import (
    get_streaming_reader_spec,
    open_streaming_reader,
    streaming_reader_extensions,
)
from panseg.io.voxelsize import VoxelSize
from tests.streaming.zarr_fixtures import (
    write_native_zarr,
    write_ome_zarr_image,
    write_ome_zarr_label,
    write_ome_zarr_pyramid,
)


@pytest.fixture
def zarr_read_spy(monkeypatch):
    calls = []
    original = zarr_streaming.read_zarr_region

    def spy(path, array_path, selection):
        calls.append((path, array_path, selection))
        return original(path, array_path, selection)

    monkeypatch.setattr(zarr_streaming, "read_zarr_region", spy)
    return calls


def _is_full_region(selection, shape):
    return all(
        isinstance(entry, slice)
        and entry.start in (None, 0)
        and entry.stop in (None, extent)
        and entry.step in (None, 1)
        for entry, extent in zip(selection, shape)
    )


def _slice_length(selection, shape):
    lengths = []
    for entry, extent in zip(selection, shape):
        start, stop, _step = entry.indices(extent)
        lengths.append(max(0, stop - start))
    return tuple(lengths)


def _intersects(selection, requested, shape):
    for selected, wanted, extent in zip(selection, requested, shape):
        s_start, s_stop, _ = selected.indices(extent)
        w_start, w_stop, _ = wanted.indices(extent)
        if max(s_start, w_start) >= min(s_stop, w_stop):
            return False
    return True


def test_zarr_reader_registration_longest_suffix_routing():
    assert ".ome.zarr" in streaming_reader_extensions()
    assert ".zarr" in streaming_reader_extensions()
    assert get_streaming_reader_spec("sample.ome.zarr").name == "ome_zarr"
    assert get_streaming_reader_spec("sample.zarr").name == "zarr"


@pytest.mark.parametrize("version", ["0.4", "0.5"])
@pytest.mark.parametrize(
    "layout,shape,chunks,pixel_size,unit,expected_t_spacing,expected_voxel",
    [
        (
            "zyx",
            (4, 5, 6),
            (2, 2, 3),
            [0.5, 0.25, 0.125],
            ["micrometer", "micrometer", "micrometer"],
            None,
            (0.5, 0.25, 0.125),
        ),
        (
            "tzyx",
            (3, 4, 5, 6),
            (1, 2, 2, 3),
            [2.0, 0.5, 0.25, 0.125],
            ["minute", "micrometer", "micrometer", "micrometer"],
            120.0,
            (0.5, 0.25, 0.125),
        ),
    ],
)
def test_ome_zarr_versions_layouts_and_metadata_zero_reads(
    tmp_path,
    zarr_read_spy,
    version,
    layout,
    shape,
    chunks,
    pixel_size,
    unit,
    expected_t_spacing,
    expected_voxel,
):
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / f"input-{version}-{layout}.ome.zarr",
        data,
        layout=layout,
        version=version,
        pixel_size=pixel_size,
        unit=unit,
        chunks=chunks,
        key="raw",
    )

    reader = open_streaming_reader(path, key="raw", task_name="import_image_task")
    assert reader.metadata.shape == shape
    assert reader.metadata.dtype == np.dtype("uint16")
    assert reader.metadata.axis_order == layout.upper()
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=expected_voxel)
    assert reader.metadata.t_spacing == expected_t_spacing
    assert reader.metadata.t_unit == "s"
    assert reader.metadata.is_label is False
    assert reader.metadata.label_metadata is None
    assert reader.metadata.acquisition_metadata is None
    assert reader.metadata.ngff_version == version
    assert reader.metadata.multiscale_levels == ("s0",)
    assert reader.key == "raw"
    assert reader.layout == layout.upper()
    assert reader.base_level == "s0"
    assert reader.resolve_layout() == layout.upper()
    assert reader.storage_chunk_shape == chunks
    assert reader.shard_shape is None
    assert reader.is_sharded is False
    assert reader.working_set().decoded_input == (
        int(np.prod(chunks)) * np.dtype("uint16").itemsize
    )
    assert zarr_read_spy == []

    lazy = reader.lazy_array()
    assert lazy.shape == shape
    assert lazy.dtype == np.dtype("uint16")
    assert zarr_read_spy == []

    computed = lazy.compute()
    np.testing.assert_array_equal(computed, data)
    assert zarr_read_spy
    assert all(
        not _is_full_region(selection, shape)
        for _path, _array_path, selection in zarr_read_spy
    )
    assert all(
        _slice_length(selection, shape) <= chunks
        for _path, _array_path, selection in zarr_read_spy
    )


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ome_zarr_multiscale_reads_base_resolution_only(
    tmp_path, zarr_read_spy, version
):
    base = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    coarser = np.full((2, 2, 3), 99, dtype=np.uint16)
    path = write_ome_zarr_pyramid(
        tmp_path / f"pyramid-{version}.ome.zarr",
        [base, coarser],
        layout="zyx",
        version=version,
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=[(2, 2, 3), (1, 1, 2)],
        key="raw",
    )

    reader = open_streaming_reader(path, key="raw", task_name="import_image_task")
    assert reader.metadata.shape == base.shape
    assert reader.metadata.dtype == np.dtype("uint16")
    assert reader.metadata.multiscale_levels == ("s0", "s1")
    assert reader.base_level == "s0"
    assert reader.array_path == "raw/s0"
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.25))
    assert zarr_read_spy == []

    lazy = reader.lazy_array()
    assert zarr_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), base)
    assert all(
        _slice_length(selection, base.shape) <= (2, 2, 3) and selection[0].start < 4
        for _path, array_path, selection in zarr_read_spy
        if array_path == "raw/s0"
    )
    assert all(array_path == "raw/s0" for _path, array_path, _ in zarr_read_spy)


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ome_zarr_label_group_metadata_and_reads(tmp_path, zarr_read_spy, version):
    shape = (4, 5, 6)
    image_data = np.zeros(shape, dtype=np.float32)
    label_data = (np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) % 5) + 1
    path = write_ome_zarr_image(
        tmp_path / f"labels-{version}.ome.zarr",
        image_data,
        layout="zyx",
        version=version,
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(2, 2, 3),
        key="raw",
        metadata={"acquisition": "simulated", "method": "test"},
    )
    write_ome_zarr_label(
        path,
        label_data,
        label_name="segmentation",
        parent_key="raw",
        layout="zyx",
        version=version,
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(2, 2, 3),
        label_entries={
            1: LabelEntry(
                color=(255, 0, 0, 255),
                properties={"meaning": "nucleus"},
            )
        },
        metadata={"label_acquisition": "simulated"},
    )

    image_reader = open_streaming_reader(path, task_name="import_image_task")
    assert image_reader.key == "raw"
    assert image_reader.metadata.is_label is False
    assert image_reader.metadata.acquisition_metadata == {
        "acquisition": "simulated",
        "method": "test",
    }
    assert image_reader.multiscale_metadata["metadata"] == {
        "acquisition": "simulated",
        "method": "test",
    }
    assert image_reader.ngff_version == version
    assert zarr_read_spy == []

    label_reader = open_streaming_reader(
        path, key="raw/labels/segmentation", task_name="import_image_task"
    )
    assert label_reader.key == "raw/labels/segmentation"
    assert label_reader.array_path.endswith("raw/labels/segmentation/s0")
    assert label_reader.metadata.is_label is True
    assert label_reader.is_label is True
    assert label_reader.metadata.dtype == np.dtype("uint16")
    assert label_reader.metadata.shape == shape
    assert label_reader.metadata.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.25))
    assert label_reader.label_source == "../.."
    assert label_reader.metadata.label_metadata["source"]["image"] == "../.."
    assert label_reader.label_metadata["properties"] == [
        {"label-value": 1, "meaning": "nucleus"}
    ]
    assert label_reader.metadata.acquisition_metadata == {
        "label_acquisition": "simulated"
    }
    assert zarr_read_spy == []

    lazy = label_reader.lazy_array()
    assert zarr_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), label_data)
    assert zarr_read_spy
    assert all(
        not _is_full_region(selection, shape) and array_path.endswith("/s0")
        for _path, array_path, selection in zarr_read_spy
    )


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ome_zarr_labels_only_store_resolves_label_group(
    tmp_path, zarr_read_spy, version
):
    label_data = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6) + 1
    path = write_ome_zarr_label(
        tmp_path / f"labels-only-{version}.ome.zarr",
        label_data,
        parent_key="raw",
        version=version,
        layout="yx",
        pixel_size=[0.25, 0.25],
        unit=["micrometer", "micrometer"],
        chunks=(2, 3),
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert reader.key == "raw/labels/segmentation"
    assert reader.metadata.is_label is True
    assert reader.metadata.axis_order == "YX"
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(1.0, 0.25, 0.25))
    assert zarr_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), label_data)


def test_ome_zarr_requested_region_only_reads_intersecting_chunks(
    tmp_path, zarr_read_spy
):
    shape = (4, 6, 8)
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    chunks = (2, 3, 4)
    path = write_ome_zarr_image(
        tmp_path / "regions.ome.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=chunks,
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    lazy = reader.lazy_array()
    assert zarr_read_spy == []

    requested = (slice(0, 1), slice(0, 2), slice(0, 2))
    result = lazy[requested].compute()
    np.testing.assert_array_equal(result, data[requested])
    assert len(zarr_read_spy) == 1
    _path, _array_path, selection = zarr_read_spy[0]
    assert not _is_full_region(selection, shape)
    assert _slice_length(selection, shape) == chunks

    zarr_read_spy.clear()
    requested = (slice(1, 3), slice(1, 4), slice(3, 7))
    result = lazy[requested].compute()
    np.testing.assert_array_equal(result, data[requested])
    assert zarr_read_spy
    for _path, _array_path, selection in zarr_read_spy:
        assert not _is_full_region(selection, shape)
        assert _slice_length(selection, shape) <= chunks
        assert _intersects(selection, requested, shape)


def test_ome_zarr_delayed_reads_reopen_store_by_path_and_pickle(tmp_path):
    data = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
    path = write_ome_zarr_image(
        tmp_path / "delayed.ome.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(2, 3, 4),
        key="raw",
    )
    reader = open_streaming_reader(path, key="raw", task_name="import_image_task")
    lazy = reader.lazy_array()

    task_values = list(lazy.__dask_graph__().to_dict().values())
    read_tasks = [
        task
        for task in task_values
        if getattr(task, "func", None) is zarr_streaming.read_zarr_region
    ]
    assert read_tasks
    for task in read_tasks:
        assert str(path) in task.args
        assert "raw/s0" in task.args

    def _contains_live_zarr_object(value):
        if isinstance(value, (zarr.Array, zarr.Group)):
            return True
        if isinstance(value, (tuple, list)):
            return any(_contains_live_zarr_object(item) for item in value)
        return False

    for task in task_values:
        assert not _contains_live_zarr_object(getattr(task, "args", task))

    reader.close()
    del reader
    gc.collect()

    restored = pickle.loads(pickle.dumps(lazy))
    np.testing.assert_array_equal(restored[:2, :3, :4].compute(), data[:2, :3, :4])


def test_ome_zarr_unsharded_chunk_over_budget_refused_before_reads(
    tmp_path, zarr_read_spy, low_budget
):
    shape = (5, 6, 7)
    chunks = (2, 3, 4)
    data = np.zeros(shape, dtype=np.uint16)
    path = write_ome_zarr_image(
        tmp_path / "over-budget.ome.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=chunks,
    )
    chunk_bytes = int(np.prod(chunks)) * np.dtype("uint16").itemsize
    low_budget(chunk_bytes - 1)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(path, task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "chunk" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert zarr_read_spy == []


def test_ome_zarr_sharded_budget_uses_decoded_shard(
    tmp_path, zarr_read_spy, low_budget
):
    shape = (8, 8, 8)
    chunks = (2, 2, 2)
    shards = (4, 4, 4)
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / "sharded.ome.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=chunks,
        shards=shards,
    )
    shard_bytes = int(np.prod(shards)) * np.dtype("uint16").itemsize
    low_budget(shard_bytes - 1)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(path, task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "shard" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert zarr_read_spy == []

    low_budget(shard_bytes)
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert reader.is_sharded is True
    assert reader.shard_shape == shards
    assert reader.storage_chunk_shape == chunks
    assert reader.storage_layout == "sharded"
    assert reader.working_set().decoded_input == shard_bytes
    assert "shard" in reader.working_set().unit_name.lower()
    assert zarr_read_spy == []
    lazy = reader.lazy_array()
    assert zarr_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), data)
    assert all(
        _slice_length(selection, shape) <= chunks
        for _path, _array_path, selection in zarr_read_spy
    )

    # A chunk override aligned to one whole shard stays within the admitted
    # decoded unit and remains readable.
    zarr_read_spy.clear()
    shard_lazy = reader.lazy_array(chunks=shards)
    np.testing.assert_array_equal(shard_lazy.compute(), data)
    assert all(
        _slice_length(selection, shape) <= shards
        for _path, _array_path, selection in zarr_read_spy
    )

    # An override whose block crosses a shard boundary is refused before reads.
    zarr_read_spy.clear()
    with pytest.raises(StreamingUnsupportedError) as span_exc:
        reader.lazy_array(chunks=(5, 2, 2))
    assert span_exc.value.task_name == "import_image_task"
    assert "storage shard" in span_exc.value.reason
    assert "spans multiple storage shards" in span_exc.value.reason
    assert zarr_read_spy == []


def test_ome_zarr_read_region_over_budget_refused_before_reads(
    tmp_path, zarr_read_spy, low_budget
):
    shape = (8, 8)
    chunks = (2, 2)
    data = np.arange(64, dtype=np.uint16).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / "region-budget.ome.zarr",
        data,
        layout="yx",
        version="0.5",
        pixel_size=[0.25, 0.25],
        unit=["micrometer", "micrometer"],
        chunks=chunks,
    )
    low_budget(40)
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert zarr_read_spy == []

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.read_region((slice(0, 8), slice(0, 8)))
    assert exc_info.value.task_name == "import_image_task"
    assert "budget" in exc_info.value.reason
    assert zarr_read_spy == []

    region = reader.read_region((slice(0, 2), slice(0, 2)))
    np.testing.assert_array_equal(region, data[0:2, 0:2])
    assert len(zarr_read_spy) == 1


@pytest.mark.parametrize(
    "chunks,shards,unit_label,unit_shape",
    [
        ((2, 2), None, "chunk", (2, 2)),
        ((2, 2), (4, 4), "shard", (4, 4)),
    ],
)
def test_ome_zarr_read_region_rechecks_current_storage_budget_before_reads(
    tmp_path, zarr_read_spy, low_budget, chunks, shards, unit_label, unit_shape
):
    shape = (8, 8)
    data = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / f"region-storage-{unit_label}.ome.zarr",
        data,
        layout="yx",
        version="0.5",
        pixel_size=[0.25, 0.25],
        unit=["micrometer", "micrometer"],
        chunks=chunks,
        shards=shards,
    )
    storage_bytes = int(np.prod(unit_shape)) * np.dtype("uint16").itemsize
    low_budget(storage_bytes)
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert zarr_read_spy == []

    # A tiny selection still needs the whole decoded storage unit, so lowering
    # the budget below that unit must refuse before any read.
    low_budget(storage_bytes - 1)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.read_region((slice(0, 1), slice(0, 1)))
    assert exc_info.value.task_name == "import_image_task"
    assert unit_label in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert zarr_read_spy == []

    with pytest.raises(StreamingUnsupportedError) as lazy_exc:
        reader.lazy_array()
    assert unit_label in lazy_exc.value.reason
    assert "budget" in lazy_exc.value.reason
    assert zarr_read_spy == []


def test_ome_zarr_chunk_override_validation_like_hdf5(
    tmp_path, zarr_read_spy, low_budget
):
    data = np.arange(8 * 8, dtype=np.uint16).reshape(8, 8)
    path = write_ome_zarr_image(
        tmp_path / "overrides.ome.zarr",
        data,
        layout="yx",
        version="0.5",
        pixel_size=[0.25, 0.25],
        unit=["micrometer", "micrometer"],
        chunks=(2, 2),
    )
    low_budget(40)
    reader = open_streaming_reader(path, task_name="import_image_task")

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(8, 8))
    assert exc_info.value.task_name == "import_image_task"
    assert "budget" in exc_info.value.reason
    assert zarr_read_spy == []

    data3d = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
    path3d = write_ome_zarr_image(
        tmp_path / "overrides3d.ome.zarr",
        data3d,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer", "micrometer", "micrometer"],
        chunks=(2, 2, 4),
    )
    low_budget(2000)
    reader3d = open_streaming_reader(path3d, task_name="import_image_task")
    for chunks in [(3, 2, 4), (2, 3, 4), (2, 2, 8)]:
        with pytest.raises(StreamingUnsupportedError) as span_exc:
            reader3d.lazy_array(chunks=chunks)
        assert span_exc.value.task_name == "import_image_task"
        assert "storage chunk" in span_exc.value.reason
    assert zarr_read_spy == []

    lazy = reader3d.lazy_array(chunks=(1, 1, 2))
    assert zarr_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), data3d)
    assert all(
        _slice_length(selection, data3d.shape) <= (1, 1, 2)
        for _path, _array_path, selection in zarr_read_spy
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/input.ome.zarr",
        "http://example.com/input.ome.zarr",
        "s3://bucket/input.zarr",
    ],
)
def test_non_local_zarr_stores_refused_before_reads(url, zarr_read_spy):
    with streaming_mode(True), pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(url, task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "local" in exc_info.value.reason
    assert url in exc_info.value.reason
    assert zarr_read_spy == []


def test_invalid_and_missing_stores_refused_before_reads(tmp_path, zarr_read_spy):
    with pytest.raises(StreamingUnsupportedError) as missing:
        open_streaming_reader(
            tmp_path / "missing.ome.zarr", task_name="import_image_task"
        )
    assert "not found" in missing.value.reason

    invalid = tmp_path / "invalid.ome.zarr"
    group = zarr.open_group(store=str(invalid), mode="w", zarr_format=3)
    group.create_array("s0", data=np.zeros((4, 4), dtype=np.uint16))
    with pytest.raises(StreamingUnsupportedError) as invalid_exc:
        open_streaming_reader(invalid, task_name="import_image_task")
    assert invalid_exc.value.task_name == "import_image_task"
    assert "OME-Zarr" in invalid_exc.value.reason

    malformed = tmp_path / "malformed.ome.zarr"
    group = zarr.open_group(store=str(malformed), mode="w", zarr_format=3)
    group.create_array("s0", data=np.zeros((4, 4), dtype=np.uint16))
    group.attrs["multiscales"] = [{"version": "0.5"}]
    with pytest.raises(StreamingUnsupportedError) as malformed_exc:
        open_streaming_reader(malformed, task_name="import_image_task")
    assert malformed_exc.value.task_name == "import_image_task"
    assert "OME-Zarr" in malformed_exc.value.reason

    not_zarr = tmp_path / "not-a-store.zarr"
    not_zarr.write_bytes(b"plain file")
    with pytest.raises(StreamingUnsupportedError) as file_exc:
        open_streaming_reader(not_zarr, task_name="import_image_task")
    assert file_exc.value.task_name == "import_image_task"
    assert zarr_read_spy == []


def test_unsupported_ngff_version_and_bad_key_refused_before_reads(
    tmp_path, zarr_read_spy
):
    unsupported = tmp_path / "v06.ome.zarr"
    root = zarr.open_group(store=str(unsupported), mode="w", zarr_format=3)
    array = root.create_array(
        "s0", data=np.zeros((4, 5, 6), dtype=np.uint16), chunks=(2, 2, 3)
    )
    del array
    scale = Scale.from_lists(
        "zyx", shape=(4, 5, 6), pixel_size=[0.5, 0.25, 0.25], unit=["micrometer"] * 3
    )
    root.attrs.update(
        OmeZarrGroup.from_single(
            Multiscale.from_single(scale, scale_key="s0")
        ).to_attrs(version="0.6")
    )
    with pytest.raises(StreamingUnsupportedError) as version_exc:
        open_streaming_reader(unsupported, task_name="import_image_task")
    assert version_exc.value.task_name == "import_image_task"
    assert "version" in version_exc.value.reason
    assert "0.6" in version_exc.value.reason
    assert zarr_read_spy == []

    valid = write_ome_zarr_image(
        tmp_path / "valid.ome.zarr",
        np.zeros((4, 5, 6), dtype=np.uint16),
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer"] * 3,
        chunks=(2, 2, 3),
        key="raw",
    )
    with pytest.raises(StreamingUnsupportedError) as key_exc:
        open_streaming_reader(valid, key="missing", task_name="import_image_task")
    assert key_exc.value.task_name == "import_image_task"
    assert "missing" in key_exc.value.reason
    assert zarr_read_spy == []


@pytest.mark.parametrize("location", ["root", "nested"])
def test_malformed_ngff_store_named_dot_zarr_refused_before_reads(
    tmp_path, zarr_read_spy, location
):
    path = tmp_path / f"malformed-ngff-{location}.zarr"
    root = zarr.open_group(store=str(path), mode="w", zarr_format=3)
    target = root if location == "root" else root.require_group("raw")
    target.create_array("s0", data=np.zeros((4, 5), dtype=np.uint16))
    target.attrs["multiscales"] = [{"version": "0.5"}]
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(path, task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "OME-Zarr" in exc_info.value.reason
    assert zarr_read_spy == []


def test_labels_marker_store_named_dot_zarr_refused_before_reads(
    tmp_path, zarr_read_spy
):
    path = tmp_path / "labels-marker.zarr"
    root = zarr.open_group(store=str(path), mode="w", zarr_format=3)
    root.require_group("raw").require_group("labels").attrs["labels"] = ["segmentation"]
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(path, task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "OME-Zarr" in exc_info.value.reason
    assert zarr_read_spy == []


def test_ome_zarr_dimension_names_matching_axes_accepted(tmp_path, zarr_read_spy):
    shape = (4, 5, 6)
    data = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / "dimension-names-ok.ome.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer"] * 3,
        chunks=(2, 2, 3),
        dimension_names=("z", "y", "x"),
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert reader.metadata.axis_order == "ZYX"
    assert zarr_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)


@pytest.mark.parametrize("mismatch", ["order", "length"])
def test_ome_zarr_dimension_names_mismatch_refused_before_reads(
    tmp_path, zarr_read_spy, mismatch
):
    shape = (4, 5, 6)
    data = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / f"dimension-names-{mismatch}.ome.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer"] * 3,
        chunks=(2, 2, 3),
        dimension_names=("z", "x", "y") if mismatch == "order" else ("z", "y", "x"),
    )
    if mismatch == "length":
        root = zarr.open_group(store=str(path), mode="a")
        attrs = dict(root.attrs)
        ome = dict(attrs["ome"])
        multiscales = [dict(ms) for ms in ome["multiscales"]]
        multiscales[0]["axes"] = multiscales[0]["axes"][:-1]
        ome["multiscales"] = multiscales
        attrs["ome"] = ome
        root.attrs.clear()
        root.attrs.update(attrs)
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        open_streaming_reader(path, task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "dimension_names" in exc_info.value.reason
    assert "axes" in exc_info.value.reason
    assert zarr_read_spy == []


def test_ome_metadata_store_named_dot_zarr_routes_to_ome_reader(
    tmp_path, zarr_read_spy
):
    data = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    path = write_ome_zarr_image(
        tmp_path / "named.zarr",
        data,
        layout="zyx",
        version="0.5",
        pixel_size=[0.5, 0.25, 0.25],
        unit=["micrometer"] * 3,
        chunks=(2, 2, 3),
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert reader.ngff_version == "0.5"
    assert reader.metadata.axis_order == "ZYX"
    assert zarr_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)


def test_ome_zarr_time_axis_without_unit_reports_unknown_spacing(
    tmp_path, zarr_read_spy
):
    shape = (3, 4, 5)
    data = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
    path = write_ome_zarr_image(
        tmp_path / "unknown-t-spacing.ome.zarr",
        data,
        layout="tyx",
        version="0.5",
        pixel_size=[1.0, 0.5, 0.25],
        unit=["", "micrometer", "micrometer"],
        chunks=(1, 2, 2),
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert reader.metadata.axis_order == "TYX"
    assert reader.metadata.t_spacing is None
    assert reader.metadata.t_unit == "s"
    assert zarr_read_spy == []
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)


def test_native_zarr_v2_streaming_reader_metadata_and_bounded_reads(
    tmp_path, zarr_read_spy
):
    data = np.arange(3 * 4 * 5 * 6, dtype=np.uint16).reshape(3, 4, 5, 6)
    path = write_native_zarr(
        tmp_path / "native-v2.zarr",
        data,
        key="nested/raw",
        chunks=(1, 2, 2, 3),
        axis_order="TZYX",
        voxel_size=(0.5, 0.25, 0.25),
        t_spacing=1.5,
        zarr_format=2,
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert isinstance(reader, zarr_streaming.NativeZarrStreamingReader)
    assert reader.key == "nested/raw"
    assert reader.metadata.shape == data.shape
    assert reader.metadata.dtype == np.dtype("uint16")
    assert reader.metadata.axis_order == "TZYX"
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.25))
    assert reader.metadata.t_spacing == 1.5
    assert reader.storage_chunk_shape == (1, 2, 2, 3)
    assert zarr_read_spy == []
    lazy = reader.lazy_array()
    np.testing.assert_array_equal(lazy.compute(), data)
    assert zarr_read_spy
    assert all(
        not _is_full_region(selection, data.shape)
        and _slice_length(selection, data.shape) <= (1, 2, 2, 3)
        for _path, _array_path, selection in zarr_read_spy
    )


def test_native_zarr_invalid_array_metadata_refused_before_reads(
    tmp_path, zarr_read_spy
):
    scalar_path = tmp_path / "scalar.zarr"
    scalar_root = zarr.open_group(store=str(scalar_path), mode="w", zarr_format=3)
    scalar_root.require_group("raw").create_array("s0", shape=(), dtype="uint16")
    with pytest.raises(StreamingUnsupportedError) as scalar_exc:
        open_streaming_reader(scalar_path, task_name="import_image_task")
    assert scalar_exc.value.task_name == "import_image_task"
    assert "scalar" in scalar_exc.value.reason
    assert zarr_read_spy == []

    text_path = tmp_path / "text.zarr"
    text_root = zarr.open_group(store=str(text_path), mode="w", zarr_format=2)
    text_root.require_group("raw").create_array(
        "s0", data=np.full((2, 2), "x", dtype="U4")
    )
    with pytest.raises(StreamingUnsupportedError) as dtype_exc:
        open_streaming_reader(text_path, task_name="import_image_task")
    assert dtype_exc.value.task_name == "import_image_task"
    assert "dtype" in dtype_exc.value.reason
    assert "numeric" in dtype_exc.value.reason
    assert zarr_read_spy == []


def test_native_zarr_streaming_reader_metadata_and_bounded_reads(
    tmp_path, zarr_read_spy
):
    data = np.arange(3 * 4 * 5 * 6, dtype=np.uint16).reshape(3, 4, 5, 6)
    path = write_native_zarr(
        tmp_path / "native.zarr",
        data,
        key="nested/raw",
        chunks=(1, 2, 2, 3),
        axis_order="TZYX",
        voxel_size=(0.5, 0.25, 0.25),
        t_spacing=1.5,
    )
    reader = open_streaming_reader(path, task_name="import_image_task")
    assert isinstance(reader, zarr_streaming.NativeZarrStreamingReader)
    assert reader.key == "nested/raw"
    assert reader.metadata.shape == data.shape
    assert reader.metadata.axis_order == "TZYX"
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(0.5, 0.25, 0.25))
    assert reader.metadata.t_spacing == 1.5
    assert reader.metadata.t_unit == "s"
    assert reader.metadata.is_label is False
    assert reader.storage_chunk_shape == (1, 2, 2, 3)
    assert zarr_read_spy == []
    lazy = reader.lazy_array()
    assert zarr_read_spy == []
    np.testing.assert_array_equal(lazy.compute(), data)
    assert zarr_read_spy
    assert all(
        not _is_full_region(selection, data.shape)
        and _slice_length(selection, data.shape) <= (1, 2, 2, 3)
        for _path, _array_path, selection in zarr_read_spy
    )
