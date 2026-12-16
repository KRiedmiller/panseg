import gc
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest

import panseg.io.h5 as h5_module
from panseg.core.streaming import StreamingUnsupportedError
from panseg.io.h5 import H5StreamingReader, H5StreamingWriter
from panseg.io.voxelsize import VoxelSize


def _write_dataset(
    path,
    data,
    key="raw",
    *,
    chunks=None,
    axis_order="ZYX",
    voxel_size=(0.5, 0.25, 0.25),
    t_spacing=None,
    **create_kwargs,
):
    data = np.asarray(data)
    with h5py.File(path, "w") as h5_file:
        if "/" in key:
            group_path, name = key.rsplit("/", 1)
            group = h5_file.require_group(group_path)
        else:
            group, name = h5_file, key
        dataset = group.create_dataset(name, data=data, chunks=chunks, **create_kwargs)
        if axis_order is not None:
            dataset.attrs["axis_order"] = axis_order
        if voxel_size is not None:
            dataset.attrs["element_size_um"] = voxel_size
        if t_spacing is not None:
            dataset.attrs["t_spacing"] = t_spacing
            dataset.attrs["t_spacing_unit"] = "s"
    return path


@pytest.fixture
def h5_read_spy(monkeypatch):
    calls = []
    original = h5_module.read_h5_region

    def spy(path, key, selection):
        calls.append((path, key, selection))
        return original(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy)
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


def test_contiguous_reader_metadata_zero_reads_and_bounded_blocks(
    tmp_path, h5_read_spy
):
    data = np.arange(5 * 6 * 8, dtype=np.uint16).reshape(5, 6, 8)
    path = _write_dataset(
        tmp_path / "input.h5",
        data,
        key="group/sub/raw",
        axis_order="ZYX",
        voxel_size=(0.75, 0.5, 0.25),
    )

    reader = H5StreamingReader(path, "group/sub/raw", task_name="import_image_task")
    assert reader.metadata.shape == data.shape
    assert reader.metadata.dtype == np.dtype("uint16")
    assert reader.metadata.axis_order == "ZYX"
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(0.75, 0.5, 0.25))
    assert reader.metadata.t_spacing is None
    assert reader.is_chunked is False
    assert reader.storage_chunk_shape is None
    assert reader.layout == "ZYX"
    assert h5_read_spy == []

    lazy = reader.lazy_array()
    assert lazy.shape == data.shape
    assert lazy.dtype == np.dtype("uint16")
    assert h5_read_spy == []

    np.testing.assert_array_equal(lazy.compute(), data)
    assert len(h5_read_spy) > 1
    assert all(
        not _is_full_region(selection, data.shape)
        for _path, _key, selection in h5_read_spy
    )
    assert all(
        tuple(selection_lengths) <= tuple(data.shape)
        for selection_lengths in (
            _slice_length(selection, data.shape)
            for _path, _key, selection in h5_read_spy
        )
    )


@pytest.mark.parametrize(
    "chunks",
    [
        (2, 3, 4),  # uneven against shape (5, 7, 9)
        (1, 4, 5),
    ],
)
def test_chunked_reader_aligned_and_uneven_blocks(tmp_path, h5_read_spy, chunks):
    data = np.arange(5 * 7 * 9, dtype=np.int16).reshape(5, 7, 9)
    path = _write_dataset(
        tmp_path / "chunked.h5", data, chunks=chunks, axis_order="ZYX"
    )

    reader = H5StreamingReader(path, "raw")
    assert reader.is_chunked is True
    assert reader.storage_chunk_shape == chunks
    assert reader.read_chunk_shape == tuple(
        min(extent, chunk) for extent, chunk in zip(data.shape, chunks)
    )
    lazy = reader.lazy_array()
    assert h5_read_spy == []
    np.testing.assert_array_equal(lazy[...].compute(), data)

    assert h5_read_spy
    for _path, _key, selection in h5_read_spy:
        lengths = _slice_length(selection, data.shape)
        assert all(
            length <= min(extent, chunk)
            for length, extent, chunk in zip(lengths, data.shape, chunks)
        )
        assert not _is_full_region(selection, data.shape)


@pytest.mark.parametrize(
    "create_kwargs",
    [
        {"compression": "gzip"},
        {"compression": "lzf"},
        {"compression": "gzip", "shuffle": True, "fletcher32": True},
    ],
)
def test_chunked_reader_accepts_supported_filters(tmp_path, create_kwargs):
    data = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    path = _write_dataset(
        tmp_path / "filtered.h5", data, chunks=(2, 2, 3), **create_kwargs
    )

    reader = H5StreamingReader(path, "raw")
    assert reader.is_chunked
    assert reader.filters
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)


def test_chunked_reader_refuses_chunk_over_budget_before_reads(
    tmp_path, low_budget, h5_read_spy
):
    data = np.zeros((4, 5, 6), dtype=np.uint16)
    path = _write_dataset(tmp_path / "bigchunk.h5", data, chunks=(2, 3, 4))
    chunk_bytes = 2 * 3 * 4 * np.dtype("uint16").itemsize
    low_budget(chunk_bytes - 1)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        H5StreamingReader(path, "raw", task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "chunk" in exc_info.value.reason
    assert "budget" in exc_info.value.reason
    assert h5_read_spy == []


def test_chunked_reader_refuses_unsupported_filter_before_reads(tmp_path, h5_read_spy):
    data = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    path = _write_dataset(
        tmp_path / "szip.h5", data, chunks=(2, 2, 3), compression="szip"
    )

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        H5StreamingReader(path, "raw", task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "filter" in exc_info.value.reason
    assert h5_read_spy == []


def test_reader_refuses_virtual_layout_before_reads(tmp_path, h5_read_spy):
    source_path = tmp_path / "source.h5"
    with h5py.File(source_path, "w") as h5_file:
        h5_file.create_dataset(
            "source", data=np.arange(16, dtype=np.float32).reshape(4, 4)
        )
    path = tmp_path / "virtual.h5"
    with h5py.File(path, "w", libver="latest") as h5_file:
        layout = h5py.VirtualLayout(shape=(4, 4), dtype="float32")
        layout[:] = h5py.VirtualSource(source_path, "source", shape=(4, 4))
        h5_file.create_virtual_dataset("raw", layout)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        H5StreamingReader(path, "raw", task_name="import_image_task")
    assert "virtual" in exc_info.value.reason
    assert h5_read_spy == []


def test_reader_refuses_resizable_unlimited_dataset_before_reads(tmp_path, h5_read_spy):
    path = tmp_path / "unlimited.h5"
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset(
            "raw",
            data=np.zeros((5, 4), dtype=np.uint16),
            chunks=(2, 4),
            maxshape=(None, 4),
        )
        dataset.attrs["axis_order"] = "YX"

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        H5StreamingReader(path, "raw", task_name="import_image_task")
    assert exc_info.value.task_name == "import_image_task"
    assert "resizable" in exc_info.value.reason
    assert "(None, 4)" in exc_info.value.reason
    assert h5_read_spy == []


def test_reader_refuses_zero_extent_dataset_before_reads(tmp_path, h5_read_spy):
    path = tmp_path / "empty.h5"
    with h5py.File(path, "w") as h5_file:
        dataset = h5_file.create_dataset("raw", shape=(0, 4), dtype=np.uint16)
        dataset.attrs["axis_order"] = "YX"

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        H5StreamingReader(path, "raw", task_name="import_image_task")
    assert "positive extents" in exc_info.value.reason
    assert h5_read_spy == []


def test_chunked_reader_refuses_spanning_chunk_override_before_reads(
    tmp_path, h5_read_spy
):
    data = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
    path = _write_dataset(tmp_path / "chunked.h5", data, chunks=(2, 3, 4))
    reader = H5StreamingReader(path, "raw", task_name="import_image_task")

    for chunks in [(3, 3, 4), (2, 5, 4), (2, 3, 8)]:
        with pytest.raises(StreamingUnsupportedError) as exc_info:
            reader.lazy_array(chunks=chunks)
        assert exc_info.value.task_name == "import_image_task"
        assert "storage chunk" in exc_info.value.reason
        assert h5_read_spy == []

    # A finer grid contained in storage chunks stays bounded and readable.
    lazy = reader.lazy_array(chunks=(1, 1, 2))
    np.testing.assert_array_equal(lazy.compute(), data)
    assert all(
        _slice_length(selection, data.shape) <= (1, 1, 2)
        for _path, _key, selection in h5_read_spy
    )


def test_contiguous_reader_refuses_over_budget_chunk_override_before_reads(
    tmp_path, h5_read_spy, low_budget
):
    data = np.arange(8 * 8, dtype=np.uint16).reshape(8, 8)
    path = _write_dataset(
        tmp_path / "contiguous.h5", data, chunks=None, axis_order="YX"
    )
    low_budget(40)
    reader = H5StreamingReader(path, "raw", task_name="import_image_task")

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        reader.lazy_array(chunks=(8, 8))
    assert exc_info.value.task_name == "import_image_task"
    assert "budget" in exc_info.value.reason
    assert h5_read_spy == []

    lazy = reader.lazy_array(chunks=(2, 2))
    np.testing.assert_array_equal(lazy.compute(), data)
    assert all(
        _slice_length(selection, data.shape) <= (2, 2)
        for _path, _key, selection in h5_read_spy
    )


def test_reader_metadata_time_attrs_and_axis_layout_resolution(tmp_path):
    data = np.zeros((2, 3, 4, 5), dtype=np.float32)
    with_metadata = _write_dataset(
        tmp_path / "metadata.h5",
        data,
        key="raw",
        chunks=(1, 2, 2, 2),
        axis_order="TZYX",
        voxel_size=(1.0, 0.5, 0.25),
        t_spacing=2.5,
    )

    reader = H5StreamingReader(with_metadata, "raw")
    assert reader.metadata.axis_order == "TZYX"
    assert reader.metadata.t_spacing == 2.5
    assert reader.metadata.t_unit == "s"
    assert reader.metadata.voxel_size == VoxelSize(voxels_size=(1.0, 0.5, 0.25))
    assert reader.resolve_layout() == "TZYX"
    assert reader.resolve_layout("TZYX") == "TZYX"
    with pytest.raises(StreamingUnsupportedError, match="incompatible"):
        reader.resolve_layout("ZYX")

    without_metadata = _write_dataset(
        tmp_path / "noaxis.h5", data, key="raw", axis_order=None
    )
    reader_without_metadata = H5StreamingReader(without_metadata, "raw")
    assert reader_without_metadata.metadata.axis_order is None
    assert reader_without_metadata.layout is None
    with pytest.raises(StreamingUnsupportedError, match="ambiguous"):
        reader_without_metadata.resolve_layout()
    assert reader_without_metadata.resolve_layout("TZYX") == "TZYX"


def test_reader_key_none_resolves_nested_single_dataset(tmp_path):
    data = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    path = _write_dataset(
        tmp_path / "nested.h5", data, key="outer/inner/volume", axis_order="ZYX"
    )

    reader = H5StreamingReader(path)
    assert reader.key == "outer/inner/volume"
    np.testing.assert_array_equal(reader.lazy_array().compute(), data)


def test_delayed_reads_reopen_by_path_and_key_without_live_handle(tmp_path):
    data = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
    path = _write_dataset(
        tmp_path / "delayed.h5", data, chunks=(2, 3, 4), axis_order="ZYX"
    )

    reader = H5StreamingReader(path, "raw")
    lazy = reader.lazy_array()

    # The graph is plain picklable delayed work: block tasks only capture the
    # path, dataset key and selection, never live h5py handles.
    task_values = list(lazy.__dask_graph__().to_dict().values())

    def _contains_h5_handle(value):
        if isinstance(value, (h5py.Dataset, h5py.File)):
            return True
        if isinstance(value, (tuple, list)):
            return any(_contains_h5_handle(item) for item in value)
        return False

    read_tasks = [
        task
        for task in task_values
        if getattr(task, "func", None) is h5_module.read_h5_region
    ]
    assert read_tasks
    for task in task_values:
        assert not _contains_h5_handle(getattr(task, "args", task))
    for task in read_tasks:
        assert str(path) in task.args
        assert "raw" in task.args
    assert "Dataset" not in repr(lazy.dask)
    assert len(pickle.dumps(lazy)) > 0

    reader.close()
    del reader
    gc.collect()

    restored = pickle.loads(pickle.dumps(lazy))
    np.testing.assert_array_equal(restored[:2, :3, :4].compute(), data[:2, :3, :4])

    # Closing an unrelated live handle does not invalidate the delayed graph.
    with h5py.File(path, "r") as live_handle:
        assert isinstance(live_handle["raw"], h5py.Dataset)
    np.testing.assert_array_equal(restored.compute(), data)


def test_writer_requires_fresh_destination_even_for_unused_key(tmp_path):
    destination = tmp_path / "existing.h5"
    original_bytes = b"existing-file-contents"
    destination.write_bytes(original_bytes)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        H5StreamingWriter(
            destination,
            "unused",
            shape=(4, 6),
            dtype="uint16",
            task_name="export_image_task",
        )
    assert exc_info.value.task_name == "export_image_task"
    assert "fresh destination" in exc_info.value.reason
    assert destination.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [destination]


def test_writer_stages_privately_and_publishes_only_on_commit(tmp_path):
    destination = tmp_path / "staged.h5"
    voxel_size = VoxelSize(voxels_size=(0.5, 0.25, 0.25))
    data = np.arange(6 * 8, dtype=np.uint16).reshape(6, 8)
    writer = H5StreamingWriter(
        destination,
        "group/raw",
        shape=data.shape,
        dtype="uint16",
        voxel_size=voxel_size,
        axis_order="YX",
        t_spacing=2.0,
        t_spacing_unit="s",
    )
    assert destination.exists() is False
    assert writer.chunk_shape == (3, 4)

    writer.open()
    assert destination.exists() is False
    assert writer.staging_path is not None
    assert writer.staging_path.exists()
    assert writer.staging_path != destination

    from panseg.io.adapters import iter_chunk_regions

    for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
        writer.write_region(selection, data[selection])
    assert destination.exists() is False
    writer.commit()
    assert destination.exists() is True
    assert not writer.staging_path or not writer.staging_path.exists()
    assert list(tmp_path.iterdir()) == [destination]

    with h5py.File(destination, "r") as h5_file:
        dataset = h5_file["group/raw"]
        assert dataset.chunks is not None
        assert dataset.compression is not None
        np.testing.assert_array_equal(dataset[...], data)
        assert dataset.attrs["axis_order"] == "YX"
        np.testing.assert_array_equal(
            dataset.attrs["element_size_um"], [0.5, 0.25, 0.25]
        )
        # No T axis: timing attrs are not written, matching eager create_h5.
        assert "t_spacing" not in dataset.attrs


def test_writer_abort_cleans_staging_without_publishing(tmp_path):
    destination = tmp_path / "aborted.h5"
    writer = H5StreamingWriter(
        destination,
        "raw",
        shape=(4, 6),
        dtype="uint16",
    )
    writer.open()
    assert writer.staging_path is not None
    staging_path = writer.staging_path
    writer.write_region((slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16))
    writer.abort()
    assert destination.exists() is False
    assert not staging_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_commit_refuses_destination_that_appears_after_open(tmp_path):
    destination = tmp_path / "race.h5"
    writer = H5StreamingWriter(
        destination,
        "raw",
        shape=(4, 6),
        dtype="uint16",
    )
    writer.open()
    writer.write_region((slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16))
    destination.write_bytes(b"appeared")
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        writer.commit()
    writer.abort()
    assert destination.read_bytes() == b"appeared"
    assert list(tmp_path.iterdir()) == [destination]


def test_writer_context_manager_opens_and_publishes(tmp_path):
    from panseg.io.adapters import iter_chunk_regions

    destination = tmp_path / "context.h5"
    data = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6)
    writer = H5StreamingWriter(destination, "raw", shape=data.shape, dtype="uint16")

    with writer as opened:
        assert opened is writer
        assert writer.is_open
        assert writer.staging_path is not None
        assert writer.staging_path.exists()
        assert not destination.exists()
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            writer.write_region(selection, data[selection])

    assert destination.exists()
    assert writer.staging_path is None
    with h5py.File(destination, "r") as h5_file:
        np.testing.assert_array_equal(h5_file["raw"][...], data)


def test_writer_context_manager_aborts_on_exception(tmp_path):
    destination = tmp_path / "aborted_context.h5"
    writer = H5StreamingWriter(destination, "raw", shape=(4, 6), dtype="uint16")
    staging = []

    with pytest.raises(RuntimeError, match="boom"):
        with writer:
            staging.append(writer.staging_path)
            assert writer.is_open
            writer.write_region(
                (slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16)
            )
            raise RuntimeError("boom")

    assert staging and staging[0] is not None
    assert not staging[0].exists()
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_publishes_with_normal_umask_permissions(tmp_path):
    from panseg.io.adapters import iter_chunk_regions

    probe = tmp_path / "permission_probe.txt"
    probe.write_bytes(b"probe")
    expected_mode = probe.stat().st_mode & 0o777
    destination = tmp_path / "permissions.h5"
    writer = H5StreamingWriter(destination, "raw", shape=(4, 6), dtype="uint16")

    with writer:
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            writer.write_region(
                selection, np.zeros(writer.shape, dtype=np.uint16)[selection]
            )

    assert destination.exists()
    assert destination.stat().st_mode & 0o777 == expected_mode


def test_writer_context_manager_retries_staging_unlink_on_success(
    tmp_path, monkeypatch
):
    from panseg.io.adapters import iter_chunk_regions

    destination = tmp_path / "staging_retry.h5"
    writer = H5StreamingWriter(destination, "raw", shape=(4, 6), dtype="uint16")
    staging = []
    failures = []
    real_unlink = Path.unlink

    def flaky_unlink(self, *args, **kwargs):
        if staging and self == staging[0] and not failures:
            failures.append(self)
            raise OSError("staging busy")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    with writer:
        staging.append(writer.staging_path)
        assert staging[0] is not None
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            writer.write_region(
                selection, np.zeros(writer.shape, dtype=np.uint16)[selection]
            )

    assert failures == [staging[0]]
    assert destination.exists()
    assert writer.staging_path is None
    assert not staging[0].exists()
    assert list(tmp_path.iterdir()) == [destination]


def test_writer_retries_staging_name_collision(tmp_path, monkeypatch):
    destination = tmp_path / "collision.h5"
    occupied = tmp_path / ".collision.h5.collision.staging"
    occupied.write_bytes(b"keep")
    tokens = iter(["collision", "fresh"])
    monkeypatch.setattr(h5_module.secrets, "token_hex", lambda _n: next(tokens))

    writer = H5StreamingWriter(destination, "raw", shape=(4, 6), dtype="uint16")
    writer.open()
    assert writer.staging_path == tmp_path / ".collision.h5.fresh.staging"
    assert occupied.read_bytes() == b"keep"

    writer.abort()
    assert occupied.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [occupied]


def test_writer_staging_unlink_failure_can_be_retried_by_abort(tmp_path, monkeypatch):
    from panseg.io.adapters import iter_chunk_regions

    destination = tmp_path / "staging.h5"
    writer = H5StreamingWriter(destination, "raw", shape=(4, 6), dtype="uint16")
    writer.open()
    staging = writer.staging_path
    assert staging is not None
    real_unlink = Path.unlink
    failures = []

    def flaky_unlink(self, *args, **kwargs):
        if self == staging and not failures:
            failures.append(self)
            raise OSError("staging busy")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
        writer.write_region(
            selection, np.zeros(writer.shape, dtype=np.uint16)[selection]
        )
    writer.commit()

    assert failures == [staging]
    assert destination.exists()
    assert writer.staging_path == staging
    assert staging.exists()

    writer.abort()
    assert not staging.exists()
    assert destination.exists()
    assert list(tmp_path.iterdir()) == [destination]
