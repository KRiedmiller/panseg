"""Adapter-level tests for the streaming OME-Zarr 0.5 writer."""

import errno
import os

import numpy as np
import pytest
import zarr

import panseg.io.ome_zarr_writer as writer_module
from panseg.core.streaming import StreamingUnsupportedError
from panseg.io.adapters import (
    DestinationMetadata,
    create_streaming_writer,
    get_streaming_writer_spec,
    iter_chunk_regions,
    streaming_export_formats,
)
from panseg.io.ome_zarr import list_ome_zarr_keys, load_ome_zarr
from panseg.io.ome_zarr_writer import OmeZarrStreamingWriter, OmeZarrWriter
from panseg.io.voxelsize import VoxelSize


def _writer_kwargs(path, key="raw", **overrides):
    kwargs = {
        "path": path,
        "key": key,
        "shape": (4, 6),
        "dtype": "uint16",
        "voxel_size": VoxelSize(voxels_size=(0.5, 0.25, 0.25)),
        "axis_order": "YX",
        "t_spacing": None,
        "t_spacing_unit": "s",
        "semantic_type": "raw",
        "image_type": "image",
        "label_name": None,
        "format_extras": {},
    }
    kwargs.update(overrides)
    return kwargs


def test_ome_zarr_writer_is_registered_for_compound_suffix():
    spec = get_streaming_writer_spec("ome.zarr")
    assert spec is not None
    assert spec.factory is OmeZarrStreamingWriter
    assert "ome.zarr" in streaming_export_formats()
    assert OmeZarrWriter is OmeZarrStreamingWriter


def test_writer_factory_receives_destination_metadata_and_label_extras(tmp_path):
    writer = create_streaming_writer(
        "ome.zarr",
        task_name="export_image_task",
        **_writer_kwargs(
            tmp_path / "out.ome.zarr",
            key="raw",
            shape=(3, 4, 5),
            dtype="uint16",
            axis_order="ZYX",
            semantic_type="segmentation",
            image_type="labels",
            label_name="segmentation",
            format_extras={"label_name": "segmentation"},
        ),
    )
    assert isinstance(writer, OmeZarrStreamingWriter)
    assert writer.destination == DestinationMetadata(
        path=tmp_path / "out.ome.zarr",
        key="raw",
        shape=(3, 4, 5),
        dtype=np.dtype("uint16"),
        voxel_size=VoxelSize(voxels_size=(0.5, 0.25, 0.25)),
        axis_order="ZYX",
        semantic_type="segmentation",
        image_type="labels",
        label_name="segmentation",
        format_extras={"label_name": "segmentation"},
    )
    assert writer.semantic_type == "segmentation"
    assert writer.image_type == "labels"
    assert writer.label_name == "segmentation"
    assert not writer.path.exists()


@pytest.mark.parametrize(
    "overrides,reason_fragment",
    [
        ({"key": None}, "Key is required"),
        ({"key": ""}, "Key is required"),
        ({"axis_order": None}, "Axis order is required"),
        ({"axis_order": "XYZ"}, "not a valid OME-Zarr layout"),
        (
            {"dtype": "float32", "label_name": "segmentation"},
            "integer dtype",
        ),
        ({"shape": (0, 6)}, "positive extents"),
        ({"chunk_shape": (2, 2, 2)}, "chunk_shape"),
    ],
)
def test_writer_refuses_invalid_metadata_before_filesystem_changes(
    tmp_path, overrides, reason_fragment
):
    destination = tmp_path / "out.ome.zarr"
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        OmeZarrStreamingWriter(
            task_name="export_image_task",
            **_writer_kwargs(destination, **overrides),
        )
    assert exc_info.value.task_name == "export_image_task"
    assert reason_fragment.lower() in exc_info.value.reason.lower()
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_refuses_existing_store_even_for_unused_key(tmp_path):
    destination = tmp_path / "existing.ome.zarr"
    destination.mkdir()
    marker = destination / "marker.txt"
    marker.write_bytes(b"existing-store")
    before = sorted(
        (path.relative_to(destination), path.read_bytes())
        for path in destination.rglob("*")
        if path.is_file()
    )

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        OmeZarrStreamingWriter(
            task_name="export_image_task",
            **_writer_kwargs(destination, key="unused"),
        )
    assert exc_info.value.task_name == "export_image_task"
    assert "fresh destination" in exc_info.value.reason
    after = sorted(
        (path.relative_to(destination), path.read_bytes())
        for path in destination.rglob("*")
        if path.is_file()
    )
    assert after == before
    assert list(tmp_path.iterdir()) == [destination]


def test_writer_refuses_symlink_destination(tmp_path):
    real = tmp_path / "real.ome.zarr"
    real.mkdir()
    destination = tmp_path / "link.ome.zarr"
    destination.symlink_to(real, target_is_directory=True)

    with pytest.raises(StreamingUnsupportedError, match="fresh destination"):
        OmeZarrStreamingWriter(**_writer_kwargs(destination))


def test_writer_stages_privately_and_publishes_only_on_commit(tmp_path):
    destination = tmp_path / "staged.ome.zarr"
    data = np.arange(6 * 8, dtype=np.uint16).reshape(6, 8)
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination, shape=data.shape))
    assert destination.exists() is False
    assert writer.chunk_shape == (3, 4)

    writer.open()
    assert destination.exists() is False
    assert writer.is_open
    assert writer.staging_path is not None
    assert writer.staging_path.exists()
    assert writer.staging_path != destination
    assert list(tmp_path.iterdir()) == [writer.staging_path]

    for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
        writer.write_region(selection, data[selection])
    assert destination.exists() is False
    writer.commit()
    assert destination.exists() is True
    assert writer.is_published
    assert writer.is_open is False
    assert writer.staging_path is None
    assert list(tmp_path.iterdir()) == [destination]

    assert list_ome_zarr_keys(destination) == ["raw"]
    np.testing.assert_array_equal(load_ome_zarr(destination, "raw"), data)
    root = zarr.open_group(store=str(destination), mode="r")
    array = root["raw/s0"]
    assert array.chunks == writer.chunk_shape
    assert array.shards is None
    assert array.metadata.dimension_names == ("y", "x")


def test_writer_label_stages_single_resolution_label_without_source_pixels(tmp_path):
    destination = tmp_path / "label.ome.zarr"
    data = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5) % 13 + 5
    writer = OmeZarrStreamingWriter(
        **_writer_kwargs(
            destination,
            key="raw",
            shape=data.shape,
            dtype="uint16",
            axis_order="ZYX",
            semantic_type="segmentation",
            image_type="labels",
            label_name="segmentation",
            format_extras={"label_name": "segmentation"},
        )
    )

    with writer:
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            writer.write_region(selection, data[selection])

    assert list_ome_zarr_keys(destination) == ["raw/labels/segmentation"]
    np.testing.assert_array_equal(
        load_ome_zarr(destination, "raw/labels/segmentation"), data
    )
    root = zarr.open_group(store=str(destination), mode="r")
    assert "s0" not in root["raw"]
    label_group = root["raw/labels/segmentation"]
    assert "s1" not in label_group
    assert list(label_group.members()) == [("s0", label_group["s0"])]
    assert label_group["s0"].metadata.dimension_names == ("z", "y", "x")
    meta = dict(label_group.attrs)["ome"]
    assert meta["image-label"]["source"]["image"] == "../.."
    assert len(meta["multiscales"]) == 1
    assert len(meta["multiscales"][0]["datasets"]) == 1
    labels_meta = dict(root["raw/labels"].attrs)["ome"]
    assert labels_meta["labels"] == ["segmentation"]


def test_writer_abort_cleans_staging_without_publishing(tmp_path):
    destination = tmp_path / "aborted.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
    writer.open()
    staging = writer.staging_path
    assert staging is not None
    selection = (slice(0, 2), slice(0, 3))
    writer.write_region(selection, np.zeros((2, 3), dtype=np.uint16))
    writer.abort()
    assert destination.exists() is False
    assert not staging.exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_commit_refuses_destination_that_appears_after_open(tmp_path):
    destination = tmp_path / "race.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
    writer.open()
    staging = writer.staging_path
    assert staging is not None
    writer.write_region((slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16))
    destination.mkdir()
    marker = destination / "marker.txt"
    marker.write_bytes(b"appeared")
    with pytest.raises(StreamingUnsupportedError) as exc_info:
        writer.commit()
    assert "fresh destination" in exc_info.value.reason
    assert not staging.exists()
    writer.abort()
    assert marker.read_bytes() == b"appeared"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("existing_kind", ["empty-dir", "file", "symlink"])
def test_writer_commit_atomic_publish_refuses_raced_destination_without_replacement(
    tmp_path, monkeypatch, existing_kind
):
    destination = tmp_path / "atomic_race.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
    writer.open()
    staging = writer.staging_path
    assert staging is not None
    writer.write_region((slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16))
    real_rename = writer_module._rename_noreplace
    symlink_target = tmp_path / "symlink_target.ome.zarr"

    def racing_publish(source, target):
        # Appear after commit's fast-path precheck, right at publication.
        if existing_kind == "empty-dir":
            target.mkdir()
        elif existing_kind == "file":
            target.write_bytes(b"raced-file")
        else:
            symlink_target.mkdir()
            target.symlink_to(symlink_target, target_is_directory=True)
        real_rename(source, target)

    monkeypatch.setattr(writer_module, "_rename_noreplace", racing_publish)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        writer.commit()
    assert "fresh destination" in exc_info.value.reason
    assert not writer.is_published
    assert not staging.exists()

    if existing_kind == "empty-dir":
        assert destination.is_dir()
        assert not destination.is_symlink()
        assert list(destination.iterdir()) == []
        assert list(tmp_path.iterdir()) == [destination]
    elif existing_kind == "file":
        assert destination.read_bytes() == b"raced-file"
        assert list(tmp_path.iterdir()) == [destination]
    else:
        assert destination.is_symlink()
        assert os.readlink(destination) == str(symlink_target)
        assert list(symlink_target.iterdir()) == []
        assert sorted(tmp_path.iterdir()) == [destination, symlink_target]


@pytest.mark.parametrize("error_number", [errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR])
def test_writer_commit_maps_publish_errno_to_fresh_destination_refusal(
    tmp_path, monkeypatch, error_number
):
    destination = tmp_path / "errno.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
    writer.open()
    staging = writer.staging_path
    assert staging is not None

    def fail_publish(source, target):
        raise OSError(error_number, os.strerror(error_number), str(target))

    monkeypatch.setattr(writer_module, "_rename_noreplace", fail_publish)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        writer.commit()
    assert "fresh destination" in exc_info.value.reason
    assert not writer.is_published
    assert not staging.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "error_number",
    [errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EIO],
)
def test_writer_commit_maps_unsupported_publish_to_structured_refusal(
    tmp_path, monkeypatch, error_number
):
    destination = tmp_path / "unsupported.ome.zarr"
    writer = OmeZarrStreamingWriter(
        task_name="export_image_task", **_writer_kwargs(destination)
    )
    writer.open()
    staging = writer.staging_path
    assert staging is not None

    def fail_publish(source, target):
        raise OSError(error_number, os.strerror(error_number), str(target))

    monkeypatch.setattr(writer_module, "_rename_noreplace", fail_publish)

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        writer.commit()
    assert exc_info.value.task_name == "export_image_task"
    assert "atomic no-replace publication is unsupported" in exc_info.value.reason
    assert not writer.is_published
    assert writer.is_open is False
    assert not staging.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("existing_kind", ["empty-dir", "symlink"])
def test_writer_context_manager_commit_refusal_cleans_staging(
    tmp_path, monkeypatch, existing_kind
):
    destination = tmp_path / "context_commit_race.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
    real_rename = writer_module._rename_noreplace
    symlink_target = tmp_path / "context_symlink_target.ome.zarr"
    staging = []

    def racing_publish(source, target):
        if existing_kind == "empty-dir":
            target.mkdir()
        else:
            symlink_target.mkdir()
            target.symlink_to(symlink_target, target_is_directory=True)
        real_rename(source, target)

    monkeypatch.setattr(writer_module, "_rename_noreplace", racing_publish)

    with pytest.raises(StreamingUnsupportedError, match="fresh destination"):
        with writer:
            staging.append(writer.staging_path)
            writer.write_region(
                (slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16)
            )

    assert staging and staging[0] is not None
    assert not staging[0].exists()
    assert not writer.is_published
    if existing_kind == "empty-dir":
        assert destination.is_dir()
        assert list(destination.iterdir()) == []
        assert list(tmp_path.iterdir()) == [destination]
    else:
        assert destination.is_symlink()
        assert list(symlink_target.iterdir()) == []
        assert sorted(tmp_path.iterdir()) == [destination, symlink_target]


def test_writer_context_manager_aborts_on_exception(tmp_path):
    destination = tmp_path / "context_abort.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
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
    probe = tmp_path / "permission_probe"
    probe.mkdir()
    expected_mode = probe.stat().st_mode & 0o777
    destination = tmp_path / "permissions.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination, shape=(4, 6)))
    with writer:
        for selection in iter_chunk_regions(writer.shape, writer.chunk_shape):
            writer.write_region(
                selection, np.zeros(writer.shape, dtype=np.uint16)[selection]
            )
    assert destination.exists()
    assert destination.stat().st_mode & 0o777 == expected_mode


def test_writer_retries_staging_name_collision(tmp_path, monkeypatch):
    destination = tmp_path / "collision.ome.zarr"
    occupied = tmp_path / ".collision.ome.zarr.collision.staging"
    occupied.mkdir()
    marker = occupied / "keep.txt"
    marker.write_bytes(b"keep")
    tokens = iter(["collision", "fresh"])
    monkeypatch.setattr(writer_module.secrets, "token_hex", lambda _n: next(tokens))

    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
    writer.open()
    assert writer.staging_path == tmp_path / ".collision.ome.zarr.fresh.staging"
    assert marker.read_bytes() == b"keep"

    writer.abort()
    assert marker.read_bytes() == b"keep"
    assert sorted(tmp_path.iterdir()) == [occupied]


def test_writer_write_region_validates_shape_and_chunk_alignment(tmp_path):
    destination = tmp_path / "aligned.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination, shape=(4, 6)))
    writer.open()
    try:
        with pytest.raises(RuntimeError, match="not open"):
            OmeZarrStreamingWriter(**_writer_kwargs(destination)).write_region(
                (slice(0, 1), slice(0, 1)), np.zeros((1, 1), dtype=np.uint16)
            )
        # unaligned start for chunk shape (2, 3)
        with pytest.raises(ValueError, match="not aligned"):
            writer.write_region(
                (slice(1, 3), slice(0, 3)), np.zeros((2, 3), dtype=np.uint16)
            )
        # spans more than one chunk
        with pytest.raises(ValueError, match="exceeding chunk size"):
            writer.write_region(
                (slice(0, 4), slice(0, 3)), np.zeros((4, 3), dtype=np.uint16)
            )
        # block shape mismatch
        with pytest.raises(ValueError, match="does not match region"):
            writer.write_region(
                (slice(0, 2), slice(0, 3)), np.zeros((1, 3), dtype=np.uint16)
            )
        # caller must convert to the writer dtype; do not cast silently
        with pytest.raises(ValueError, match="dtype"):
            writer.write_region(
                (slice(0, 2), slice(0, 3)), np.zeros((2, 3), dtype=np.float32)
            )
    finally:
        writer.abort()
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_cleanup_retry_after_unlink_failure(tmp_path, monkeypatch):
    destination = tmp_path / "retry.ome.zarr"
    writer = OmeZarrStreamingWriter(**_writer_kwargs(destination))
    writer.open()
    staging = writer.staging_path
    assert staging is not None
    real_rmtree = writer_module.shutil.rmtree
    failures = []

    def flaky_rmtree(path, *args, **kwargs):
        if path == staging and not failures:
            failures.append(path)
            raise OSError("staging busy")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(writer_module.shutil, "rmtree", flaky_rmtree)
    writer.abort()
    assert failures == [staging]
    assert staging.exists()
    writer.abort()
    assert not staging.exists()
    assert list(tmp_path.iterdir()) == []
