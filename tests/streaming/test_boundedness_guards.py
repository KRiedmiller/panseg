"""Ticket 36: slow fresh-process peak-RSS and sparse disk-backed guards."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import dask.array as da
import h5py
import numpy as np
import pytest

import panseg.io.h5 as h5_module
from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
)
from panseg.core.streaming import BUDGET_ENV_VAR, streaming_mode
from panseg.io.h5 import H5StreamingWriter
from panseg.io.voxelsize import VoxelSize
from panseg.tasks.dataprocessing_tasks import (
    image_pair_operation_task,
)
from panseg.tasks.io_tasks import export_image_task, import_image_task
from panseg.tasks.workflow_handler import workflow_handler

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def _clean_workflow():
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    yield
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


def _sparse_h5(
    path: Path,
    *,
    shape,
    chunks,
    dtype,
    datasets=(("raw", 0.0),),
):
    with h5py.File(path, "w") as h5_file:
        for key, fillvalue in datasets:
            dataset = h5_file.create_dataset(
                key,
                shape=shape,
                dtype=dtype,
                chunks=chunks,
                fillvalue=fillvalue,
            )
            dataset.attrs["axis_order"] = "ZYX"
            dataset.attrs["element_size_um"] = (0.5, 0.25, 0.125)
    return path


def _gaussian_working_unit(shape, chunks, sigma):
    array = da.zeros(shape, chunks=chunks, dtype=np.float32)
    properties = ImageProperties(
        name="rss_metadata",
        semantic_type=SemanticType.SEGMENTATION,
        voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        original_voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        image_layout=ImageLayout.ZYX,
    )
    image = PanSegImage(array, properties)
    capability = workflow_handler.func_registry.get_streaming_capability(
        "gaussian_smoothing_task"
    )
    assert capability is not None and capability.check is not None
    return capability.check({"image": image, "sigma": sigma})


def test_peak_rss_holds_fixed_working_unit_across_extents(tmp_path):
    clear_refs = Path("/proc/self/clear_refs")
    if not clear_refs.exists():
        pytest.skip(
            "peak-RSS reset requires Linux /proc/self/clear_refs; the worker "
            "fails fast rather than reporting a vacuous guard"
        )
    sigma = 0.5
    xy_shape = (256, 256)
    chunks = (8, 128, 128)
    small_z, large_z = 16, 64
    working_unit = _gaussian_working_unit((small_z, *xy_shape), chunks, sigma)
    large_unit = _gaussian_working_unit((large_z, *xy_shape), chunks, sigma)
    assert working_unit.total_bytes == large_unit.total_bytes > 0
    clamped_budget = working_unit.total_bytes

    input_paths = {}
    for z_extent in (small_z, large_z):
        path = _sparse_h5(
            tmp_path / f"rss_{z_extent}.h5",
            shape=(z_extent, *xy_shape),
            chunks=chunks,
            dtype="float32",
        )
        apparent_bytes = z_extent * math.prod(xy_shape) * 4
        assert path.stat().st_size < apparent_bytes // 100
        input_paths[z_extent] = path

    worker = Path(__file__).with_name("streaming_rss_worker.py")
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(repo_root) + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    env[BUDGET_ENV_VAR] = str(clamped_budget)

    def run_worker(z_extent):
        completed = subprocess.run(
            [
                sys.executable,
                str(worker),
                str(input_paths[z_extent]),
                str(sigma),
            ],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert completed.returncode == 0, completed.stderr
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert lines, completed.stdout
        payload = json.loads(lines[-1])
        assert payload["shape"] == [z_extent, *xy_shape]
        return payload

    small = run_worker(small_z)
    large = run_worker(large_z)
    growth = large["peak_delta_bytes"] - small["peak_delta_bytes"]
    noise_margin = 5_000_000
    assert small["peak_bytes"] >= small["baseline_bytes"] > 0
    assert large["peak_bytes"] >= large["baseline_bytes"] > 0
    assert growth < working_unit.total_bytes + noise_margin, (
        f"peak RSS grew by {growth} bytes from Z={small_z} to Z={large_z} "
        f"(working unit {working_unit.total_bytes} bytes, noise margin "
        f"{noise_margin} bytes)"
    )
    # The full apparent dataset growth is much larger than the bound, so a
    # hidden whole-volume read or allocation would fail the guard.
    full_extent_growth = (large_z - small_z) * math.prod(xy_shape) * 4
    assert full_extent_growth > working_unit.total_bytes + noise_margin


def test_sparse_huge_apparent_hdf5_streaming_transform_and_staged_export(
    tmp_path, monkeypatch
):
    shape = (16384, 20, 24)
    chunks = (2048, 10, 12)
    dtype = "uint16"
    apparent_voxels = math.prod(shape)
    input_path = _sparse_h5(
        tmp_path / "huge_sparse.h5",
        shape=shape,
        chunks=chunks,
        dtype=dtype,
        datasets=(("raw", 0.0), ("offset", 1.0)),
    )
    apparent_bytes = apparent_voxels * np.dtype(dtype).itemsize
    assert input_path.stat().st_size < apparent_bytes // 100

    clamped_budget = 3_000_000
    monkeypatch.setenv(BUDGET_ENV_VAR, str(clamped_budget))

    read_calls = []
    original_read = h5_module.read_h5_region

    def spy_read(path, key, selection):
        read_calls.append((path, key, selection))
        return original_read(path, key, selection)

    monkeypatch.setattr(h5_module, "read_h5_region", spy_read)
    writer_records = []
    original_open = H5StreamingWriter.open
    original_write = H5StreamingWriter.write_region

    def spy_open(self):
        result = original_open(self)
        writer_records.append(
            {
                "writer": self,
                "staging_path": self.staging_path,
                "writes": 0,
            }
        )
        return result

    def spy_write(self, selection, block):
        writer_records[-1]["writes"] += 1
        assert self.path.exists() is False
        assert self.staging_path is not None and self.staging_path.exists()
        return original_write(self, selection, block)

    monkeypatch.setattr(H5StreamingWriter, "open", spy_open)
    monkeypatch.setattr(H5StreamingWriter, "write_region", spy_write)

    export_dir = tmp_path / "export"
    with streaming_mode(True):
        raw = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="raw_sparse",
            semantic_type="segmentation",
            stack_layout="ZYX",
        )
        offset = import_image_task(
            input_path=input_path,
            key="offset",
            image_name="offset_sparse",
            semantic_type="segmentation",
            stack_layout="ZYX",
        )
        assert raw.is_lazy and offset.is_lazy
        assert read_calls == []
        transformed = image_pair_operation_task(
            image1=raw,
            image2=offset,
            operation="add",
            normalize_input=False,
            clip_output=False,
            normalize_output=False,
        )
        assert transformed.is_lazy
        assert read_calls == []
        export_image_task(
            image=transformed,
            export_directory=export_dir,
            name_pattern="sum",
            key="sum",
            scale_to_origin=False,
            export_format="h5",
            data_type="uint16",
        )

    chunk_volume = math.prod(chunks)
    assert read_calls
    dataset_read_paths = set()
    dataset_read_counts = {}
    total_read_volume = 0
    for path, key, selection in read_calls:
        dataset_read_paths.add((path, key))
        lengths = []
        for entry, extent, chunk in zip(selection, shape, chunks):
            assert isinstance(entry, slice)
            start, stop, step = entry.indices(extent)
            assert step == 1
            assert 0 <= start < stop <= extent
            length = stop - start
            assert 0 < length <= min(extent, chunk)
            lengths.append(length)
        volume = math.prod(lengths)
        assert 0 < volume <= chunk_volume < apparent_voxels
        total_read_volume += volume
        dataset_read_counts[(path, key)] = dataset_read_counts.get((path, key), 0) + 1
    assert dataset_read_paths == {(str(input_path), "raw"), (str(input_path), "offset")}
    # Each bounded storage chunk is requested exactly once in this aligned
    # transform and staged export; no full dataset region is ever requested,
    # materialized, or re-read by repeated sweep passes.
    storage_chunks_per_dataset = math.prod(
        math.ceil(extent / chunk) for extent, chunk in zip(shape, chunks)
    )
    assert storage_chunks_per_dataset == 32
    assert len(read_calls) == 2 * storage_chunks_per_dataset
    assert dataset_read_counts == {
        (str(input_path), "raw"): storage_chunks_per_dataset,
        (str(input_path), "offset"): storage_chunks_per_dataset,
    }
    assert total_read_volume == 2 * apparent_voxels

    target = export_dir / "sum.h5"
    assert target.exists()
    assert list(export_dir.iterdir()) == [target]
    assert len(writer_records) == 1
    record = writer_records[0]
    writer = record["writer"]
    assert record["writes"] > 1
    staging_path = record["staging_path"]
    assert staging_path is not None
    assert not staging_path.exists()
    assert writer.is_published
    chunk_shape = writer.chunk_shape
    expected_chunk_bytes = int(np.prod(chunk_shape)) * np.dtype("uint16").itemsize
    assert expected_chunk_bytes >= 1
    with h5py.File(target, "r") as output_file:
        dataset = output_file["sum"]
        assert dataset.shape == shape
        assert dataset.dtype == np.dtype("uint16")
        assert dataset.chunks is not None
        assert dataset.attrs["axis_order"] == "ZYX"
        np.testing.assert_allclose(dataset.attrs["element_size_um"], (0.5, 0.25, 0.125))
        sample = dataset[0:2, 0:10, 0:12]
        np.testing.assert_array_equal(sample, np.ones((2, 10, 12), dtype=np.uint16))
