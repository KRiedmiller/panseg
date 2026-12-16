"""Deterministic working-set calibration evidence for streaming GASP.

The measured numbers recorded by this test back the constants in
``panseg.functionals.segmentation.gasp_streaming``:

* ``tracemalloc`` peak of one plane's edge segmentation scratch (masked
  labels, packed keys, unique/inverse arrays and bincount sums/counts):
  ~58 B/voxel on a 512x512 plane with 16 periodic labels.
* ``tracemalloc`` peak of one plane's cross-plane bounding-box union update
  (nonzero coordinates, stable sort and coordinate mins/maxs): ~83 B/voxel
  on a 512x512 plane.
* ``tracemalloc`` peak of edge accumulation including the growing Python
  ``edge_sums``/``edge_counts`` dictionaries on all-unique 512x512 labels:
  ~193 B/edge (dictionary state plus plane scratch).
* A calibration subprocess with a fresh forked child per scenario reports
  ``resource.ru_maxrss`` deltas for the ELF/bioimage-cpp graph plus GASP
  solver on a 512x512 synthetic graph (262144 nodes, 0 edges node-only and
  523264 regular grid edges): ~150 B/node and ~197 B/edge incremental, below
  the declared 192 B/node and 320 B/edge constants used for admission.

The assertions below are deliberately one-sided (measured peak <= declared
budget) so they hold across Python micro-release variations while still
failing if the cost model stops being conservative.
"""

import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from panseg.functionals.segmentation.gasp_streaming import (
    _GASP_BBOX_BYTES_PER_NODE,
    _GASP_BBOX_PLANE_BYTES_PER_VOXEL,
    _GASP_BYTES_PER_EDGE,
    _GASP_BYTES_PER_NODE,
    _GASP_PLANE_BYTES_PER_VOXEL,
    _accumulate_edge_segment,
    _update_bboxes,
    gasp_graph_working_set,
)


def _measure_peak(callback):
    tracemalloc.start()
    try:
        callback()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak


def _plane_fixture(size=512, n_labels=16):
    row, col = np.indices((size, size))
    labels = ((row + col) % n_labels).astype(np.int64)
    boundary = np.full((size, size), 0.5, dtype=np.float32)
    return labels, boundary


def test_plane_edge_scratch_is_covered_by_plane_working_unit():
    size = 512
    labels, boundary = _plane_fixture(size=size)
    base = size * size

    def accumulate():
        edge_sums = {}
        edge_counts = {}
        _accumulate_edge_segment(
            labels[:, :-1],
            labels[:, 1:],
            boundary[:, :-1],
            base=base,
            edge_sums=edge_sums,
            edge_counts=edge_counts,
            edge_cap=None,
            task_name="clustering_segmentation_task",
            node_range=base,
        )
        _accumulate_edge_segment(
            labels[:-1, :],
            labels[1:, :],
            boundary[:-1, :],
            base=base,
            edge_sums=edge_sums,
            edge_counts=edge_counts,
            edge_cap=None,
            task_name="clustering_segmentation_task",
            node_range=base,
        )
        return edge_sums, edge_counts

    peak = _measure_peak(accumulate)
    plane = size * size
    assert peak <= plane * _GASP_PLANE_BYTES_PER_VOXEL
    working_set = gasp_graph_working_set(16, 32, plane_shape=(size, size)).total_bytes
    assert peak <= working_set


def test_bbox_cross_plane_update_scratch_is_covered():
    size = 512
    labels, _boundary = _plane_fixture(size=size)
    node_range = 16
    bbox_lower = np.zeros((node_range, 3), dtype=np.int64)
    bbox_upper = np.zeros((node_range, 3), dtype=np.int64)

    peak = _measure_peak(
        lambda: _update_bboxes(
            labels,
            1,
            bbox_lower=bbox_lower,
            bbox_upper=bbox_upper,
            spatial_ndim=3,
        )
    )
    plane_scratch_budget = (
        size * size * (_GASP_PLANE_BYTES_PER_VOXEL + _GASP_BBOX_PLANE_BYTES_PER_VOXEL)
    )
    assert peak <= plane_scratch_budget
    working_set = gasp_graph_working_set(
        node_range, 0, collect_bboxes=True, plane_shape=(size, size)
    ).total_bytes
    assert working_set >= (
        node_range * (_GASP_BYTES_PER_NODE + _GASP_BBOX_BYTES_PER_NODE)
        + plane_scratch_budget
    )


def test_all_unique_edges_accumulation_peak_fits_working_set():
    size = 512
    row, col = np.indices((size, size))
    labels = (row * size + col).astype(np.int64)
    boundary = np.full((size, size), 0.5, dtype=np.float32)
    base = size * size

    def accumulate():
        edge_sums = {}
        edge_counts = {}
        _accumulate_edge_segment(
            labels[:, :-1],
            labels[:, 1:],
            boundary[:, :-1],
            base=base,
            edge_sums=edge_sums,
            edge_counts=edge_counts,
            edge_cap=None,
            task_name="clustering_segmentation_task",
            node_range=base,
        )
        _accumulate_edge_segment(
            labels[:-1, :],
            labels[1:, :],
            boundary[:-1, :],
            base=base,
            edge_sums=edge_sums,
            edge_counts=edge_counts,
            edge_cap=None,
            task_name="clustering_segmentation_task",
            node_range=base,
        )
        return len(edge_sums)

    measured = _measure_peak(accumulate)
    edges = size * (size - 1) * 2
    working_set = gasp_graph_working_set(
        base, edges, plane_shape=(size, size)
    ).total_bytes
    assert measured <= working_set
    assert measured <= edges * _GASP_BYTES_PER_EDGE


@pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists() or not hasattr(os, "fork"),
    reason="subprocess RSS calibration needs Linux clear_refs and os.fork",
)
def test_subprocess_rss_graph_and_solver_calibration(tmp_path):
    worker = Path(__file__).with_name("gasp_calibration_worker.py")
    result_path = tmp_path / "gasp_rss_calibration.json"
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(repo_root) + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    completed = subprocess.run(
        [sys.executable, str(worker), "512", str(result_path)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    scenarios = json.loads(result_path.read_text(encoding="utf-8"))
    node_only = scenarios["node_only"]
    grid = scenarios["grid"]
    assert "error" not in node_only, node_only
    assert "error" not in grid, grid
    assert node_only["node_range"] == grid["node_range"] == 512 * 512
    assert node_only["edge_count"] == 0
    assert grid["edge_count"] == 2 * 512 * 511

    node_rate = node_only["peak_delta_bytes"] / node_only["node_range"]
    edge_delta = grid["peak_delta_bytes"] - node_only["peak_delta_bytes"]
    edge_rate = edge_delta / grid["edge_count"]
    assert node_rate <= _GASP_BYTES_PER_NODE
    assert edge_rate <= _GASP_BYTES_PER_EDGE
    assert grid["peak_delta_bytes"] <= (
        grid["node_range"] * _GASP_BYTES_PER_NODE
        + grid["edge_count"] * _GASP_BYTES_PER_EDGE
    )
