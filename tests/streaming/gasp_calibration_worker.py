"""Subprocess RSS calibration worker for streaming GASP graph+solver memory.

Usage: python gasp_calibration_worker.py <grid_size> <output_json>

The worker imports the solver stack once, then forks one clean child per
synthetic graph scenario so each child starts from the same baseline RSS and
allocator retention between scenarios cannot hide the next peak.  Each child
resets the kernel high-water RSS marker (``/proc/self/clear_refs``) after
preallocating its input feature arrays, solves the graph with the production
``_solve_gasp_node_labels`` helper, and reports the ``resource.ru_maxrss``
peak delta of the ELF/bioimage-cpp graph plus GASP solver.
"""

import json
import os
import resource
import sys
import time

import numpy as np

from panseg.functionals.segmentation.gasp_streaming import (
    GaspRagFeatures,
    _solve_gasp_node_labels,
)


def _reset_max_rss() -> None:
    # Linux resets the mm high-water RSS (VmHWM / ru_maxrss) to the current
    # RSS when "5" is written to clear_refs.  This isolates the measured
    # allocation from the large one-time import footprint of numpy/elf.
    with open("/proc/self/clear_refs", "w", encoding="ascii") as handle:
        handle.write("5")


def _build_features(size: int, extra_offsets: int, no_edges: bool) -> GaspRagFeatures:
    node_count = size * size
    y, x = np.indices((size, size))
    labels = (y * size + x).astype(np.uint64)
    if no_edges:
        uv = np.zeros((0, 2), dtype=np.uint64)
    else:
        u_h = labels[:, :-1].ravel()
        v_h = labels[:, 1:].ravel()
        u_v = labels[:-1, :].ravel()
        v_v = labels[1:, :].ravel()
        parts_u = [u_h, u_v]
        parts_v = [v_h, v_v]
        # Distinct index differences keep extra edges unique and non-self.
        offsets = [k for k in range(2, 2 + extra_offsets) if k != size]
        flat = np.arange(node_count, dtype=np.uint64)
        for offset in offsets:
            parts_u.append(flat[:-offset])
            parts_v.append(flat[offset:])
        u = np.concatenate(parts_u)
        v = np.concatenate(parts_v)
        uv = np.stack([u, v], axis=1).astype(np.uint64)
        del u_h, v_h, u_v, v_v, parts_u, parts_v, u, v
    del y, x, labels
    edge_count = uv.shape[0]
    return GaspRagFeatures(
        uv=uv,
        edge_means=np.full(edge_count, 0.5, dtype=np.float32),
        edge_sizes=np.full(edge_count, 1.0, dtype=np.float32),
        mergeable=np.ones(edge_count, dtype=bool),
        node_range=node_count,
        pixel_counts=np.zeros(node_count, dtype=np.int64),
        has_background_label=False,
        background_label=None,
        shape=(size, size),
    )


def _run_scenario(size: int, extra_offsets: int, no_edges: bool) -> dict:
    features = _build_features(size, extra_offsets, no_edges)
    _reset_max_rss()
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    started = time.perf_counter()
    labels = _solve_gasp_node_labels(
        features, 0.5, "average", task_name="gasp_calibration_worker"
    )
    elapsed = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {
        "node_range": int(features.node_range),
        "edge_count": int(features.uv.shape[0]),
        "baseline_bytes": int(baseline),
        "peak_bytes": int(peak),
        "peak_delta_bytes": int(peak - baseline),
        "seconds": elapsed,
        "solver_label_count": int(np.unique(labels).size),
    }


def _run_forked(name: str, size: int, extra_offsets: int, no_edges: bool) -> dict:
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            payload = json.dumps(
                _run_scenario(size, extra_offsets, no_edges), sort_keys=True
            ).encode("utf-8")
        except BaseException as error:  # pragma: no cover - child failure path
            payload = json.dumps({"error": repr(error)}).encode("utf-8")
        os.write(write_fd, payload)
        os.close(write_fd)
        os._exit(0)
    os.close(write_fd)
    chunks = []
    while True:
        chunk = os.read(read_fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(read_fd)
    _pid, status = os.waitpid(pid, 0)
    if status != 0:
        return {"name": name, "error": f"child exited with status {status}"}
    result = json.loads(b"".join(chunks).decode("utf-8"))
    result["name"] = name
    return result


def main() -> int:
    size = int(sys.argv[1])
    output_path = sys.argv[2]
    # Both scenarios run on the same size x size node range: node_only
    # isolates node/graph/solver arrays, grid adds the regular within-plane
    # edges and their graph/solver edge storage.
    scenarios = {
        "node_only": _run_forked("node_only", size, 0, True),
        "grid": _run_forked("grid", size, 0, False),
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(scenarios, handle, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
