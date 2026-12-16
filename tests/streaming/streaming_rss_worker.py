"""Fresh-subprocess peak-RSS worker for the shared streaming acceptance guard.

Usage: python streaming_rss_worker.py <input_h5> <sigma>

Runs streaming HDF5 import and chunked Gaussian smoothing under an externally
clamped ``PANSEG_STREAMING_BUDGET_BYTES`` budget, consumes each output block
sequentially while discarding it, and reports the process peak RSS delta from
``/proc/self/status`` (current VmRSS baseline and VmHWM peak) after resetting
the kernel high-water marker through Linux ``/proc/self/clear_refs``.  The
reset is verified (and the worker fails fast if it is unavailable or
ineffective) so import-time peak RSS cannot make the guard vacuous; VmHWM is
used instead of ``resource.ru_maxrss``, which can inherit a forking parent's
high-water mark.  The process is fresh for each extent so allocator retention
between comparisons cannot hide growth.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from panseg.core.streaming import streaming_mode
from panseg.tasks.dataprocessing_tasks import gaussian_smoothing_task
from panseg.tasks.io_tasks import import_image_task


def _proc_status_bytes(field: str) -> int:
    status_path = Path("/proc/self/status")
    try:
        with open(status_path, encoding="ascii") as handle:
            lines = handle.read().splitlines()
    except OSError as error:
        raise RuntimeError(
            f"streaming RSS guard requires readable {status_path}: {error}"
        ) from error
    prefix = f"{field}:"
    for line in lines:
        if line.startswith(prefix):
            return int(line.split()[1]) * 1024
    raise RuntimeError(
        f"streaming RSS guard could not find {field} in {status_path}; "
        "cannot measure or verify the peak-RSS reset"
    )


def _reset_max_rss() -> None:
    clear_refs = Path("/proc/self/clear_refs")
    try:
        with open(clear_refs, "w", encoding="ascii") as handle:
            written = handle.write("5")
    except OSError as error:
        raise RuntimeError(
            "streaming RSS guard requires Linux /proc/self/clear_refs to "
            f"reset the kernel peak-RSS high-water mark: {error}"
        ) from error
    if written != 1:
        raise RuntimeError(
            "streaming RSS guard failed to reset /proc/self/clear_refs "
            f"(wrote {written} bytes instead of 1)"
        )
    high_water = _proc_status_bytes("VmHWM")
    current_rss = _proc_status_bytes("VmRSS")
    # A no-op reset leaves import-time/freed-peak high water far above current
    # RSS, making both extents look near-zero growth.  Fail fast instead.
    reset_margin = 16 * 1024 * 1024
    if high_water > current_rss + reset_margin:
        raise RuntimeError(
            "streaming RSS guard reset did not lower VmHWM: "
            f"high water {high_water} bytes exceeds current VmRSS "
            f"{current_rss} bytes by more than {reset_margin} bytes"
        )


def main() -> int:
    input_path = Path(sys.argv[1])
    sigma = float(sys.argv[2])
    _reset_max_rss()
    baseline = _proc_status_bytes("VmRSS")
    started = time.perf_counter()
    with streaming_mode(True):
        image = import_image_task(
            input_path=input_path,
            key="raw",
            image_name="rss_input",
            semantic_type="segmentation",
            stack_layout="ZYX",
        )
        smoothed = gaussian_smoothing_task(image=image, sigma=sigma)
        chunks = smoothed.lazy_data.chunks
        starts = [np.cumsum((0,) + tuple(axis_chunks)) for axis_chunks in chunks]
        for iz in range(len(starts[0]) - 1):
            for iy in range(len(starts[1]) - 1):
                for ix in range(len(starts[2]) - 1):
                    block = smoothed.lazy_data[
                        starts[0][iz] : starts[0][iz + 1],
                        starts[1][iy] : starts[1][iy + 1],
                        starts[2][ix] : starts[2][ix + 1],
                    ].compute(scheduler="single-threaded")
                    del block
        shape = tuple(int(size) for size in smoothed.shape)
    elapsed = time.perf_counter() - started
    peak = _proc_status_bytes("VmHWM")
    print(
        json.dumps(
            {
                "baseline_bytes": int(baseline),
                "peak_bytes": int(peak),
                "peak_delta_bytes": int(peak - baseline),
                "shape": list(shape),
                "seconds": elapsed,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
