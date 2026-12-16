"""Fresh-subprocess peak-RSS worker for the shared streaming acceptance guard.

Usage: python streaming_rss_worker.py <input_h5> <sigma>

Runs streaming HDF5 import and chunked Gaussian smoothing under an externally
clamped ``PANSEG_STREAMING_BUDGET_BYTES`` budget, consumes each output block
sequentially while discarding it, and reports the ``resource.ru_maxrss`` peak
delta measured after resetting the kernel high-water RSS marker.  The process
is fresh for each extent so allocator retention between comparisons cannot
hide growth.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from panseg.core.streaming import streaming_mode
from panseg.tasks.dataprocessing_tasks import gaussian_smoothing_task
from panseg.tasks.io_tasks import import_image_task


def _reset_max_rss() -> None:
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as handle:
            handle.write("5")
    except OSError:
        return


def main() -> int:
    input_path = Path(sys.argv[1])
    sigma = float(sys.argv[2])
    _reset_max_rss()
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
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
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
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
