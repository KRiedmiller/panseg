"""Reusable test-only lazy source with slice-level read accounting.

The source wraps a small deterministic NumPy array and builds a Dask array
whose block tasks call back into the source. Each actual block read records the
requested region. Whole-array conversion through NumPy is rejected, and a
single read covering the full array is rejected by default, so accidental
materialization fails loudly while bounded region reads remain inspectable.
"""

import threading
from collections.abc import Sequence

import dask
import dask.array as da
import numpy as np


class WholeArrayReadError(RuntimeError):
    """Raised when test code attempts to read or convert a whole lazy source."""


def _normalize_region(index, shape: Sequence[int]) -> tuple[slice, ...]:
    if not isinstance(index, tuple):
        index = (index,)
    if sum(item is Ellipsis for item in index) > 1:
        raise IndexError("an index can only have a single ellipsis")
    ellipsis_positions = [i for i, item in enumerate(index) if item is Ellipsis]
    if ellipsis_positions:
        position = ellipsis_positions[0]
        missing = len(shape) - (len(index) - 1)
        index = index[:position] + (slice(None),) * missing + index[position + 1 :]
    if len(index) > len(shape):
        raise IndexError("too many indices for array")

    index = index + (slice(None),) * (len(shape) - len(index))
    region = []
    for item, extent in zip(index, shape):
        if isinstance(item, slice):
            start, stop, step = item.indices(extent)
            region.append(slice(start, stop, None if step == 1 else step))
        elif isinstance(item, (int, np.integer)):
            value = int(item)
            if value < 0:
                value += extent
            if not 0 <= value < extent:
                raise IndexError("index out of bounds")
            region.append(slice(value, value + 1, 1))
        else:
            raise TypeError(f"Unsupported index type {type(item)}")
    return tuple(region)


def _is_full_region(region: tuple[slice, ...], shape: Sequence[int]) -> bool:
    return all(
        entry.start == 0 and entry.stop == extent and entry.step in (None, 1)
        for entry, extent in zip(region, shape)
    )


class SliceLoggedSource:
    """Small lazy source that logs every region read and rejects full reads."""

    def __init__(self, data: np.ndarray, *, reject_full_read: bool = True):
        self._data = np.asarray(data)
        self.shape = self._data.shape
        self.ndim = self._data.ndim
        self.dtype = self._data.dtype
        self.size = self._data.size
        self.nbytes = self._data.nbytes
        self._reject_full_read = reject_full_read
        self._requests: list[tuple[slice, ...]] = []
        self._request_lock = threading.Lock()

    @property
    def requests(self) -> list[tuple[slice, ...]]:
        """Copies of all requested regions, in request order."""
        with self._request_lock:
            return list(self._requests)

    @property
    def request_count(self) -> int:
        with self._request_lock:
            return len(self._requests)

    def reset(self) -> None:
        """Clear the recorded request log."""
        with self._request_lock:
            self._requests.clear()

    def _record(self, region: tuple[slice, ...]) -> None:
        with self._request_lock:
            if self._reject_full_read and _is_full_region(region, self.shape):
                raise WholeArrayReadError(
                    "whole-array read is not allowed by this lazy source"
                )
            self._requests.append(region)

    def read(self, region) -> np.ndarray:
        """Read a region, recording it and rejecting full-array requests."""
        normalized = _normalize_region(region, self.shape)
        self._record(normalized)
        return self._data[normalized].copy()

    def __getitem__(self, key):
        normalized = _normalize_region(key, self.shape)
        self._record(normalized)
        return self._data[key]

    def __array__(self, dtype=None, copy=None):
        raise WholeArrayReadError(
            "converting a SliceLoggedSource to a whole NumPy array is not allowed"
        )

    def to_dask(self, chunks=None) -> da.Array:
        """Build a Dask array whose block reads call ``read`` and are logged."""
        if chunks is None:
            chunks = tuple(max(1, size // 2) for size in self.shape)
        chunk_lengths = da.core.normalize_chunks(
            chunks, shape=self.shape, dtype=self.dtype
        )
        axis_blocks = []
        for lengths in chunk_lengths:
            blocks = []
            start = 0
            for length in lengths:
                blocks.append((start, start + length))
                start += length
            axis_blocks.append(blocks)

        def build_blocks(axis: int, prefix: tuple[tuple[int, int], ...]):
            if axis == self.ndim:
                region = tuple(slice(start, stop) for start, stop in prefix)
                block_shape = tuple(stop - start for start, stop in prefix)
                delayed = dask.delayed(self.read)(region)
                return da.from_delayed(delayed, shape=block_shape, dtype=self.dtype)
            return [
                build_blocks(axis + 1, prefix + (bounds,))
                for bounds in axis_blocks[axis]
            ]

        result = da.block(build_blocks(0, ()))
        result._panseg_seekable_source = "slice-logged-test-source"
        return result


# Explicit seekable-reader marker protocol consumed by streaming GASP's
# source validation. Generalized test helper slices keep this marker on the
# bound method function object.
SliceLoggedSource.read.__panseg_seekable_reader__ = "slice-logged-test-source"
