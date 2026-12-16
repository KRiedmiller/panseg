import numpy as np
import pytest

from tests.streaming.lazy_source import SliceLoggedSource, WholeArrayReadError


def test_slice_logged_source_rejects_whole_array_conversion_and_reads():
    data = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
    source = SliceLoggedSource(data)

    with pytest.raises(WholeArrayReadError, match="whole NumPy array"):
        np.asarray(source)

    with pytest.raises(WholeArrayReadError, match="whole-array read"):
        source.read((slice(None), slice(None)))
    assert source.request_count == 0

    with pytest.raises(WholeArrayReadError, match="whole-array read"):
        source[:, :]
    assert source.request_count == 0


def test_slice_logged_source_records_requested_regions():
    data = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
    source = SliceLoggedSource(data)
    array = source.to_dask(chunks=(2, 3))

    np.testing.assert_array_equal(array.compute(), data)

    requests = source.requests
    assert len(requests) > 0
    assert all(
        request[0].stop - request[0].start <= 2
        and request[1].stop - request[1].start <= 3
        for request in requests
    )
    assert {request for request in requests} == {
        (slice(0, 2), slice(0, 3)),
        (slice(0, 2), slice(3, 5)),
        (slice(2, 4), slice(0, 3)),
        (slice(2, 4), slice(3, 5)),
    }

    source.reset()
    assert source.request_count == 0
