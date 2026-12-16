"""Ticket 28: Gaussian sigma planning, block evaluation and lazy parity.

Compares lazy block smoothing against one eager VIGRA call for the supported
spatial frames, sigmas, uneven/small chunks, narrow and singleton axes, and
integer input. The task-level streaming path and structural read bounds live in
``tests/streaming/test_streaming_gaussian.py``.
"""

import math

import dask.array as da
import numpy as np
import pytest
from vigra import gaussianSmoothing

from panseg.functionals.dataprocessing import (
    apply_gaussian,
    gaussian_halo,
    image_gaussian_smoothing,
    image_gaussian_smoothing_lazy,
    plan_gaussian_sigma,
)


def eager_vigra_reference(data, sigma):
    """One eager VIGRA call with the existing global per-axis clamp."""
    data = np.asarray(data)
    max_sigma = (np.array(data.shape) - 1) / 3
    sigma_array = np.minimum(max_sigma, np.ones(max_sigma.ndim) * sigma)
    return gaussianSmoothing(data.astype("float32"), sigma_array)


def fixture_data(shape, *, seed=0, dtype=np.float32):
    data = np.random.default_rng(seed).random(shape)
    if dtype is np.uint16:
        return (data * 60000).astype(dtype)
    return data.astype(dtype)


def assert_lazy_matches_eager(data, chunks, sigma):
    lazy = da.from_array(data, chunks=chunks)
    result = image_gaussian_smoothing_lazy(lazy, sigma=sigma)
    assert isinstance(result, da.Array)
    computed = result.compute(scheduler="single-threaded")
    expected = eager_vigra_reference(data, sigma)
    assert computed.dtype == np.float32
    assert computed.shape == expected.shape
    np.testing.assert_array_equal(computed, expected)
    return result


def test_plan_sigma_is_metadata_only_global_clamp_and_halo():
    shape = (1, 5, 10)
    sigma_array = plan_gaussian_sigma(shape, 10.0)
    np.testing.assert_array_equal(sigma_array, [0.0, 4.0 / 3.0, 3.0])
    assert gaussian_halo(sigma_array) == (0, 4, 9)

    np.testing.assert_array_equal(plan_gaussian_sigma(shape, 0.0), [0.0, 0.0, 0.0])
    assert gaussian_halo(plan_gaussian_sigma(shape, 0.0)) == (0, 0, 0)

    inf_sigma = plan_gaussian_sigma(shape, math.inf)
    np.testing.assert_array_equal(inf_sigma, [0.0, 4.0 / 3.0, 3.0])

    # One singleton axis only clamps that axis; other axes keep their sigma.
    singleton_y = plan_gaussian_sigma((1, 9), 2.0)
    np.testing.assert_array_equal(singleton_y, [0.0, 2.0])

    assert gaussian_halo(np.array([0.0, 0.1, 0.5, 1.0, 3.0, 10.0])) == (
        0,
        1,
        2,
        3,
        9,
        30,
    )


@pytest.mark.parametrize(
    "sigma",
    [0, 0.1, 0.3, 0.5, 1, 3, 10],
)
def test_lazy_yx_uneven_chunk_parity_is_element_exact(sigma):
    data = fixture_data((19, 13))
    assert_lazy_matches_eager(data, chunks=(7, 5), sigma=sigma)


@pytest.mark.parametrize(
    "sigma",
    [0, 0.1, 0.3, 0.5, 1, 3, 10],
)
def test_lazy_zyx_uneven_chunk_parity_is_element_exact(sigma):
    data = fixture_data((5, 17, 13))
    assert_lazy_matches_eager(data, chunks=(2, 5, 4), sigma=sigma)


def test_lazy_chunks_smaller_than_halo_still_element_exact():
    data_2d = fixture_data((8, 9), seed=1)
    assert_lazy_matches_eager(data_2d, chunks=(2, 2), sigma=3)

    data_3d = fixture_data((4, 9, 8), seed=2)
    assert_lazy_matches_eager(data_3d, chunks=(1, 2, 2), sigma=10)


@pytest.mark.parametrize(
    "shape, chunks, sigma",
    [
        ((1, 9), (1, 4), 1),
        ((9, 1), (4, 1), 3),
        ((1, 1), (1, 1), 3),
        ((1, 5, 5), (1, 2, 2), 1),
        ((5, 1, 7), (2, 1, 3), 1),
        ((5, 7, 1), (2, 3, 1), 1),
    ],
)
def test_lazy_narrow_and_singleton_axes_match_eager(shape, chunks, sigma):
    data = fixture_data(shape, seed=3)
    assert_lazy_matches_eager(data, chunks=chunks, sigma=sigma)


def test_lazy_narrow_z_sigma_10_uses_global_sigma_not_block_reclamp():
    data = fixture_data((2, 20, 20), seed=4)
    # Real variation along Z makes disabling Z smoothing observable.
    data[1] += 5.0
    chunks = (1, 10, 10)
    result = assert_lazy_matches_eager(data, chunks=chunks, sigma=10)

    # A per-block re-clamp on the one-voxel output block would clamp Z sigma
    # to zero; prove that different result is not what streaming produced.
    sigma_without_z = plan_gaussian_sigma(data.shape, 10)
    sigma_without_z[0] = 0.0
    wrong = gaussianSmoothing(
        data.astype("float32"),
        sigma_without_z,
    )
    expected = eager_vigra_reference(data, 10)
    assert not np.array_equal(wrong, expected)
    computed = result.compute(scheduler="single-threaded")
    assert np.array_equal(computed, expected)


@pytest.mark.parametrize(
    "layout, shape, chunks",
    [
        ("YX", (17, 13), (5, 4)),
        ("ZYX", (5, 17, 13), (2, 5, 4)),
    ],
)
def test_integer_input_casts_to_float32_and_matches_eager(layout, shape, chunks):
    data = fixture_data(shape, seed=5, dtype=np.uint16)
    sigma = 1.0
    lazy = da.from_array(data, chunks=chunks)
    result = image_gaussian_smoothing_lazy(lazy, sigma=sigma)
    computed = result.compute(scheduler="single-threaded")
    expected = eager_vigra_reference(data, sigma)
    assert computed.dtype == np.float32
    np.testing.assert_array_equal(computed, expected)


def test_eager_smoothing_is_bit_for_bit_factored_vigra():
    data = fixture_data((3, 11, 9), seed=6)
    sigma = 1.0
    sigma_array = plan_gaussian_sigma(data.shape, sigma)
    expected = gaussianSmoothing(data.astype("float32"), sigma_array)

    np.testing.assert_array_equal(apply_gaussian(data, sigma_array), expected)
    np.testing.assert_array_equal(image_gaussian_smoothing(data, sigma), expected)

    integer_data = fixture_data((11, 9), seed=7, dtype=np.uint16)
    integer_sigma = plan_gaussian_sigma(integer_data.shape, 0.5)
    expected_integer = gaussianSmoothing(integer_data.astype("float32"), integer_sigma)
    np.testing.assert_array_equal(
        apply_gaussian(integer_data, integer_sigma),
        expected_integer,
    )


@pytest.mark.parametrize("sigma", [-0.1, -1e-6, np.nan, -math.inf])
def test_invalid_sigma_rejected_by_planner(sigma):
    with pytest.raises(ValueError, match="sigma"):
        plan_gaussian_sigma((10, 12), sigma)


def test_invalid_sigma_raises_before_lazy_graph_or_compute():
    data = fixture_data((10, 12), seed=8)
    lazy = da.from_array(data, chunks=(5, 6))
    with pytest.raises(ValueError, match="sigma"):
        image_gaussian_smoothing_lazy(lazy, sigma=-0.5)
    with pytest.raises(ValueError, match="sigma"):
        image_gaussian_smoothing_lazy(lazy, sigma=np.nan)


def test_regression_dask_reflect_boundary_mismatches_vigra():
    data = fixture_data((12, 14), seed=9)
    sigma = 1.0
    chunks = (6, 7)
    lazy = da.from_array(data, chunks=chunks)
    sigma_array = plan_gaussian_sigma(data.shape, sigma)
    depth = gaussian_halo(sigma_array)

    expected = eager_vigra_reference(data, sigma)
    streaming = image_gaussian_smoothing_lazy(lazy, sigma=sigma).compute(
        scheduler="single-threaded"
    )
    reflected = da.map_overlap(
        apply_gaussian,
        lazy,
        depth=depth,
        boundary="reflect",
        dtype=np.float32,
        sigma_array=sigma_array,
    ).compute(scheduler="single-threaded")

    np.testing.assert_array_equal(streaming, expected)
    mismatch = np.max(np.abs(reflected - expected))
    assert mismatch > 0.0


def test_lazy_gaussian_graph_stays_lazy():
    data = fixture_data((12, 14), seed=10)
    lazy = da.from_array(data, chunks=(6, 7))
    result = image_gaussian_smoothing_lazy(lazy, sigma=1.0)
    assert isinstance(result, da.Array)
    assert result.dtype == np.float32
    assert result.shape == data.shape
    # The graph is a collection of map/trim layers plus the source chunks; no
    # eager evaluation happened during construction.
    assert result.dask is not None
