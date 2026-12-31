import numpy as np
import pytest

from cloudred.grid import (bin_edges_to_bounds, get_bbox_slices, get_mids_from_bnds,
                           hist_nd, num_days_in_year, time_slots)
from conftest import NLAT, NLON, PIX


def test_hist_nd_counts_entries():
    h = hist_nd((np.array([0, 0, 1, 2]), np.array([1, 1, 0, 2])), (3, 3))
    assert h.dtype == np.int16
    assert h[0, 1] == 2 and h[1, 0] == 1 and h[2, 2] == 1 and h.sum() == 4


def test_hist_nd_rejects_indices_outside_the_histogram():
    with pytest.raises(ValueError):
        hist_nd((np.array([-1]),), (3,))
    with pytest.raises(ValueError):
        hist_nd((np.array([3]),), (3,))


def test_bounds_and_mids():
    edges = np.array([0.0, 1.0, 3.0])
    assert np.array_equal(bin_edges_to_bounds(edges), [[0, 1], [1, 3]])
    assert np.array_equal(get_mids_from_bnds(edges), [0.5, 2.0])


def test_bbox_slices():
    mask = np.zeros((5, 6), bool)
    mask[1:3, 2:5] = True
    assert get_bbox_slices(mask) == (slice(1, 3), slice(2, 5))
    with pytest.raises(ValueError):
        get_bbox_slices(np.zeros((2, 2), bool))


def test_time_slots():
    assert num_days_in_year(2020) == 366 and num_days_in_year(2022) == 365
    t = time_slots(2022)
    assert len(t) == 365 * 96
    assert str(t[0]) == "2022-01-01T00:00:00" and str(t[-1]) == "2022-12-31T23:45:00"


def test_region_maps_native_pixels_to_grid(region):
    # 2x2 pixels per cell, the border pixels outside the grid are excluded
    assert region.npixel.shape == (NLAT, NLON)
    assert (region.npixel == PIX * PIX).all()
    assert region.region_mask.sum() == NLAT * NLON * PIX * PIX
    assert region.sy == slice(1, 1 + PIX * NLAT) and region.sx == slice(1, 1 + PIX * NLON)
    assert region.ilat.min() == 0 and region.ilat.max() == NLAT - 1
    assert region.ilon.min() == 0 and region.ilon.max() == NLON - 1
    assert region.scan_delay.shape == (NLAT, NLON) and region.scan_delay.dtype == np.dtype('timedelta64[ms]')
