import datetime
import logging

import netCDF4
import numpy as np

from cloudred.grid import time_slots
from cloudred.jch import compute_jch_vars, create_jch_file, fill_jch_file, generate_jch_file
from cloudred.qcflag import (CMA_EXISTS_FLAG, CMA_GOOD_FLAG, CMA_VALID_FLAG, COT_GOOD_FLAG,
                             COT_VALID_FLAG, CPH_VALID_FLAG, CPP_EXISTS_FLAG, CTP_GOOD_FLAG,
                             CTP_VALID_FLAG, CTX_EXISTS_FLAG, MSG4_ENUM)
from conftest import NLAT, NLON, PIX, UTC, make_scene

DT = datetime.datetime(2022, 3, 5, 12, 30, tzinfo=UTC)
ALL_FLAGS = (CMA_EXISTS_FLAG | CPP_EXISTS_FLAG | CTX_EXISTS_FLAG | CMA_VALID_FLAG | COT_VALID_FLAG |
             CTP_VALID_FLAG | CPH_VALID_FLAG | CMA_GOOD_FLAG | COT_GOOD_FLAG | CTP_GOOD_FLAG)


def half_cloudy():
    cells = np.zeros((NLAT, NLON), bool)
    cells[:, : NLON // 2] = True        # left half cloudy, right half clear
    return cells


def test_cloudy_cells_have_histogram_clear_cells_are_masked(conf, region, fake_claas):
    fake_claas(make_scene(half_cloudy()))
    v = compute_jch_vars(DT, conf, region)

    assert set(v) == {'qcflag', 'jch', 'nvalid', 'cfc', 'nclear', 'ncloudy'}
    assert v['qcflag'].dtype == np.uint16 and v['jch'].shape == (NLAT, NLON, 13, 15, 2)

    cloudy = half_cloudy()
    # all four pixels of a cloudy cell fall into the same bin: COT 5.0 -> bin 5, CTP 500 hPa -> bin 7, liquid
    jch = v['jch']
    assert (jch[cloudy][:, 5, 7, 0] == 100.0).all()
    assert jch[cloudy].sum() == 100.0 * cloudy.sum()
    assert np.ma.getmaskarray(jch)[~cloudy].all()          # clear cells: no valid retrievals
    assert (v['nvalid'][cloudy] == 4).all() and (v['nclear'][~cloudy] == 4).all()
    assert (v['cfc'][cloudy] == 100.0).all() and (v['cfc'][~cloudy] == 0.0).all()

    q = v['qcflag']
    assert (q[cloudy] & ALL_FLAGS == ALL_FLAGS).all()
    assert (q[~cloudy] & (CMA_VALID_FLAG | COT_VALID_FLAG)).max() == CMA_VALID_FLAG   # clear: cloud mask only
    assert (q & (0x3 << 13) == MSG4_ENUM).all()            # platform Meteosat-11


def test_histogram_is_normalised_with_clear_pixels(conf, region, fake_claas):
    # histogram percentages + clear-sky fraction add up to 100 where a histogram is valid
    scene = make_scene(half_cloudy())
    # in the last cloudy grid column, one of the two native pixel columns per cell is clear
    # (valid retrievals remain, so the cell has 4 valid JCH pixels and 2 clear pixels)
    last = NLON // 2 - 1
    scene['cma'].variables['cma'].a[:, 1 + PIX * last] = 0
    fake_claas(scene)

    v = compute_jch_vars(DT, conf, region)
    j = v['jch'][:, last]
    nvalid, nclear = v['nvalid'][:, last], v['nclear'][:, last]
    assert (nvalid == 4).all() and (nclear == 2).all()
    clear_percent = 100.0 * nclear / (nvalid + nclear)
    assert np.allclose(j.sum(axis=(1, 2, 3)) + clear_percent, 100.0, atol=1e-4)


def test_missing_cloud_mask(conf, region, fake_claas, caplog):
    fake_claas(make_scene(half_cloudy()), missing=('cma',))
    with caplog.at_level(logging.WARNING):
        v = compute_jch_vars(DT, conf, region)
    assert "no cma" in caplog.text and "can not validate ctp without cma" in caplog.text
    assert np.ma.getmaskarray(v['cfc']).all() and not np.ma.getmaskarray(v['nclear']).any()
    assert (v['nclear'] == 0).all() and (v['ncloudy'] == 0).all()
    assert np.ma.getmaskarray(v['jch']).all() and (v['nvalid'] == 0).all()
    assert not (v['qcflag'] & CMA_EXISTS_FLAG).any() and not (v['qcflag'] & CTX_EXISTS_FLAG).any()


def test_missing_products_give_no_histogram(conf, region, fake_claas):
    for missing in ('cph', 'cot', 'ctp'):
        fake_claas(make_scene(half_cloudy()), missing=(missing,))
        v = compute_jch_vars(DT, conf, region)
        assert np.ma.getmaskarray(v['jch']).all(), missing
        assert not np.ma.getmaskarray(v['cfc'])[:, : NLON // 2].any()    # cloud fraction still available


def test_pixel_outside_the_bins_zeroes_the_histograms_of_the_time_slot(conf, region, fake_claas, caplog):
    fake_claas(make_scene(half_cloudy(), cot_value=200.0))     # above the last COT bin edge (150.1)
    with caplog.at_level(logging.WARNING):
        v = compute_jch_vars(DT, conf, region)
    assert "error in deriving histogram" in caplog.text
    valid = ~np.ma.getmaskarray(v['jch'])
    assert valid.any() and (np.ma.getdata(v['jch'])[valid] == 0).all()


def test_file_creation_and_filling(conf, region, fake_claas, tmp_path):
    fake_claas(make_scene(half_cloudy()))
    fn = str(tmp_path / "jch.nc")
    f = create_jch_file(fn, conf, region, time_slots(2022)[:3])
    fill_jch_file(f, conf, region, progress=False)
    f.close()

    with netCDF4.Dataset(fn) as f:
        assert f.Conventions == "CF-1.9, ACDD-1.3"
        assert f.time_coverage_start == "2022-01-01T00:00:00Z" and f.time_coverage_end == "2022-01-01T00:30:00Z"
        assert f.time_coverage_duration == "PT45M"
        assert f.geospatial_lat_min == 40.25 and f.geospatial_lat_max == 42.75      # cell midpoints
        assert f.geospatial_bounds.startswith("POLYGON((40.0 10.0, 43.0 10.0")
        # CF requires flag attributes and valid_range in the type of the variable
        q = f['qcflag']
        assert q.dtype == np.uint16 and q.flag_values.dtype == np.uint16 and q.valid_range.dtype == np.uint16
        assert f['cph'].dtype == np.uint8 and f['cph'].flag_values.dtype == np.uint8
        # bounds are (n, 2) and linked from the coordinates
        assert f['lat_bnds'].shape == (NLAT, 2) and f['lat'].bounds == 'lat_bnds'
        assert f['ctp_bnds'].shape == (15, 2) and f['ctp_mids'].bounds == 'ctp_bnds'
        assert (f['lat_bnds'][:, 0] == f['lat'][:] - 0.25).all()
        assert (f['npixel'][:] == 4).all()
        assert f['jch'].dimensions == ('time', 'lat', 'lon', 'cot_mids', 'ctp_mids', 'cph')
        assert f['jch'][0].max() == 100.0 and f['jch'][2].max() == 100.0


def test_generate_jch_file_uses_geolocation_and_config_names(conf, geoloc_file, fake_claas, tmp_path):
    conf.fn_geoloc = geoloc_file
    fake_claas(make_scene(half_cloudy()))
    fn = generate_jch_file(2022, conf, progress=False, times=time_slots(2022)[:2])
    assert fn == str(tmp_path / "jch_2022.nc")
    with netCDF4.Dataset(fn) as f:
        assert f.dimensions['time'].size == 2
        assert (f['npixel'][:] == 4).all()            # from the synthetic geolocation file
        assert f['jch'][1].max() == 100.0
