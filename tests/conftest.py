"""Shared fixtures: a small synthetic grid, geolocation file and fake CLAAS-3 products."""
import datetime

import netCDF4
import numpy as np
import pytest

import cloudred.jch
from cloudred.config import Config
from cloudred.grid import Region

NLAT, NLON = 6, 8
PIX = 2          # native pixels per grid cell and dimension (4 pixels per cell)
NY, NX = PIX * NLAT + 2 * 1, PIX * NLON + 2 * 1   # one border row/column of pixels outside the grid

COT_BNDS = [0.0, 0.3, 0.6, 1.3, 2.2, 3.6, 5.8, 9.4, 15.0, 23.0, 41.0, 60.0, 80.0, 150.1]
CTP_BNDS = [1.0, 90.0, 180.0, 245.0, 310.0, 375.0, 440.0, 500.0, 560.0, 620.0, 680.0,
            740.0, 800.0, 875.0, 950.0, 1100.0]


@pytest.fixture
def conf(tmp_path):
    return Config(nlat=NLAT, lat_min=40.0, lat_max=43.0, nlon=NLON, lon_min=10.0, lon_max=14.0,
                  cot_bnds=COT_BNDS, ctp_bnds=CTP_BNDS, sza_lims=[95.0, 84.0, 75.0],
                  claas_dir="unused", jch_dir=str(tmp_path), jch_fn_fmt="jch_{0}.nc",
                  crlabel_dir=str(tmp_path), crlabel_fn_fmt="label_{0}.nc")


@pytest.fixture
def geoloc_file(tmp_path, conf):
    """Geolocation file: 2x2 native pixels per grid cell plus a border outside the grid."""
    dlat = (conf.lat_max - conf.lat_min) / conf.nlat / PIX
    dlon = (conf.lon_max - conf.lon_min) / conf.nlon / PIX
    lat_c = conf.lat_min + (np.arange(NY) - 1 + 0.5) * dlat
    lon_c = conf.lon_min + (np.arange(NX) - 1 + 0.5) * dlon
    lat = np.broadcast_to(lat_c[:, None], (NY, NX))
    lon = np.broadcast_to(lon_c[None, :], (NY, NX))
    fn = str(tmp_path / "geoloc.nc")
    with netCDF4.Dataset(fn, "w") as f:
        f.createDimension("offset", 2); f.createDimension("y", NY); f.createDimension("x", NX)
        for name, a in (("lat", lat), ("lon", lon)):
            v = f.createVariable(name, "f4", ("offset", "y", "x"))
            v[:] = np.stack([a, a])
    return fn


@pytest.fixture
def region(conf, geoloc_file):
    conf.fn_geoloc = geoloc_file
    return Region.from_config(conf, 2022)


class FakeVar:
    def __init__(self, a):
        self.a = a

    def __getitem__(self, idx):
        return self.a[idx[1], idx[2]]


class FakeDS:
    """Minimal stand-in for an opened CLAAS-3 file."""
    def __init__(self, variables, platform="MSG > Meteosat-11"):
        self.variables = {k: FakeVar(v) for k, v in variables.items()}
        if platform is not None:
            self.platform = platform

    def close(self):
        pass


def make_scene(cloudy_cells, cot_value=5.0, ctp_value=500.0, cph_value=1):
    """
    Deterministic products: pixels of cloudy cells are cloudy with valid retrievals
    (COT, CTP, phase constant), pixels of the other cells are clear (retrievals masked).
    """
    ilat = np.clip((np.arange(NY) - 1) // PIX, 0, NLAT - 1)
    ilon = np.clip((np.arange(NX) - 1) // PIX, 0, NLON - 1)
    cloudy = cloudy_cells[np.ix_(ilat, ilon)]
    nomask = np.zeros((NY, NX), bool)

    def masked(a, dtype, mask):
        return np.ma.array(np.full((NY, NX), a, dtype=dtype), mask=mask)

    return {
        'cma': FakeDS({'cma': np.ma.array(cloudy.astype(np.int8), mask=nomask),
                       'quality': masked(8, np.int16, nomask)}),
        'cph': FakeDS({'cph': masked(cph_value, np.int8, ~cloudy)}),
        'cot': FakeDS({'cot': masked(cot_value, np.float32, ~cloudy),
                       'processing_flag': masked(0, np.int16, nomask)}),
        'ctp': FakeDS({'ctp': masked(ctp_value, np.float32, ~cloudy),
                       'quality': masked(4096, np.int16, nomask)}),
    }


@pytest.fixture
def fake_claas(monkeypatch):
    """Install a scene (and the names of missing products) as the CLAAS-3 data source."""
    def install(scene, missing=()):
        monkeypatch.setattr(cloudred.jch, "open_claas3",
                            lambda dt, prod, data_dir: None if prod in missing else scene[prod])
    return install


UTC = datetime.timezone.utc
