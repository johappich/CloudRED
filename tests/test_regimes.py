import netCDF4
import numpy as np
import pytest

from cloudred.grid import time_slots
from cloudred.jch import create_jch_file
from cloudred.regimes import (assign_regimes, create_label_file, generate_label_file,
                              qp_simplex_exact)

NCENT = 8
NBIN = 13 * 15 * 2 + 1       # histogram bins + clear-sky fraction


@pytest.fixture
def regime_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(NBIN, NBIN))
    cost_matrix = -(X @ X.T / NBIN + np.eye(NBIN))                # M = -cost_matrix is SPD
    centroids = rng.dirichlet(np.ones(NBIN) * 0.2, size=NCENT)    # histograms normalised to 1
    return centroids, cost_matrix


def test_qp_simplex_recovers_interior_solution():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 5)); A = X @ X.T + np.eye(5)
    w_true = rng.dirichlet(np.ones(5), size=20)                  # strictly inside the simplex
    W = qp_simplex_exact(A, -w_true @ A)                         # minimiser of 0.5 w'Aw - w_true'A w is w_true
    assert np.allclose(W, w_true, atol=1e-8)


def test_qp_simplex_solution_is_on_the_simplex_and_optimal():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(6, 6)); A = X @ X.T + np.eye(6)
    B = rng.normal(size=(50, 6)) * 5                             # many solutions lie on the boundary
    W = qp_simplex_exact(A, B)
    assert (W >= 0).all() and np.allclose(W.sum(1), 1)
    cost = lambda w, b: 0.5 * w @ A @ w + b @ w
    for w, b in zip(W, B):                                       # no random simplex point is better
        trial = rng.dirichlet(np.ones(6), size=200)
        assert cost(w, b) <= min(cost(t, b) for t in trial) + 1e-9


def make_jch_file(conf, region, tmp_path, ntime=4):
    fn = str(tmp_path / "jch_in.nc")
    f = create_jch_file(fn, conf, region, time_slots(2022)[:ntime])
    return f, fn


def test_assign_regimes(conf, region, tmp_path, regime_data):
    centroids, cost_matrix = regime_data
    f, fn = make_jch_file(conf, region, tmp_path)
    # histogram of time slot 1, cell (2, 3) equals centroid 5 (in percent, without clear-sky bin)
    h = np.ma.masked_all(f['jch'].shape)
    h[1, 2, 3] = 100 * centroids[5, :-1].reshape(13, 15, 2)
    f['jch'][:] = h
    f.close()

    with netCDF4.Dataset(fn) as jch_ds:
        shape = jch_ds['jch'].shape[:3]
        crlabel, mixed = np.full(shape, -9, np.int8), np.full(shape + (NCENT,), -9, np.float32)
        assign_regimes(crlabel, mixed, jch_ds, centroids, cost_matrix, batch_size=2, progress=False)

    assert crlabel[1, 2, 3] == 5
    assert np.isclose(mixed[1, 2, 3, 5], 1.0, atol=1e-4) and np.isclose(mixed[1, 2, 3].sum(), 1.0)
    others = np.ones(shape, bool); others[1, 2, 3] = False
    assert (crlabel[others] == -1).all() and (mixed[others] == -1).all()     # no valid histogram


def test_label_file(conf, region, tmp_path, regime_data):
    centroids, cost_matrix = regime_data
    f, fn = make_jch_file(conf, region, tmp_path)
    f.close()

    out = generate_label_file(fn, conf, centroids, cost_matrix, batch_size=2, progress=False)
    assert out == str(tmp_path / "label_2022.nc")
    with netCDF4.Dataset(out) as f:
        assert f.title == "CM SAF CLAAS3-based Cloud Regime Labels"
        assert f.time_coverage_end == "2022-01-01T00:45:00Z"
        assert 'jch' not in f.variables and 'hist2d_cot_ctp' not in f.variables
        assert list(f['cloud_regime'][:]) == list(range(NCENT))
        assert f['cloud_regime'].flag_values.dtype == np.int8
        assert f['crlabel'].dimensions == ('time', 'lat', 'lon')
        assert f['mixed_label'].dimensions == ('time', 'lat', 'lon', 'cloud_regime')
        assert f['centroids'].dimensions == ('cot_mids', 'ctp_mids', 'cph', 'cloud_regime')
        assert np.allclose(f['centroids'][:, :, :, 2].ravel(), 100 * centroids[2, :-1])
        assert f['crlabel'].flag_meanings.split()[-1] == "Clear"
        assert (f['lat_bnds'].shape, f['qcflag'].dtype) == ((6, 2), np.uint16)


def test_label_metadata_must_describe_all_regimes(conf, region, tmp_path):
    f, fn = make_jch_file(conf, region, tmp_path)
    f.close()
    with netCDF4.Dataset(fn) as jch_ds:
        with pytest.raises(ValueError, match="8 cloud regimes"):
            create_label_file(str(tmp_path / "x.nc"), jch_ds, conf, 5)
