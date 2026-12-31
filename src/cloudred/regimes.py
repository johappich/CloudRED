# SPDX-License-Identifier: GPL-3.0-or-later
"""
Cloud regime labels for joint cloud property histograms.

Every joint cloud property histogram (JCH) of a JCH file (see
:mod:`cloudred.jch`) is compared with a set of cloud regime centroids. For each
time slot and grid cell the label file contains

* ``crlabel``     : index of the closest cloud regime,
* ``mixed_label`` : fractions of all cloud regimes that describe the histogram
                    best (a convex combination of the centroids),

plus ``centroids`` and a copy of the coordinates, ``cfc``, the pixel counts and
``qcflag`` of the JCH file. The metadata of the copied variables comes from
``metadata/jch_cfmeta.json``, the metadata of the label variables from
``metadata/label_cfmeta.json``.

Inputs
------
centroids : ``.npy``, shape (n_regimes, 391)
    Centroids as histograms normalised to 1. The first 390 values are the
    flattened (cot, ctp, phase) histogram (C order), the last one is the
    clear-sky fraction.
cost_matrix : ``.npy``, shape (391, 391)
    Cost matrix between the 391 histogram bins, used for the (energy) distance
    between histograms.
"""
import datetime
import logging
import os

import netCDF4 as nc
import numpy as np
from scipy.linalg import solve
from tqdm import tqdm

from .cfmeta import create_file, packaged_metadata, read_cfjson

logger = logging.getLogger(__name__)


def qp_simplex_exact(A, B, tol=1e-10, max_iter=50):
    """
    Solve many small convex quadratic programs on the probability simplex.

    For every row b of B, solve::

        minimize    0.5 * w' A w + b' w
        subject to  sum(w) = 1,  w >= 0

    with an active-set method: the problem is solved on the current support
    (the weights that are allowed to be non-zero) with the equality constraint
    only. Weights that become negative are dropped from the support; weights
    that were dropped but would reduce the cost are added again. Scenes with
    the same support are solved together.

    Parameters
    ----------
    A : ndarray, shape=(k, k)
        Symmetric positive definite matrix.
    B : ndarray, shape=(n, k)
        One linear term b per row.
    tol : float, optional
        Tolerance for negative weights and for the optimality check.
    max_iter : int, optional
        Maximum number of active-set iterations.

    Returns
    -------
    W : ndarray, shape=(n, k)
        Optimal weights for each row of B (non-negative, rows sum to 1).
    """
    A = np.asarray(A, float)
    B = np.atleast_2d(B)
    n, k = B.shape
    S = np.ones((n, k), bool)                 # current support per scene
    W = np.zeros((n, k))
    done = np.zeros(n, bool)

    for _ in range(max_iter):
        todo = np.where(~done)[0]
        if todo.size == 0:
            break
        # group the open scenes by support pattern
        keys, inv = np.unique(S[todo], axis=0, return_inverse=True)
        inv = inv.ravel()
        for g, s in enumerate(keys):
            idx = todo[inv == g]
            Ass = A[np.ix_(s, s)]
            Ainv1 = solve(Ass, np.ones(s.sum()), assume_a="pos")
            Ainvb = solve(Ass, B[np.ix_(idx, s)].T, assume_a="pos")   # (|s|, m)
            lam = (1 + Ainvb.sum(0)) / Ainv1.sum()
            Wg = np.zeros((len(idx), k))
            Wg[:, s] = (lam[None, :] * Ainv1[:, None] - Ainvb).T
            W[idx] = Wg

        # primal feasibility: drop the most negative weight of each scene
        neg = W[todo] < -tol
        bad = neg.any(1)
        for i in todo[bad]:
            j = np.argmin(W[i])
            S[i, j] = False
        # dual feasibility check for the rest: a fixed-to-zero weight must have
        # non-negative reduced cost  g_j = (A w + b)_j - lam  >= 0
        ok = todo[~bad]
        if ok.size:
            grad = W[ok] @ A + B[ok]                               # (m, k)
            lam_ok = (grad * (W[ok] > 0)).sum(1) / np.maximum((W[ok] > 0).sum(1), 1)
            red = grad - lam_ok[:, None]
            viol = (~S[ok]) & (red < -tol)
            any_v = viol.any(1)
            for r in np.where(any_v)[0]:
                j = np.where(viol[r])[0][np.argmin(red[r][viol[r]])]
                S[ok[r], j] = True
            done[ok[~any_v]] = True

    W = np.maximum(W, 0)
    return W / W.sum(1, keepdims=True)


def assign_regimes(crlabel_var, mixed_label_var, jch_ds, centroids, cost_matrix,
                   batch_size=96, progress=True):
    """
    Calculate the cloud regime labels and write them to the label variables.

    Each histogram is flattened, the clear-sky fraction (100 minus the sum of
    the histogram, clipped to 0-100) is appended as last bin, and the result is
    normalised to 1. With ``M = -cost_matrix`` and the centroids ``C``:

    * ``crlabel`` is the index of the centroid with the smallest distance
      (h - c)' M (h - c) to the histogram h,
    * ``mixed_label`` are the weights ``w`` of the convex combination of the
      centroids that minimises the distance to h (:func:`qp_simplex_exact`).

    Grid cells without a valid histogram are set to -1.

    Parameters
    ----------
    crlabel_var : netCDF4.Variable
        The label variable, shape (time, lat, lon).
    mixed_label_var : netCDF4.Variable
        The mixed label variable, shape (time, lat, lon, n_regimes).
    jch_ds : netCDF4.Dataset
        The JCH dataset, with the histogram in the variable ``jch``.
    centroids : ndarray, shape=(n_regimes, 391)
        The centroids representing the cloud regimes.
    cost_matrix : ndarray, shape=(391, 391)
        Cost matrix between the histogram bins.
    batch_size : int, optional
        The number of time slots to process at once (default 96, one day).
        Time slots after the last full batch are not processed.
    progress : bool, optional
        Show a progress bar.
    """

    # determine number of batches
    num_timeslots = jch_ds.dimensions["time"].size
    num_batches = num_timeslots // batch_size

    # loop over batches
    for i in tqdm(range(num_batches), "day", disable=not progress):

        # get slice with batch_size elements
        s = slice(i * batch_size, (i + 1) * batch_size)

        # get histograms of the batch, shape (time, lat, lon, cot, ctp, cph)
        h = jch_ds['jch'][s, ...]

        # flatten the histogram data to treat it as a pdf on 391 bins
        h = h.reshape(*h.shape[:3], np.prod(h.shape[3:]))

        # calculate 391st dimension (clear sky fraction) to get a prob distribution
        # (if data histogram entries are in percent, if in fraction use 1 instead of 100)
        h = np.ma.concatenate([h, np.ma.stack([np.ma.clip(100 - np.ma.sum(h, axis=-1), 0, 100)], axis=-1)], axis=-1)

        # renormalize
        h = h / h.sum(axis=-1).reshape(h.shape[:-1] + (1,))

        # flatten time, lat and lon, keep only the valid histograms
        n_t, n_lat, n_lon, d = h.shape
        n_cent = centroids.shape[0]
        H_flat = h.reshape(-1, d)                       # shape: (n_t*n_lat*n_lon, d)
        mask = np.all(H_flat.mask, axis=-1)
        H_flat_unmasked = H_flat[~mask, :]

        H = np.asarray(H_flat_unmasked)
        M = np.asarray(-cost_matrix)
        C = np.asarray(centroids)

        # distance terms: H M C' (histograms x centroids), C M C' (centroids x centroids)
        PMC = H @ M @ C.T
        CMC = C @ M @ C.T

        # mixed label: fractions of the cloud regimes
        mixed_labels_unmasked = qp_simplex_exact(CMC, -PMC)
        mixed_labels_flat = np.ma.empty((n_t * n_lat * n_lon, n_cent), dtype=float)
        mixed_labels_flat[mask, :] = -1
        mixed_labels_flat[~mask, :] = mixed_labels_unmasked
        mixed_labels = mixed_labels_flat.reshape(n_t, n_lat, n_lon, n_cent)

        # label: closest centroid (the term h M h is the same for all centroids)
        cr_label_flat = np.full(H_flat.shape[0], -1)
        cr_label_flat[~mask] = np.ma.argmin(np.diag(CMC)[None, :] - 2 * PMC, axis=-1)
        cr_label = cr_label_flat.reshape(n_t, n_lat, n_lon)

        # write labels into netcdf4 dataset
        crlabel_var[s, :] = cr_label
        mixed_label_var[s, :] = mixed_labels


def create_label_file(fn, jch_ds, conf, n_regimes, clobber=True):
    """
    Create the label file: metadata, coordinates and the copied JCH variables.

    All variables of the JCH file except the histogram itself are copied
    (coordinates, bounds, pixel counts, qcflag, cfc). Metadata of these
    variables comes from ``metadata/jch_cfmeta.json`` (or ``conf.jch_cfdict``),
    metadata of the label variables (``cloud_regime``, ``crlabel``,
    ``mixed_label``, ``centroids``) from ``metadata/label_cfmeta.json`` (or
    ``conf.crlabel_cfdict``). Global attributes are taken from the JCH file,
    overridden by the global attributes of the label metadata (e.g. title),
    with new creation date and history.

    Parameters
    ----------
    fn : str
        Name of the file to create.
    jch_ds : netCDF4.Dataset
        The JCH dataset.
    conf : cloudred.config.Config
        Configuration.
    n_regimes : int
        Number of cloud regimes (number of centroids).
    clobber : bool, optional
        Overwrite an existing file.

    Returns
    -------
    netCDF4.Dataset
        The opened (writable) file. The label variables are still empty.

    Raises
    ------
    ValueError
        If the label metadata describes a different number of cloud regimes.
    """

    # read-in cf-metadata for the variables copied from the JCH file
    cfdict = read_cfjson(conf.jch_cfdict or packaged_metadata("jch_cfmeta.json"))

    # drop JCH variable: the histogram itself is not copied
    del cfdict['variables']['jch']

    # variable names to copy
    vars_to_copy = list(cfdict['variables'].keys())

    # read-in cf-metadata for the label variables
    label_cfdict = read_cfjson(conf.crlabel_cfdict or packaged_metadata("label_cfmeta.json"))

    # global attributes: from the JCH file, overridden by the label metadata
    for att in jch_ds.ncattrs():
        cfdict['attributes'][att] = getattr(jch_ds, att)
    cfdict['attributes'].update(label_cfdict['attributes'])
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cfdict['attributes']['date_created'] = now
    cfdict['attributes']['creation_date'] = now
    cfdict['attributes']['history'] = (
        f"{now}: created with cloudred (label) from {os.path.basename(jch_ds.filepath())}\n"
        + getattr(jch_ds, 'history', '')).strip()

    # set dimensions: same as in the JCH file, plus the cloud regime dimension
    for name in cfdict['dimensions']:
        cfdict['dimensions'][name] = jch_ds.dimensions[name].size
    cfdict['dimensions'].update(label_cfdict['dimensions'])

    # add the label variables
    cfdict['variables'].update(label_cfdict['variables'])

    # set cloud regime coordinate (the metadata must describe all regimes)
    n_described = len(cfdict['variables']['cloud_regime']['attributes']['flag_values'])
    if n_described != n_regimes:
        raise ValueError(f"the label metadata describes {n_described} cloud regimes, "
                         f"but there are {n_regimes} centroids")
    cfdict['dimensions']['cloud_regime'] = n_regimes
    cfdict['variables']['cloud_regime']['data'] = np.arange(n_regimes, dtype=np.int8)

    f = create_file(fn, cfdict, clobber=clobber)

    # copy data
    for v in vars_to_copy:
        f[v][:] = jch_ds[v][:]

    return f


def generate_label_file(fn_jch, conf, centroids, cost_matrix, batch_size=96, progress=True):
    """
    Generate the label file for a JCH file.

    The file is written to ``conf.crlabel_dir`` with the name
    ``conf.crlabel_fn_fmt``, formatted with the year of the first time slot of
    the JCH file.

    Parameters
    ----------
    fn_jch : str
        Name of the JCH file.
    conf : cloudred.config.Config
        Configuration.
    centroids : ndarray, shape=(n_regimes, 391)
        The cloud regime centroids.
    cost_matrix : ndarray, shape=(391, 391)
        Cost matrix between the histogram bins.
    batch_size : int, optional
        Number of time slots processed at once, see :func:`assign_regimes`.
    progress : bool, optional
        Show a progress bar.

    Returns
    -------
    str
        Name of the created file.
    """
    conf.require("crlabel_dir", "crlabel_fn_fmt")
    n_regimes = centroids.shape[0]

    with nc.Dataset(fn_jch, 'r') as jch_ds:

        # get the file name from the year of the first time slot
        t = jch_ds.variables['time']
        year = nc.num2date(t[0], t.units, getattr(t, 'calendar', 'standard'),
                           only_use_cftime_datetimes=False, only_use_python_datetimes=True).year
        fn = os.path.join(conf.crlabel_dir, conf.crlabel_fn_fmt.format(year))

        logger.info("Creating %s", fn)
        f = create_label_file(fn, jch_ds, conf, n_regimes, clobber=True)
        try:
            # save centroids: drop the clear-sky bin, convert to percent and
            # reshape to the (cot, ctp, cph) histogram bins
            n_cot, n_ctp, n_cph = (jch_ds.dimensions[d].size for d in ('cot_mids', 'ctp_mids', 'cph'))
            f['centroids'][:, :, :, :] = 100 * centroids[:, :-1].T.reshape(n_cot, n_ctp, n_cph, n_regimes)

            logger.info("Labeling %s", os.path.basename(fn_jch))
            assign_regimes(f['crlabel'], f['mixed_label'], jch_ds, centroids, cost_matrix,
                           batch_size=batch_size, progress=progress)
        finally:
            f.close()
    return fn
