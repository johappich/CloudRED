# SPDX-License-Identifier: GPL-3.0-or-later
"""
Joint cloud property histograms (JCH) from CM SAF CLAAS-3.

For every 15-minute SEVIRI time slot the CLAAS-3 cloud mask (CMA), cloud
physical property (CPP: optical thickness and phase) and cloud top (CTX:
pressure) products are read and aggregated onto the regular lat/lon grid of the
configuration. For each time slot and grid cell this gives

* ``jch``     : joint histogram of cloud optical thickness (COT), cloud top
                pressure (CTP) and cloud top phase (CPH), in percent,
* ``cfc``     : cloud fraction,
* ``nclear``, ``ncloudy``, ``nvalid`` : pixel counts used for the normalisation,
* ``qcflag``  : bit-coded quality flags (see :mod:`cloudred.qcflag`).

:func:`generate_jch_file` creates the file of a whole year. The structure and
all metadata of the file are defined in ``metadata/jch_cfmeta.json``.
"""
import datetime
import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from tqdm import tqdm

from . import sunpos
from .cfmeta import create_file, packaged_metadata, read_cfjson, set_coord, set_data
from .claas import open_claas3
from .grid import (Region, bin_edges_to_bounds, get_mids_from_bnds, hist_nd,
                   time_slots)
from .qcflag import (NIGHT_ENUM, TWILIGHT_ENUM, DAYLIGHT_ENUM, HIGH_SUN_ENUM,
                     CPP_EXISTS_FLAG, CTX_EXISTS_FLAG, CMA_EXISTS_FLAG,
                     COT_VALID_FLAG, CTP_VALID_FLAG, CMA_VALID_FLAG, CPH_VALID_FLAG,
                     COT_GOOD_FLAG, CTP_GOOD_FLAG, CMA_GOOD_FLAG,
                     SNOW_ICE_FLAG, SUNGLINT_FLAG)

logger = logging.getLogger(__name__)

# Minimum fraction of the native pixels of a grid cell that must carry valid
# (or good) retrievals to set the corresponding qcflag bit
MIN_PIXEL_FRACTION = 0.9

# The number of valid (good) CTP pixels is counted as at least this value, so
# that grid cells with very few cloudy pixels are not flagged as invalid
MIN_PIXEL_COUNT_CTP = 5

# Processing flag bits of the CLAAS-3 COT product
COT_BAD_MASK = 256 | 512 | 4096   # bad flags: reflectance outside LUT / NIR negative
COT_SUNGLINT_BIT = 16
COT_SNOW_ICE_BIT = 32

# Quality bits of the CLAAS-3 cloud mask and CTP products that denote good quality
CMA_GOOD_BIT = 8
CTP_GOOD_BIT = 4096


# Products read for every time slot (in the order of processing)
PRODUCTS = ('cma', 'cph', 'cot', 'ctp')


@dataclass
class SlotReport:
    """
    What was missing or went wrong while processing one time slot.

    Pass an instance to :func:`compute_jch_vars` to collect this information;
    :func:`fill_jch_file` summarises it for each day.

    Attributes
    ----------
    missing : list of str
        Products for which the file of the time slot was not found (a subset
        of ``PRODUCTS``).
    histogram_error : bool
        True if the histograms were set to zero because a pixel lies outside
        the histogram bins.
    """
    missing: list = field(default_factory=list)
    histogram_error: bool = False

    @property
    def retrievals_available(self):
        """True if the files of all products were found."""
        return not self.missing


class _Cma(NamedTuple):
    """Cloud mask analysis (pixel level unless noted)."""
    valid: np.ndarray       # valid cloud mask
    nclear: np.ndarray      # number of clear pixels per grid cell
    ncloudy: np.ndarray     # number of cloudy pixels per grid cell
    cfc: np.ndarray         # cloud fraction in percent, NaN for invalid cells
    cell_valid: np.ndarray  # grid cells with valid cloud mask (CMA_VALID_FLAG)


class _Retrieval(NamedTuple):
    """Retrieved values of a product and the mask of the valid pixels."""
    values: np.ndarray
    valid: np.ndarray


def _count_per_cell(region, mask, shape2d):
    """Number of pixels selected by a pixel mask in each grid cell."""
    return hist_nd((region.ilat[mask], region.ilon[mask]), shape2d)


def _init_qcflag(dt, conf, region):
    """Create the qcflag array and set the sun position field (night ... high sun)."""
    # sun zenith angle at the time each grid cell is scanned (numpy needs naive UTC)
    if dt.tzinfo is not None:
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    szen, _ = sunpos.sun_angles(np.datetime64(dt) + region.scan_delay,
                                conf.lat_mids[:, None], conf.lon_mids[None, :])

    # sza_lims are in descending order: night, twilight, daylight, high sun
    qcflag_szen_enum = [NIGHT_ENUM, TWILIGHT_ENUM, DAYLIGHT_ENUM, HIGH_SUN_ENUM]
    return np.take(qcflag_szen_enum, np.digitize(szen, conf.sza_lims))


def _read_cma(dt, conf, region, qcflag, shape2d, report):
    """
    Read and analyse the cloud mask product.

    Sets CMA_EXISTS_FLAG, CMA_VALID_FLAG and CMA_GOOD_FLAG in ``qcflag``.

    Returns
    -------
    _Cma or None
        None if the file does not exist.
    """
    ds = open_claas3(dt, 'cma', data_dir=conf.claas_dir, suffix=conf.claas3_suffix)
    if ds is None:
        report.missing.append('cma')
        logger.debug("no cma for timestep %s", dt)
        return None

    qcflag[:] |= CMA_EXISTS_FLAG

    # read cma and its quality flags, cut out the region
    cma = ds.variables['cma'][0, region.sy, region.sx]
    cma_qual = ds.variables['quality'][0, region.sy, region.sx]
    ds.close()
    # NB: need sufficient data to fill the region mask
    cma = cma[region.region_mask]
    cma_qual = cma_qual[region.region_mask]

    # get valid/good/cloudy/clear masks
    mask_valid = cma.mask == False                       # noqa: E712
    mask_good = (cma_qual.data & CMA_GOOD_BIT) == CMA_GOOD_BIT   # 8 = good in CLAAS-3
    mask_cloudy = cma.data == 1
    mask_clear = cma.data == 0

    # get number of valid/good/clear/cloudy pixels in lat/lon grid
    nvalid = _count_per_cell(region, mask_valid, shape2d)
    ngood = _count_per_cell(region, mask_good, shape2d)
    nclear = _count_per_cell(region, mask_clear, shape2d)
    ncloudy = _count_per_cell(region, mask_cloudy, shape2d)

    # set CMA_VALID_FLAG
    m = nvalid >= MIN_PIXEL_FRACTION * region.npixel
    qcflag[m] |= CMA_VALID_FLAG

    # set CMA_GOOD_FLAG
    m = ngood >= MIN_PIXEL_FRACTION * region.npixel
    qcflag[m] |= CMA_GOOD_FLAG

    # calc. cloud fraction (in percent) where the cloud mask is valid
    m = (qcflag & CMA_VALID_FLAG) == CMA_VALID_FLAG
    cfc = np.full(shape2d, np.nan, dtype=np.float32)
    cfc[m] = 100.0 * ncloudy[m] / nvalid[m]

    return _Cma(valid=mask_valid, nclear=nclear, ncloudy=ncloudy, cfc=cfc, cell_valid=m)


def _read_cph(dt, conf, region, qcflag, shape2d, report):
    """
    Read the cloud phase (CPP product).

    Sets CPH_VALID_FLAG in ``qcflag``.

    Returns
    -------
    _Retrieval or None
        None if the file does not exist.
    """
    ds = open_claas3(dt, 'cph', data_dir=conf.claas_dir, suffix=conf.claas3_suffix)
    if ds is None:
        report.missing.append('cph')
        logger.debug("no cph for timestep %s", dt)
        return None

    cph = ds.variables['cph'][0, region.sy, region.sx]
    ds.close()
    cph = cph[region.region_mask]

    mask_valid = cph.mask == False                       # noqa: E712

    nvalid = _count_per_cell(region, mask_valid, shape2d)

    # set CPH_VALID_FLAG
    m = nvalid >= MIN_PIXEL_FRACTION * region.npixel
    qcflag[m] |= CPH_VALID_FLAG

    return _Retrieval(values=cph, valid=mask_valid)


def _read_cot(dt, conf, region, qcflag, shape2d, report):
    """
    Read the cloud optical thickness (CPP product).

    Sets CPP_EXISTS_FLAG, COT_VALID_FLAG, COT_GOOD_FLAG, the satellite field,
    SUNGLINT_FLAG and SNOW_ICE_FLAG in ``qcflag``.

    Returns
    -------
    _Retrieval or None
        None if the file does not exist.
    """
    ds = open_claas3(dt, 'cot', data_dir=conf.claas_dir, suffix=conf.claas3_suffix)
    if ds is None:
        report.missing.append('cot')
        logger.debug("no cot (cpp) for timestep %s", dt)
        return None

    qcflag[:] |= CPP_EXISTS_FLAG

    # read variables, cut out the region
    cot = ds.variables['cot'][0, region.sy, region.sx]
    cot_qual = ds.variables['processing_flag'][0, region.sy, region.sx]
    cot = cot[region.region_mask]
    cot_qual = cot_qual[region.region_mask]

    # get valid/good masks
    mask_valid = cot.mask == False                       # noqa: E712
    mask_good = ((cot_qual.data & COT_BAD_MASK) == 0) & mask_valid

    # get number of valid/good pixels in lat/lon grid
    nvalid = _count_per_cell(region, mask_valid, shape2d)
    ngood = _count_per_cell(region, mask_good, shape2d)

    # set COT_VALID_FLAG
    m = nvalid >= MIN_PIXEL_FRACTION * region.npixel
    qcflag[m] |= COT_VALID_FLAG

    # set COT_GOOD_FLAG
    m = ngood >= MIN_PIXEL_FRACTION * region.npixel
    qcflag[m] |= COT_GOOD_FLAG

    # set satellite field: platform "... > Meteosat-8" ... "Meteosat-11" -> 0 ... 3
    # (sometimes the platform attribute is "n/a" or missing)
    platform = getattr(ds, "platform", "n/a")
    if platform != "n/a":
        sat_num = int(platform.split(" > ")[-1].split("-")[-1])
        qcflag[:] |= (sat_num - 8) << 13

    # sun-glint: flag cells with at least one affected pixel
    m = (cot_qual & COT_SUNGLINT_BIT) == COT_SUNGLINT_BIT
    n = _count_per_cell(region, m, shape2d)
    qcflag[n > 0] |= SUNGLINT_FLAG

    # snow-ice: flag cells with at least one affected pixel
    m = (cot_qual & COT_SNOW_ICE_BIT) == COT_SNOW_ICE_BIT
    n = _count_per_cell(region, m, shape2d)
    qcflag[n > 0] |= SNOW_ICE_FLAG

    ds.close()
    return _Retrieval(values=cot, valid=mask_valid)


def _read_ctp(dt, conf, region, qcflag, shape2d, cma, report):
    """
    Read the cloud top pressure (CTX product).

    The validity is judged relative to the number of cloudy pixels, so the
    cloud mask is needed. Sets CTX_EXISTS_FLAG, CTP_VALID_FLAG and
    CTP_GOOD_FLAG in ``qcflag``.

    Returns
    -------
    _Retrieval or None
        None if the file or the cloud mask does not exist.
    """
    ds = open_claas3(dt, 'ctp', data_dir=conf.claas_dir, suffix=conf.claas3_suffix)
    if ds is None:
        report.missing.append('ctp')
        logger.debug("no ctp for timestep %s", dt)
        return None
    if cma is None:
        logger.debug("can not validate ctp without cma for timestep %s", dt)
        ds.close()
        return None

    qcflag[:] |= CTX_EXISTS_FLAG

    # read variables, cut out the region
    ctp = ds.variables['ctp'][0, region.sy, region.sx]
    ctp_qual = ds.variables['quality'][0, region.sy, region.sx]
    ctp = ctp[region.region_mask]
    ctp_qual = ctp_qual[region.region_mask]

    # get valid/good masks
    # NB: values are masked for clear-sky
    mask_valid = (ctp.mask == False)                     # noqa: E712
    mask_good = ((ctp_qual.data & CTP_GOOD_BIT) == CTP_GOOD_BIT)

    # get number of valid/good pixels in lat/lon grid
    nvalid = _count_per_cell(region, mask_valid, shape2d)
    ngood = _count_per_cell(region, mask_good, shape2d)

    # set CTP_VALID_FLAG
    # NB: use np.clip to avoid invalid data for very low cloud cover situations
    m = np.clip(nvalid, MIN_PIXEL_COUNT_CTP, None) >= (MIN_PIXEL_FRACTION * cma.ncloudy)
    qcflag[m] |= CTP_VALID_FLAG

    # set CTP_GOOD_FLAG
    # NB: use np.clip to avoid bad data for very low cloud cover situations
    m = np.clip(ngood, MIN_PIXEL_COUNT_CTP, None) >= (MIN_PIXEL_FRACTION * cma.ncloudy)
    qcflag[m] |= CTP_GOOD_FLAG

    ds.close()
    return _Retrieval(values=ctp, valid=mask_valid)


def _joint_histogram(dt, conf, region, shape, mjch, cma, cph, cot, ctp, report):
    """
    Calculate the joint COT/CTP/CPH histogram in percent.

    The pixels with valid cloud mask, COT, CTP and phase are counted in the
    histogram bins and normalised by the number of these pixels plus the number
    of clear pixels; the percentage missing to 100 is the clear-sky fraction.
    Grid cells that are not valid for all products (``mjch``) are set to NaN.

    If a pixel lies outside the bins (e.g. COT above the last bin edge or
    cloud phase 0) the histograms of the whole time slot are set to zero and
    ``report.histogram_error`` is set.

    Returns
    -------
    nvalid : ndarray of int16, shape=(nlat, nlon)
        Number of pixels with valid cloud mask, COT, CTP and phase.
    jch : ndarray of float32, shape=shape
        The histogram.
    """
    # get mask for valid JCH pixels (all four products valid)
    m = ctp.valid & cot.valid & cma.valid & cph.valid

    # get number of valid pixels
    nvalid = hist_nd((region.ilat[m], region.ilon[m]), shape[:2], dtype=np.int16)

    # get JCH
    if np.any(m):
        # digitize COT/CTP/CPH and calc. JCH
        icot = np.digitize(cot.values[m], conf.cot_bnds) - 1
        ictp = np.digitize(ctp.values[m], conf.ctp_bnds) - 1
        # CLAAS phase is 1 (liquid) or 2 (ice), 0 is clear.
        # Assumption: if cot is valid, then cph must have been retrieved,
        # ergo pixel cannot be clear (cph != 0)
        icph = cph.values[m].astype(int) - 1
        try:
            jch = hist_nd((region.ilat[m], region.ilon[m], icot, ictp, icph),
                          shape, dtype=np.float32)
        except (ValueError, AttributeError):
            # hist_nd raises a ValueError if a pixel falls outside the histogram bins
            report.histogram_error = True
            logger.debug(
                "error in deriving histogram from data in timestep %s, histograms set to zero "
                "(values per bin: cot %s, ctp %s, cph %s)", dt,
                np.unique(icot, return_counts=True), np.unique(ictp, return_counts=True),
                np.unique(icph, return_counts=True))
            jch = np.zeros(shape, dtype=np.float32)
    else:
        jch = np.zeros(shape, dtype=np.float32)

    # normalise to percent of all valid pixels (valid JCH pixels + clear pixels)
    jch[mjch, ...] = 100.0 * jch[mjch, ...] / (nvalid + cma.nclear)[mjch, np.newaxis, np.newaxis, np.newaxis]
    jch[~mjch, ...] = np.nan
    return nvalid, jch


def compute_jch_vars(dt, conf, region, report=None):
    """
    Calculate all time-dependent variables of the JCH file for one time slot.

    The CMA, CPH, COT and CTP products are read one after another. Each of
    them sets its qcflag bits (a bit is only set if the product exists and
    enough pixels of a grid cell are valid, see ``MIN_PIXEL_FRACTION``). The
    histogram is only calculated for grid cells for which cloud mask, COT, CTP
    and cloud phase are all valid.

    Parameters
    ----------
    dt : datetime.datetime
        Time slot (nominal scan start), UTC. Naive datetimes are taken as UTC.
    conf : cloudred.config.Config
        Configuration (uses the grid, ``claas_dir`` and ``sza_lims``).
    region : cloudred.grid.Region
        Mapping of the native pixels to the grid.
    report : SlotReport, optional
        Is filled with the products that are missing for the time slot and
        with histogram problems.

    Returns
    -------
    dict
        Arrays keyed by variable name: ``qcflag``, ``jch``, ``nvalid``, ``cfc``,
        ``nclear`` and ``ncloudy``. Masked values are written as fill values.
        Without cloud mask the cloud fraction is masked and the counts are 0;
        without histogram, the histogram is masked and ``nvalid`` is 0.
    """
    if report is None:
        report = SlotReport()
    var_jch = {}

    # shape of the grid + histogram: (lat, lon, cot, ctp, cph)
    shape = (conf.nlat, conf.nlon, len(conf.cot_bnds) - 1, len(conf.ctp_bnds) - 1, 2)

    qcflag = _init_qcflag(dt, conf, region)

    # read and analyse the products
    cma = _read_cma(dt, conf, region, qcflag, shape[:2], report)
    if cma is not None:
        # grid cells without valid cloud mask are masked
        m = cma.cell_valid
        var_jch["cfc"] = np.ma.array(cma.cfc, mask=~m)
        var_jch["nclear"] = np.ma.array(cma.nclear, mask=~m, dtype=np.int16)
        var_jch["ncloudy"] = np.ma.array(cma.ncloudy, mask=~m, dtype=np.int16)

    cph = _read_cph(dt, conf, region, qcflag, shape[:2], report)
    cot = _read_cot(dt, conf, region, qcflag, shape[:2], report)
    ctp = _read_ctp(dt, conf, region, qcflag, shape[:2], cma, report)

    # generate the COT/CTP/CPH histogram for cells where all products are valid
    sm = CMA_VALID_FLAG | COT_VALID_FLAG | CTP_VALID_FLAG | CPH_VALID_FLAG
    mjch = (qcflag & sm) == sm
    if np.any(mjch):
        nvalid, jch = _joint_histogram(dt, conf, region, shape, mjch, cma, cph, cot, ctp, report)
        var_jch['nvalid'] = np.ma.array(nvalid, mask=False)
        var_jch['jch'] = np.ma.array(jch, mask=np.isnan(jch))

    # add qcflag to dict
    var_jch['qcflag'] = qcflag.astype(np.uint16)

    # add "missing" data info for CMA: cloud fraction masked, counts set to 0
    if np.all((qcflag & CMA_EXISTS_FLAG) == 0):
        var_jch["cfc"] = np.ma.array(np.zeros(shape[:2], dtype=np.float32), mask=True)
        var_jch["nclear"] = np.ma.array(np.zeros(shape[:2], dtype=np.int16), mask=False)
        var_jch["ncloudy"] = np.ma.array(np.zeros(shape[:2], dtype=np.int16), mask=False)

    # add "missing" data info for JCH: histogram masked, count set to 0
    if 'jch' not in var_jch:
        var_jch['nvalid'] = np.ma.array(np.zeros(shape[:2], dtype=np.int16), mask=False)
        var_jch['jch'] = np.ma.array(np.zeros(shape, dtype=np.float32), mask=True)

    return var_jch


def _iso_duration(seconds):
    """ISO 8601 duration of a number of seconds, e.g. ``P365D``."""
    days, rem = divmod(int(seconds), 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    out = f"P{days}D" if days else "P"
    if hours or minutes or secs:
        out += "T" + (f"{hours}H" if hours else "") + (f"{minutes}M" if minutes else "") \
                   + (f"{secs}S" if secs else "")
    return out if out != "P" else "PT0S"


def create_jch_file(fn, conf, region, times, clobber=True):
    """
    Create the JCH netCDF file: all metadata, coordinates and static variables.

    The structure is read from ``metadata/jch_cfmeta.json`` (or ``conf.jch_cfdict``).
    Dimensions with size -1 in this file get their size from the coordinate
    values set here.

    Parameters
    ----------
    fn : str
        Name of the file to create.
    conf : cloudred.config.Config
        Configuration (grid, bins).
    region : cloudred.grid.Region
        Mapping of the native pixels to the grid (provides ``npixel``).
    times : ndarray of datetime64
        Time slots of the file (15 minutes apart).
    clobber : bool, optional
        Overwrite an existing file.

    Returns
    -------
    netCDF4.Dataset
        The opened (writable) file. The time-dependent variables are still empty.
    """
    # load JSON CF-Metadata
    cfdict = read_cfjson(conf.jch_cfdict or packaged_metadata("jch_cfmeta.json"))

    # set lat/lon and COT/CTP bin midpoints, CPH coordinate (0: liquid, 1: ice)
    set_coord(cfdict, 'lat', conf.lat_mids)
    set_coord(cfdict, 'lon', conf.lon_mids)
    set_coord(cfdict, 'cot_mids', get_mids_from_bnds(conf.cot_bnds))
    set_coord(cfdict, 'ctp_mids', get_mids_from_bnds(conf.ctp_bnds))
    set_coord(cfdict, 'cph', [0, 1])

    # set bin bounds, shape (n, 2): lower and upper edge of each bin
    for v, edges in (('lat_bnds', conf.lat_bnds), ('lon_bnds', conf.lon_bnds),
                     ('cot_bnds', conf.cot_bnds), ('ctp_bnds', conf.ctp_bnds)):
        set_data(cfdict, v, bin_edges_to_bounds(edges))

    # set time coordinate values (seconds since 1970-01-01)
    epoch_unix = np.datetime64("1970-01-01T00:00:00")
    set_coord(cfdict, "time", (times - epoch_unix) / np.timedelta64(1, 's'))

    f = create_file(fn, cfdict, clobber=clobber)

    # init qcflag variable (all time steps are overwritten later)
    f['qcflag'][:] = 0

    # add dynamic ACDD annotations
    iso_time_fmt = "%Y-%m-%dT%H:%M:%SZ"
    now = datetime.datetime.now(datetime.timezone.utc).strftime(iso_time_fmt)
    lat_min, lat_max = float(conf.lat_min), float(conf.lat_max)   # outer edges
    lon_min, lon_max = float(conf.lon_min), float(conf.lon_max)
    slot = np.timedelta64(15 * 60, 's')
    f.setncatts({
        # min/max refer to the grid cell midpoints (the coordinate values)...
        "geospatial_lat_min": float(conf.lat_mids.min()),
        "geospatial_lat_max": float(conf.lat_mids.max()),
        "geospatial_lon_min": float(conf.lon_mids.min()),
        "geospatial_lon_max": float(conf.lon_mids.max()),
        # ...the outer cell edges are given as polygon (lat lon order, EPSG:4326)
        "geospatial_bounds": (f"POLYGON(({lat_min} {lon_min}, {lat_max} {lon_min}, "
                              f"{lat_max} {lon_max}, {lat_min} {lon_max}, {lat_min} {lon_min}))"),
        "time_coverage_start": times[0].item().strftime(iso_time_fmt),
        "time_coverage_end": times[-1].item().strftime(iso_time_fmt),
        "time_coverage_duration": _iso_duration(((times[-1] - times[0]) + slot) / np.timedelta64(1, 's')),
        "date_created": now,
        "creation_date": now,
        "history": f"{now}: created with cloudred (jch) for the year {times[0].item().year}",
    })

    # save number of pixels
    f['npixel'][:, :] = region.npixel
    return f


def _times(n):
    return f"{n} time" if n == 1 else f"{n} times"


def day_summary(day, n_slots, n_available, missing, n_histogram_errors):
    """
    Text of the warning for one day, or None if there is nothing to report.

    Parameters
    ----------
    day : datetime.date
        The day.
    n_slots : int
        Number of time slots processed on this day (96 for a whole day).
    n_available : int
        Number of time slots for which the files of all products were found.
    missing : dict
        Product name -> number of time slots without file of that product.
    n_histogram_errors : int
        Number of time slots with histograms set to zero because of pixels
        outside the histogram bins.

    Returns
    -------
    str or None
        For example::

            only 93/96 retrievals available for day 2022-03-05
            missing data (timesteps): cma (2 times), cot (3 times)
    """
    if n_available == n_slots and not n_histogram_errors:
        return None
    lines = []
    if n_available < n_slots:
        lines.append(f"only {n_available}/{n_slots} retrievals available for day {day}")
        lines.append("missing data (timesteps): "
                     + ", ".join(f"{p} ({_times(missing[p])})" for p in PRODUCTS if missing.get(p)))
    else:
        lines.append(f"{n_available}/{n_slots} retrievals available for day {day}")
    if n_histogram_errors:
        lines.append("histograms set to zero because of pixels outside the histogram bins "
                     f"(timesteps): {n_histogram_errors}")
    return "\n".join(lines)


class _DayStats:
    """Collects the SlotReports of the time slots of one day."""

    def __init__(self, day):
        self.day = day
        self.n_slots = 0
        self.n_available = 0
        self.missing = Counter()
        self.n_histogram_errors = 0

    def add(self, report):
        self.n_slots += 1
        self.n_available += report.retrievals_available
        self.missing.update(report.missing)
        self.n_histogram_errors += report.histogram_error

    def log(self):
        """Log one warning for the day, if something is missing or went wrong."""
        message = day_summary(self.day, self.n_slots, self.n_available, self.missing,
                              self.n_histogram_errors)
        if message:
            logger.warning("%s", message)


def fill_jch_file(f, conf, region, progress=True):
    """
    Calculate and write the time-dependent variables for all time slots of a file.

    Missing products and histogram problems are not logged for every time slot
    but summarised in one warning per day (UTC), see :func:`day_summary`.

    Parameters
    ----------
    f : netCDF4.Dataset
        File created by :func:`create_jch_file`.
    conf : cloudred.config.Config
    region : cloudred.grid.Region
    progress : bool, optional
        Show a progress bar.
    """
    stats = None
    for ts in tqdm(range(len(f.dimensions['time'])), disable=not progress):

        # get datetime from time variable in file
        timestamp = f.variables['time'][ts]
        dt = datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc)

        # a new day starts: report the previous one
        if stats is None or stats.day != dt.date():
            if stats is not None:
                stats.log()
            stats = _DayStats(dt.date())

        # get JCH variables for timeslot and write them to the data file
        # (netCDF4 casts the NaN below the masked values of the packed variables
        # to integers before it replaces them by the fill value: ignore this)
        report = SlotReport()
        for k, v in compute_jch_vars(dt, conf, region, report).items():
            with np.errstate(invalid='ignore'):
                f[k][ts, ...] = v[:]
        stats.add(report)

    if stats is not None:
        stats.log()


def generate_jch_file(year, conf, progress=True, times=None):
    """
    Generate the JCH file of one year.

    The file is written to ``conf.jch_dir`` with the name ``conf.jch_fn_fmt``
    (formatted with the year).

    Parameters
    ----------
    year : int
        The year to process.
    conf : cloudred.config.Config
        Configuration with the input and output settings.
    progress : bool, optional
        Show a progress bar.
    times : ndarray of datetime64, optional
        Time slots to process (15 minutes apart). Default: all slots of the
        year. Use this only for tests or partial runs, the label step and the
        file name assume a whole year.

    Returns
    -------
    str
        Name of the created file.
    """
    conf.require("fn_geoloc", "claas_dir", "jch_dir", "jch_fn_fmt", "claas3_suffix", "lat_bnds", "lon_bnds", "cot_bnds", "ctp_bnds", "sza_lims")

    region = Region.from_config(conf, year)

    fn = os.path.join(conf.jch_dir, conf.jch_fn_fmt.format(year))
    logger.info("Creating %s", fn)
    f = create_jch_file(fn, conf, region, time_slots(year) if times is None else times)
    try:
        fill_jch_file(f, conf, region, progress=progress)
    finally:
        f.close()
    return fn