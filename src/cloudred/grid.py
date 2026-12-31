# SPDX-License-Identifier: GPL-3.0-or-later
"""
Helpers for the lat/lon grid and for the mapping of native SEVIRI pixels to it.

The JCH files are defined on a regular lat/lon grid. Every native SEVIRI pixel
that lies inside the grid is assigned to one grid cell; the pixel counts and
histograms of the cells are accumulated with :func:`hist_nd`.
"""
import datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .claas import read_lat_lon

# Number of 15-minute time slots per day
SLOTS_PER_DAY = 96


def num_days_in_year(year):
    """Number of days in a year, accounting for leap years."""
    return (datetime.date(year + 1, 1, 1) - datetime.date(year, 1, 1)).days


def time_slots(year):
    """
    All 15-minute time slots of a year.

    Returns
    -------
    ndarray of datetime64[s]
        ``num_days_in_year(year) * 96`` time slots, starting at 1 January 00:00 UTC.
    """
    start = np.datetime64("{0:4d}-01-01T00:00:00".format(year))
    return start + np.arange(num_days_in_year(year) * SLOTS_PER_DAY) * np.timedelta64(15 * 60, 's')


def get_mids_from_bnds(x):
    """Calculate bin midpoints from bin boundaries (edges)."""
    return 0.5 * (x[0:-1] + x[1:])


def bin_edges_to_bounds(edges):
    """
    Convert bin edges to CF cell bounds.

    Parameters
    ----------
    edges : array-like, shape=(n+1,)
        Bin edges.

    Returns
    -------
    ndarray, shape=(n, 2)
        Lower and upper edge of each of the n bins.
    """
    edges = np.asarray(edges)
    return np.stack([edges[:-1], edges[1:]], axis=-1)


def get_bbox_slices(mask):
    """
    Get slices corresponding to the bounding box of a 2D boolean mask.

    Raises
    ------
    ValueError
        If the mask has no True values.
    """
    iy, ix = np.where(mask)
    if iy.size == 0 or ix.size == 0:
        raise ValueError("No True values found in the mask.")
    sy = slice(np.min(iy), np.max(iy) + 1)
    sx = slice(np.min(ix), np.max(ix) + 1)
    return sy, sx


def hist_nd(index_tuple, shape, dtype='int16'):
    """
    Calculate an N-dimensional histogram from bin indices.

    Parameters
    ----------
    index_tuple : tuple of ndarray
        One integer index array per dimension (all of the same length).
    shape : tuple of int
        Shape of the histogram.
    dtype : dtype, optional
        Data type of the histogram (default int16).

    Returns
    -------
    ndarray
        Histogram with the number of entries in each bin.

    Raises
    ------
    ValueError
        If an index is outside the histogram (this includes negative indices).
    """
    h = np.zeros(np.prod(shape), dtype=dtype)
    ii = np.ravel_multi_index(index_tuple, shape)
    i_un, cnt = np.unique(ii, return_counts=True)
    h[i_un] = cnt
    return h.reshape(shape)


def _scan_delay(ilat, ilon, sy, sx, region_mask, nlat, nlon):
    """
    Delay between the nominal slot time and the scan of each grid cell.

    SEVIRI scans the disk line by line, so the observation time depends on
    the image line. The delay is derived from the mean line of all native
    pixels in a grid cell and is needed for an accurate sun zenith angle.
    The line number is converted to a delay of ``(3711 - line) / 3`` rotations
    of 0.6 s (3 lines per rotation), rounded to whole rotations.

    Returns
    -------
    ndarray of timedelta64[ms], shape=(nlat, nlon)
    """
    # use Pandas groupby to get the mean line number of each grid cell
    # (flattened dataframe, using ravel_multi_index)
    x = pd.DataFrame({
        "ii": np.ravel_multi_index((ilat, ilon), dims=(nlat, nlon)),
        "line": np.mgrid[sy, sx][0][region_mask]
    })
    x = x.groupby('ii').mean()

    # unravel to the 2D grid
    line = np.zeros((nlat, nlon))
    iy, ix = np.unravel_index(x.index.values, shape=(nlat, nlon))
    line[iy, ix] = x['line'].values

    return (((3711.0 - line) / 3).round() * 600).round().astype("timedelta64[ms]")


@dataclass
class Region:
    """
    Mapping of the native SEVIRI pixels to the lat/lon grid.

    Attributes
    ----------
    sy, sx : slice
        Bounding box of the grid in the native pixel grid (y and x).
    region_mask : ndarray of bool, shape=(sy size, sx size)
        Pixels of the bounding box that lie inside the lat/lon grid.
    ilat, ilon : ndarray of int, 1D
        Grid cell (lat and lon index) of each pixel selected by ``region_mask``
        (in C order).
    npixel : ndarray of int16, shape=(nlat, nlon)
        Number of native pixels in each grid cell.
    scan_delay : ndarray of timedelta64[ms], shape=(nlat, nlon)
        Mean delay of the scan of each grid cell relative to the slot time.
    """
    sy: slice
    sx: slice
    region_mask: np.ndarray
    ilat: np.ndarray
    ilon: np.ndarray
    npixel: np.ndarray
    scan_delay: np.ndarray

    @classmethod
    def from_config(cls, conf, year):
        """
        Find the native pixels that belong to the grid defined in ``conf``.

        Parameters
        ----------
        conf : cloudred.config.Config
            Configuration (uses the grid and ``fn_geoloc``).
        year : int
            Year to process (selects the georeferencing, see
            :func:`cloudred.claas.read_lat_lon`).
        """
        conf.require("fn_geoloc")

        # read auxiliary data file to get the MSG lat/lon grid
        lat, lon = read_lat_lon(conf.fn_geoloc, year)

        # get slices of the bounding box of the region
        mask = (lat >= conf.lat_bnds[0]) & (lat <= conf.lat_bnds[-1]) \
             & (lon >= conf.lon_bnds[0]) & (lon <= conf.lon_bnds[-1])
        sy, sx = get_bbox_slices(mask)

        # subset lat and lon to region
        lat = lat[sy, sx]
        lon = lon[sy, sx]

        # digitize lat and lon
        ilat = np.digitize(lat, conf.lat_bnds) - 1
        ilon = np.digitize(lon, conf.lon_bnds) - 1

        # create region mask
        region_mask = (ilat >= 0) & (ilat < conf.nlat) & (ilon >= 0) & (ilon < conf.nlon)

        # apply to digitized lats/lons
        ilat = ilat[region_mask]
        ilon = ilon[region_mask]

        # get number of pixels in lat/lon grid
        npixel = hist_nd((ilat, ilon), (conf.nlat, conf.nlon))

        scan_delay = _scan_delay(ilat, ilon, sy, sx, region_mask, conf.nlat, conf.nlon)
        return cls(sy=sy, sx=sx, region_mask=region_mask, ilat=ilat, ilon=ilon,
                   npixel=npixel, scan_delay=scan_delay)
