# SPDX-License-Identifier: GPL-3.0-or-later
"""Access to the CM SAF CLAAS-3 input data (European cut-out, SEVIRI)."""
import os

import netCDF4 as nc
import numpy as np

# CLAAS-3 products: product name -> (sub directory, file name prefix)
_PRODUCTS = {
    'cot': ('cpp', 'CPPin'), 'cph': ('cpp', 'CPPin'), 'ct': ('cpp', 'CPPin'),
    'cwp': ('cpp', 'CPPin'), 'reff': ('cpp', 'CPPin'),
    'ctt': ('ctx', 'CTXin'), 'ctp': ('ctx', 'CTXin'), 'cth': ('ctx', 'CTXin'),
    'cma': ('cma', 'CMAin'),
}


def read_lat_lon(fn, year):
    """
    Read the CLAAS-3 geolocation (auxiliary) file.

    Parameters
    ----------
    fn : str
        Name of the auxiliary file with the variables ``lat`` and ``lon``,
        both given for two cases of the georeferencing offset correction
        (first dimension: 0 = not corrected, 1 = corrected).
    year : int
        Year to process. The corrected layer is used for years after 2017,
        the uncorrected layer for 2017 and before.

    Returns
    -------
    lat, lon : ndarray, shape=(ny, nx)
        Latitude and longitude of the native SEVIRI pixels.
    """
    with nc.Dataset(fn) as f:
        offsetflag = 0 if year <= 2017 else 1
        lat = np.array(f.variables['lat'][offsetflag, :, :])
        lon = np.array(f.variables['lon'][offsetflag, :, :])
    return lat, lon


def open_claas3(dt, prod, data_dir, suffix="MD_eu"):
    """
    Open the CLAAS-3 file of a product for one time slot.

    The files are expected in ``<data_dir>/<cpp|ctx|cma>/YYYY/MM/DD/`` and are
    named like ``CPPin20220305123000405SVMSGI1MD_eu.nc`` (prefix ``CPPin``,
    ``CTXin`` or ``CMAin``, time slot ``YYYYMMDDHHMM``, ``00405SVMSG`` and the
    version tag ``I1`` from 2021 on, ``01`` before).

    Parameters
    ----------
    dt : datetime.datetime
        Time slot (nominal scan start).
    prod : str
        Product name: 'cot', 'cph', 'ct', 'cwp' or 'reff' (CPP files), 'ctt',
        'ctp' or 'cth' (CTX files) or 'cma' (cloud mask).
    data_dir : str
        Base directory of the CLAAS-3 data.

    Returns
    -------
    netCDF4.Dataset or None
        The opened file, or None if it does not exist.

    Raises
    ------
    ValueError
        If the product name is unknown.
    """
    try:
        prod_dir, file_prefix = _PRODUCTS[prod]
    except KeyError:
        raise ValueError('Unknown CLAAS product', prod) from None

    # the file name extension depends on the processing version of the data
    ext = 'I1' if dt.year >= 2021 else '01'
    fn = '{prefix}{time:%Y%m%d%H%M}00405SVMSG{ext}{suffix}.nc'.format(
        prefix=file_prefix, time=dt, ext=ext, suffix=suffix if suffix else '')
    dir_ = os.path.join(data_dir, prod_dir, dt.strftime("%Y/%m/%d"))

    # try to open file, return None if file cannot be opened
    try:
        return nc.Dataset(os.path.join(dir_, fn), 'r')
    except FileNotFoundError:
        #print(f'File not found: {os.path.join(dir_, fn)}')
        return None
