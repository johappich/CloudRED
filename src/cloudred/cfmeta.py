# SPDX-License-Identifier: GPL-3.0-or-later
"""
Create CF-compliant netCDF files from a CF-JSON-like metadata description.

The structure and all metadata of the output files are kept in JSON files
(``metadata/jch_cfmeta.json`` and ``metadata/label_cfmeta.json``) that have the
three sections

``attributes``
    Global attributes (name -> value).
``dimensions``
    Dimension name -> size. ``-1`` marks a size that is set from the data
    (see :func:`set_coord`), ``null`` an unlimited dimension.
``variables``
    Variable name -> dict with ``type`` (numpy type string, e.g. ``"f8"``),
    ``shape`` (list of dimension names), ``attributes`` and optionally
    ``encoding`` (keyword arguments of ``netCDF4.Dataset.createVariable``,
    e.g. compression and chunk sizes) and ``data``.

See https://cf-json.org for the original idea.
"""
import json
import os
from importlib import resources
from pathlib import Path

import netCDF4 as nc
import numpy as np

# list-valued attributes that must have the same data type as their variable
# (CF conventions sec. 2.5.1 and 3.5); JSON lists would end up as int64
TYPED_LIST_ATTRIBUTES = ('flag_masks', 'flag_values', 'valid_range')


def packaged_metadata(name):
    """Path-like object of a metadata file shipped with the package."""
    return resources.files("cloudred") / "metadata" / name


def val2type(val, dtype):
    """Convert a scalar to the numpy type given by a type string such as ``"i2"``."""
    return np.dtype(dtype).type(val)


def read_cfjson(source):
    """
    Read a CF-JSON like metadata file.

    ``_FillValue`` and the list attributes in ``TYPED_LIST_ATTRIBUTES`` are
    converted to the data type of their variable.

    Parameters
    ----------
    source : str, os.PathLike or importlib.resources Traversable
        The file to read.

    Returns
    -------
    dict
        The sections ``attributes``, ``dimensions`` and ``variables``.
    """
    if isinstance(source, (str, os.PathLike)):
        source = Path(source)
    cf = json.loads(source.read_text(encoding="utf-8"))

    for var in cf['variables'].values():
        atts = var.setdefault('attributes', {})
        if '_FillValue' in atts:
            atts['_FillValue'] = val2type(atts['_FillValue'], var['type'])
        for att in TYPED_LIST_ATTRIBUTES:
            if att in atts:
                atts[att] = [val2type(x, var['type']) for x in atts[att]]
    return cf


def set_coord(cfdict, name, values):
    """Set the values of a coordinate variable and the size of its dimension."""
    values = np.array(values)
    cfdict['dimensions'][name] = len(values)
    cfdict['variables'][name]['data'] = values


def set_data(cfdict, name, values):
    """Set the values of a variable (dimensions must be set otherwise)."""
    cfdict['variables'][name]['data'] = np.asarray(values)


def create_file(fname, cfdict, clobber=True):
    """
    Create a netCDF4 file from a metadata dictionary.

    Global attributes, dimensions and variables are created, and the data of
    variables that have a ``data`` entry is written. Chunk sizes given in an
    ``encoding`` are limited to the size of the dimensions.

    Parameters
    ----------
    fname : str
        Name of the file.
    cfdict : dict
        Metadata as returned by :func:`read_cfjson`.
    clobber : bool, optional
        Overwrite an existing file.

    Returns
    -------
    netCDF4.Dataset
        The file, opened for writing.

    Raises
    ------
    ValueError
        If the size of a dimension is still -1.
    """
    dims = cfdict['dimensions']
    unset = [name for name, size in dims.items() if size == -1]
    if unset:
        raise ValueError("size of dimension(s) not set: " + ", ".join(unset))

    f = nc.Dataset(fname, "w", clobber=clobber)

    f.setncatts(cfdict['attributes'])

    for name, size in dims.items():
        f.createDimension(name, size)

    for name, var in cfdict['variables'].items():
        atts = dict(var['attributes'])
        fill_value = atts.pop('_FillValue', None)
        encoding = dict(var.get('encoding', {}))
        if 'chunksizes' in encoding:
            sizes = [dims[d] for d in var['shape']]
            encoding['chunksizes'] = [c if s is None else min(c, s)
                                      for c, s in zip(encoding['chunksizes'], sizes)]
        f.createVariable(name, var['type'], var['shape'], fill_value=fill_value, **encoding)
        f[name].setncatts(atts)
        if 'data' in var:
            f[name][:] = var['data']
    return f
