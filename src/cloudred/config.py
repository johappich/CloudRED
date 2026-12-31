# SPDX-License-Identifier: GPL-3.0-or-later
"""Configuration of the processing, read from a JSON file."""
import json
from dataclasses import dataclass, field, fields
from typing import List, Optional

import numpy as np

from .grid import get_mids_from_bnds


@dataclass(eq=False)
class Config:
    """
    Settings of the processing. See ``config/config_example.json``.

    The grid and bin settings are required, all other settings only for the
    processing step that uses them (``Config.require`` checks this).

    Parameters
    ----------
    nlat, lat_min, lat_max, nlon, lon_min, lon_max : int or float
        Number of grid cells and outer edges (degrees) of the lat/lon grid.
    cot_bnds, ctp_bnds : list of float
        Bin edges of cloud optical thickness (1) and cloud top pressure (hPa).
    sza_lims : list of float
        Solar zenith angle limits (degrees, descending) between night,
        twilight, daylight and high sun.
    fn_geoloc : str, optional
        CLAAS-3 geolocation (auxiliary) file.
    claas_dir : str, optional
        Base directory of the CLAAS-3 products.
    jch_dir, jch_fn_fmt : str, optional
        Output directory and file name pattern of the JCH files; ``{0}`` is
        replaced by the year.
    crlabel_dir, crlabel_fn_fmt : str, optional
        Same for the label files.
    centroids, cost_matrix : str, optional
        ``.npy`` files with the cloud regime centroids and the cost matrix
        between the histogram bins.
    jch_cfdict, crlabel_cfdict : str, optional
        CF metadata files replacing the ones shipped with the package.

    Notes
    -----
    Relative paths refer to the current working directory. Unknown keys in the
    JSON file are ignored. The attributes ``lat_bnds``, ``lat_mids``,
    ``lon_bnds`` and ``lon_mids`` (edges and midpoints of the grid cells) are
    derived from the grid settings.
    """
    nlat: int
    lat_min: float
    lat_max: float
    nlon: int
    lon_min: float
    lon_max: float
    cot_bnds: List[float]
    ctp_bnds: List[float]
    sza_lims: List[float]

    fn_geoloc: Optional[str] = None
    claas_dir: Optional[str] = None
    jch_dir: Optional[str] = None
    jch_fn_fmt: Optional[str] = None
    crlabel_dir: Optional[str] = None
    crlabel_fn_fmt: Optional[str] = None
    centroids: Optional[str] = None
    cost_matrix: Optional[str] = None
    jch_cfdict: Optional[str] = None
    crlabel_cfdict: Optional[str] = None
    claas3_suffix: Optional[str] = None

    lat_bnds: np.ndarray = field(init=False, repr=False)
    lat_mids: np.ndarray = field(init=False, repr=False)
    lon_bnds: np.ndarray = field(init=False, repr=False)
    lon_mids: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        # convert lists of floats to ndarray
        self.cot_bnds = np.array(self.cot_bnds)
        self.ctp_bnds = np.array(self.ctp_bnds)

        # create lat/lon boundary/midpoint arrays
        self.lat_bnds = np.linspace(self.lat_min, self.lat_max, self.nlat + 1)
        self.lat_mids = get_mids_from_bnds(self.lat_bnds)
        self.lon_bnds = np.linspace(self.lon_min, self.lon_max, self.nlon + 1)
        self.lon_mids = get_mids_from_bnds(self.lon_bnds)

    @classmethod
    def from_json(cls, fn):
        """Read the configuration from a JSON file."""
        with open(fn) as fh:
            raw = json.load(fh)
        known = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def require(self, *names):
        """Raise a ValueError if one of the given settings is not set."""
        missing = [n for n in names if getattr(self, n) is None]
        if missing:
            raise ValueError("missing setting(s) in the config file: " + ", ".join(missing))
