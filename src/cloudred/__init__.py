"""
cloudred -- joint cloud property histograms and cloud regime labels from CM SAF CLAAS-3.

Two processing steps are provided:

* :mod:`cloudred.jch` aggregates the CLAAS-3 cloud products (SEVIRI, 15 min) onto a
  regular lat/lon grid and writes yearly joint cloud property histogram (JCH) files.
* :mod:`cloudred.regimes` assigns cloud regime labels to the histograms of a JCH file.

Both are available from the command line, see :mod:`cloudred.cli`.
"""

__version__ = "0.1.0"
