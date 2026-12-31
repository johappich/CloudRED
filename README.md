# cloudred

Joint cloud property histograms and cloud regime labels from CM SAF CLAAS-3.

`cloudred` turns the CM SAF CLAAS-3 cloud products (MSG/SEVIRI, 15-minute
repeat cycle) into two CF-1.9 / ACDD-1.3 compliant netCDF4 data sets on a regular
0.5° lat/lon grid over Europe:

1. **JCH files** – one file per year with, for every time slot and grid cell, the
   joint histogram of cloud optical thickness (COT), cloud top pressure (CTP) and
   cloud top phase, the cloud fraction, the pixel counts used for the
   normalisation and bit-coded quality flags.
2. **Label files** – cloud regime labels derived from the histograms of a JCH
   file: the closest regime of each histogram and the fractions of all regimes
   that describe it best.

## Contents

- [Installation](#installation)
- [Input data](#input-data)
- [Configuration](#configuration)
- [Usage](#usage)
- [Output files](#output-files)
- [Quality flag](#quality-flag)
- [Metadata](#metadata)
- [Checking the files](#checking-the-files)
- [Notes and limitations](#notes-and-limitations)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [License, citation, contact](#license-citation-contact)

## Installation

Python ≥ 3.9 is required. From the repository root:

```bash
pip install .            # or: pip install -e .   for development
```

This installs the dependencies `numpy`, `netCDF4`, `scipy`, `pandas` and `tqdm` and
the command `cloudred` (`python -m cloudred` works as well).

## Input data

| What | Setting | Description |
|---|---|---|
| CLAAS-3 products | `claas_dir` | European cut-out of the cloud mask, cloud physical properties and cloud top products, see below |
| Geolocation file | `fn_geoloc` | CLAAS-3 auxiliary file with `lat` and `lon` of the native pixels, given without (0) and with (1) georeferencing offset correction (first dimension); the corrected layer is used for years after 2017 |
| Cloud regime centroids | `centroids` | `.npy`, shape `(n_regimes, 391)`: the flattened (COT, CTP, phase) histogram (390 bins, C order) and the clear-sky fraction as last value, normalised to 1 |
| Cost matrix | `cost_matrix` | `.npy`, shape `(391, 391)`: cost between the histogram bins, used for the (energy) distance between histograms |

The centroids and the cost matrix are only needed for the labels. They are not
part of this repository; put them where the config file points to (e.g. `data/`).

The CLAAS-3 files are expected as

```
<claas_dir>/<cpp|ctx|cma>/YYYY/MM/DD/<PREFIX>YYYYMMDDHHMM00405SVMSG<I1|01>MD_eu.nc
```

with prefix `CPPin` (variables `cot`, `processing_flag`, `cph`; global attribute
`platform`), `CTXin` (`ctp`, `quality`) and `CMAin` (`cma`, `quality`). The version
tag is `I1` from 2021 on and `01` before.

## Configuration

A JSON file (see `config/config_example.json`). Relative paths refer to the
working directory. Unknown keys are ignored.

| Key | Used by | Meaning |
|---|---|---|
| `nlat`, `lat_min`, `lat_max`, `nlon`, `lon_min`, `lon_max` | both | number of cells and outer edges (degrees) of the grid |
| `cot_bnds`, `ctp_bnds` | both | bin edges of cloud optical thickness (1) and cloud top pressure (hPa) |
| `sza_lims` | `jch` | solar zenith angle limits (degrees, descending) between night, twilight, daylight and high sun |
| `fn_geoloc`, `claas_dir` | `jch` | input data, see above |
| `jch_dir`, `jch_fn_fmt` | `jch` | output directory and file name of the JCH files, `{0}` is replaced by the year |
| `crlabel_dir`, `crlabel_fn_fmt` | `label` | same for the label files (the year is taken from the first time slot of the JCH file) |
| `centroids`, `cost_matrix` | `label` | see above |
| `jch_cfdict`, `crlabel_cfdict` | both | optional: CF metadata files that replace the ones shipped with the package |

The histogram dimensions of the label step (13 × 15 × 2 bins) follow from the bin
edges; the centroids must match them.

## Usage

```bash
# JCH file of one year  ->  <jch_dir>/<jch_fn_fmt>
cloudred jch -y 2022 -c config/config_example.json

# cloud regime labels for one or more JCH files  ->  <crlabel_dir>/<crlabel_fn_fmt>
cloudred label -c config/config_example.json /path/to/craas3_jch_2022.v2.nc
```

`cloudred label` processes 96 time slots (one day) at once, which needs several GB
of memory; `--batch-size N` lowers this. Results for other batch sizes may differ
in the last floating point digits.

The processing can also be used as a library:

```python
from cloudred.config import Config
from cloudred.jch import generate_jch_file

conf = Config.from_json("config/config_example.json")
generate_jch_file(2022, conf)
```

## Output files

### JCH file

Dimensions: `time` (all 15-minute slots of the year), `lat`, `lon`, `cot_mids`,
`ctp_mids`, `cph` (0: liquid, 1: ice) and `nv` (2, for the bounds).

| Variable | Dimensions | Description |
|---|---|---|
| `jch` | time, lat, lon, cot_mids, ctp_mids, cph | joint histogram in percent of all valid pixels (pixels with valid cloud mask, COT, CTP and phase, plus clear pixels); the percentage missing to 100 is the clear-sky fraction |
| `cfc` | time, lat, lon | cloud fraction in percent, `100 * ncloudy / (pixels with valid cloud mask)`, only where `cma_valid` is set |
| `nvalid` | time, lat, lon | pixels with valid cloud mask, COT, CTP and phase |
| `nclear`, `ncloudy` | time, lat, lon | clear / cloudy pixels (cloud mask 0 / 1) |
| `npixel` | lat, lon | native SEVIRI pixels per grid cell |
| `qcflag` | time, lat, lon | quality flags, see below |
| `lat`, `lon`, `cot_mids`, `ctp_mids`, `cph`, `time` | | coordinates (cell midpoints) |
| `lat_bnds`, `lon_bnds`, `cot_bnds`, `ctp_bnds` | (coordinate, nv) | lower and upper bin edges |

`jch` and `cfc` are stored as 16-bit integers with `scale_factor = 0.01`
(resolution 0.01 percent), which netCDF libraries apply automatically. `jch`,
`cfc`, `nclear` and `ncloudy` have the fill value −1 and are masked for grid cells
where the products are not valid (see `qcflag`).

### Label file

The label file contains the coordinates, `cfc`, `nvalid`, `nclear`, `ncloudy`,
`npixel` and `qcflag` of the JCH file (without `jch`) and

| Variable | Dimensions | Description |
|---|---|---|
| `cloud_regime` | cloud_regime | coordinate: cloud regime index 0 … 7, with `flag_meanings` `H-Thin H-Medium H-Thick M-Mix M-Thick L-Broken L-Thick Clear` |
| `crlabel` | time, lat, lon | index of the closest cloud regime; masked (fill value −1) where there is no valid histogram |
| `mixed_label` | time, lat, lon, cloud_regime | fractions of the regimes (convex combination of the centroids, sum 1); masked (fill value −1) where there is no valid histogram |
| `centroids` | cot_mids, ctp_mids, cph, cloud_regime | centroids in percent (without the clear-sky component) |

`crlabel` is the regime with the smallest distance `(h − c)ᵀ M (h − c)`, with
`M = −cost_matrix`, between the histogram `h` (flattened, clear-sky fraction
appended, normalised to 1) and the centroid `c`. `mixed_label` are the weights of
the convex combination of the centroids with the smallest distance to `h`.

## Quality flag

`qcflag` is a 16-bit flag per time slot and grid cell. The thresholds are defined
in `src/cloudred/jch.py`. All bits are also documented in the file metadata
(`flag_masks`, `flag_values`, `flag_meanings`).

| Bits | Name | Meaning |
|---|---|---|
| 0 | `cpp_exists` | COT file of the time slot found |
| 1 | `ctx_exists` | CTP file found (and the cloud mask is available) |
| 2 | `cma_exists` | cloud mask file found |
| 3, 4, 5, 15 | `cot_valid`, `ctp_valid`, `cma_valid`, `cph_valid` | valid retrievals for at least 90 % of the native pixels (CTP: of the cloudy pixels) of the cell |
| 6, 7, 8 | `cot_good`, `ctp_good`, `cma_good` | same threshold for pixels that fulfil the quality criteria of the product |
| 9–10 | `night`, `twilight`, `daylight`, `high_sun` | solar zenith angle ≥ 95°, 84–95°, 75–84°, < 75° (`sza_lims`) |
| 11 | `snow_ice` | snow/ice flagged in at least one pixel |
| 12 | `sunglint` | sun glint flagged in at least one pixel |
| 13–14 | `msg2` … `msg4` | satellite Meteosat-9 … -11; 0 stands for Meteosat-8 (`msg1`), but is also set if the COT file is missing or the platform unknown |

For the CTP flags the number of valid (good) pixels is counted as at least 5, so
cells with very few cloudy pixels are not flagged as invalid.

## Metadata

Structure and metadata of the files are not hard-coded but kept in two JSON files
in `src/cloudred/metadata/`: `jch_cfmeta.json` and `label_cfmeta.json`. They list the
global attributes, dimensions and variables (type, shape, attributes, compression
and chunking). A dimension size of `-1` is set from the data by the code.
Edit these files to change attributes; **before publishing a data set, replace
the placeholders for `creator*` and `references` and check `license`.** The label
file inherits the global attributes of the JCH file, those in `label_cfmeta.json`
take precedence. Own metadata files can be set with `jch_cfdict` / `crlabel_cfdict`
in the config file.

The standard names are taken from the CF Standard Name Table (v96 at the time of
writing, `standard_name_vocabulary`).

## Checking the files

```bash
pip install compliance-checker
compliance-checker --test=cf:1.9 --test=acdd:1.3 craas3_jch_2022.v2.nc
```

Expected remaining messages: the dimension order of `jch`, `mixed_label` and
`centroids` (a recommendation – the large variables are not stored with the
non-spatial dimensions first), missing `standard_name` for `jch`, `crlabel`,
`mixed_label` and `centroids` (no suitable CF name exists), recommended but
unused ACDD attributes, and – with some versions of the IOOS checker – a units
message for `cph`: its standard name has no canonical units, and the checker
demands `units` without accepting a value.

## Notes and limitations

- If a single pixel of a time slot lies outside the histogram bins (COT beyond the
  last edge, CTP outside the range, or cloud phase 0), the histograms of the whole
  time slot are set to zero and a warning is logged.
- The label step skips time slots after the last full batch (no effect for whole
  years, as 96 divides the number of slots).
- JCH files written by older versions of this code (variable `hist2d_cot_ctp`) are
  not readable by the label step; the variable is called `jch` now.
- Only the European CLAAS-3 cut-out with the file layout above is supported.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests use small synthetic data (fake CLAAS-3 products, a synthetic geolocation
file) and check, among others, the pixel counts, the normalisation of the
histograms, the error handling for missing products, the metadata of the written
files (e.g. data types of the flag attributes), the consistency between the
quality flag definition in `qcflag.py` and the file metadata, and the cloud regime
assignment.

## Repository layout

```
config/config_example.json     example configuration
data/                          place for centroids and cost matrix (not included)
src/cloudred/
    cli.py                     command line interface
    config.py                  configuration (Config)
    claas.py                   access to the CLAAS-3 input files
    grid.py                    grid helpers, mapping of native pixels to the grid (Region)
    jch.py                     JCH calculation and file creation
    regimes.py                 cloud regime labels and label file creation
    qcflag.py                  definition of the quality flag bits
    cfmeta.py                  netCDF files from the JSON metadata
    sunpos.py                  solar position (third party, GPL-3.0-or-later)
    metadata/                  JSON metadata of the JCH and label files
tests/                         pytest tests
```

## License

Copyright © 2026 <Johannes Happich, e.g. Name, TROPOS>

The code in this repository is free software: you can redistribute it and/or
modify it under the terms of the GNU General Public License as published by the
Free Software Foundation, either version 3 of the License, or (at your option)
any later version. It is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the [LICENSE](LICENSE) file for the full text.

`src/cloudred/sunpos.py` is © 2012–2020 Hartwig Deneke and Jonas Witthuhn (TROPOS),
also licensed under the GPL-3.0-or-later, and is included unchanged.

The data sets produced with this code are distributed under the
[Creative Commons Attribution 4.0 International license (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/).
This license applies to the data, not to the code. The CM SAF CLAAS-3 input data are
subject to their own terms of use.

## References (tba) 
citation of the data sets and of the publication describing the cloud
regimes.

## Contact:
happich@tropos.de
