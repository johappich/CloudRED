# SPDX-License-Identifier: GPL-3.0-or-later
"""
Bit definitions of the quality flag (``qcflag``) of the JCH files.

Each time slot and grid cell has one 16-bit flag. Single bits are flags, a
few bits form fields (enums) that hold one of several values. The meaning of
the bits is also documented in the ``qcflag`` variable of the files (see
``metadata/jch_cfmeta.json``), and ``tests/test_qcflag.py`` checks that the
definitions here and the file metadata agree.

======  =============================  ======================================
bits    name                           meaning
======  =============================  ======================================
0       ``CPP_EXISTS_FLAG``            COT product file of the time slot found
1       ``CTX_EXISTS_FLAG``            CTP product file found (and cloud mask)
2       ``CMA_EXISTS_FLAG``            cloud mask file found
3       ``COT_VALID_FLAG``             valid COT for >= 90 % of the pixels
4       ``CTP_VALID_FLAG``             valid CTP for >= 90 % of the cloudy pixels
5       ``CMA_VALID_FLAG``             valid cloud mask for >= 90 % of the pixels
6       ``COT_GOOD_FLAG``              good COT quality for >= 90 % of the pixels
7       ``CTP_GOOD_FLAG``              good CTP quality for >= 90 % of cloudy pixels
8       ``CMA_GOOD_FLAG``              good cloud mask quality for >= 90 % of the pixels
9-10    ``*_ENUM`` (sun elevation)     night, twilight, daylight, high sun
11      ``SNOW_ICE_FLAG``              snow/ice flagged in at least one pixel
12      ``SUNGLINT_FLAG``              sun glint flagged in at least one pixel
13-14    ``MSG*_ENUM`` (satellite)      Meteosat-8 to -11 (MSG-1 to MSG-4)
15      ``CPH_VALID_FLAG``             valid cloud phase for >= 90 % of the pixels
======  =============================  ======================================

For the CTP flags the number of valid (good) pixels is counted as at least 5,
so that cells with very few cloudy pixels are not flagged as invalid.
"""
import enum


class QCFlag(enum.IntFlag):
    """Bits and bit fields of the quality flag."""

    # Presence of the CLAAS-3 product files
    CPP_EXISTS_FLAG = 1 << 0
    CTX_EXISTS_FLAG = 1 << 1
    CMA_EXISTS_FLAG = 1 << 2

    # Validity of the CLAAS-3 products
    COT_VALID_FLAG = 1 << 3
    CTP_VALID_FLAG = 1 << 4
    CMA_VALID_FLAG = 1 << 5
    CPH_VALID_FLAG = 1 << 15

    # Good quality of the CLAAS-3 products
    COT_GOOD_FLAG = 1 << 6
    CTP_GOOD_FLAG = 1 << 7
    CMA_GOOD_FLAG = 1 << 8

    # Sun elevation (2-bit field)
    NIGHT_ENUM = 0x0 << 9
    TWILIGHT_ENUM = 0x1 << 9
    DAYLIGHT_ENUM = 0x2 << 9
    HIGH_SUN_ENUM = 0x3 << 9

    # Surface influence
    SNOW_ICE_FLAG = 1 << 11
    SUNGLINT_FLAG = 1 << 12

    # MSG satellite (2-bit field)
    MSG1_ENUM = 0 << 13
    MSG2_ENUM = 1 << 13
    MSG3_ENUM = 2 << 13
    MSG4_ENUM = 3 << 13


# The members are also available as module-level constants, e.g.
# ``from cloudred.qcflag import CMA_VALID_FLAG``
CPP_EXISTS_FLAG = QCFlag.CPP_EXISTS_FLAG
CTX_EXISTS_FLAG = QCFlag.CTX_EXISTS_FLAG
CMA_EXISTS_FLAG = QCFlag.CMA_EXISTS_FLAG
COT_VALID_FLAG = QCFlag.COT_VALID_FLAG
CTP_VALID_FLAG = QCFlag.CTP_VALID_FLAG
CMA_VALID_FLAG = QCFlag.CMA_VALID_FLAG
CPH_VALID_FLAG = QCFlag.CPH_VALID_FLAG
COT_GOOD_FLAG = QCFlag.COT_GOOD_FLAG
CTP_GOOD_FLAG = QCFlag.CTP_GOOD_FLAG
CMA_GOOD_FLAG = QCFlag.CMA_GOOD_FLAG
NIGHT_ENUM = QCFlag.NIGHT_ENUM
TWILIGHT_ENUM = QCFlag.TWILIGHT_ENUM
DAYLIGHT_ENUM = QCFlag.DAYLIGHT_ENUM
HIGH_SUN_ENUM = QCFlag.HIGH_SUN_ENUM
SNOW_ICE_FLAG = QCFlag.SNOW_ICE_FLAG
SUNGLINT_FLAG = QCFlag.SUNGLINT_FLAG
MSG1_ENUM = QCFlag.MSG1_ENUM
MSG2_ENUM = QCFlag.MSG2_ENUM
MSG3_ENUM = QCFlag.MSG3_ENUM
MSG4_ENUM = QCFlag.MSG4_ENUM
