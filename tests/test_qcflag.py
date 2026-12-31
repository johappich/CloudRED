"""The qcflag metadata of the JCH files must describe exactly the bits defined in qcflag.py."""
import cloudred.qcflag as q
from cloudred.cfmeta import packaged_metadata, read_cfjson

# flag name in flag_meanings -> constant of cloudred.qcflag
SINGLE_BITS = {name: getattr(q, name.upper() + "_FLAG")
               for name in ("cpp_exists", "ctx_exists", "cma_exists", "cot_valid", "ctp_valid",
                            "cma_valid", "cph_valid", "cot_good", "ctp_good", "cma_good",
                            "snow_ice", "sunglint")}
FIELD_VALUES = {"night": q.NIGHT_ENUM, "twilight": q.TWILIGHT_ENUM, "daylight": q.DAYLIGHT_ENUM,
                "high_sun": q.HIGH_SUN_ENUM, "msg2": q.MSG2_ENUM, "msg3": q.MSG3_ENUM,
                "msg4": q.MSG4_ENUM}
SUN_MASK = 0x3 << 9
SAT_MASK = 0x3 << 13


def _flags():
    att = read_cfjson(packaged_metadata("jch_cfmeta.json"))['variables']['qcflag']['attributes']
    names = att['flag_meanings'].split()
    assert len(names) == len(att['flag_masks']) == len(att['flag_values'])
    return {n: (int(m), int(v)) for n, m, v in zip(names, att['flag_masks'], att['flag_values'])}


def test_single_bit_flags_match_the_constants():
    flags = _flags()
    for name, const in SINGLE_BITS.items():
        assert flags[name] == (int(const), int(const)), name


def test_bit_fields_match_the_constants():
    flags = _flags()
    for name, const in FIELD_VALUES.items():
        mask = SUN_MASK if name in ("night", "twilight", "daylight", "high_sun") else SAT_MASK
        assert flags[name] == (mask, int(const)), name


def test_all_defined_bits_are_documented_and_values_are_unique():
    flags = _flags()
    assert set(flags) == set(SINGLE_BITS) | set(FIELD_VALUES)       # msg1 is the value 0 of the satellite field
    values = [v for _, v in flags.values()]
    assert len(values) == len(set(values))        # CF checkers reject repeated flag_values
    assert all(v & m == v for m, v in flags.values())
    used = 0
    for m, _ in flags.values():
        used |= m
    assert used == 0xFFFF                          # all 16 bits are described
