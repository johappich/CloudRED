import json

import netCDF4
import numpy as np
import pytest

from cloudred.cfmeta import create_file, packaged_metadata, read_cfjson, set_coord


def test_packaged_metadata_has_typed_list_attributes():
    cf = read_cfjson(packaged_metadata("jch_cfmeta.json"))
    q = cf['variables']['qcflag']['attributes']
    for att in ('flag_values', 'flag_masks', 'valid_range'):
        assert all(type(x) is np.uint16 for x in q[att]), att
    assert type(cf['variables']['nclear']['attributes']['_FillValue']) is np.int16
    label = read_cfjson(packaged_metadata("label_cfmeta.json"))['variables']
    assert type(label['crlabel']['attributes']['valid_range'][0]) is np.int8
    assert type(label['mixed_label']['attributes']['valid_range'][0]) is np.float32


def _meta(tmp_path, chunks=None):
    var = {"type": "f4", "shape": ["x", "y"], "attributes": {"_FillValue": -1.0, "units": "1"}}
    if chunks:
        var["encoding"] = {"zlib": True, "chunksizes": chunks}
    meta = {"attributes": {"title": "t"}, "dimensions": {"x": -1, "y": 3},
            "variables": {"x": {"type": "f8", "shape": ["x"], "attributes": {}}, "v": var}}
    p = tmp_path / "meta.json"
    p.write_text(json.dumps(meta))
    return read_cfjson(p)


def test_create_file_writes_attributes_dimensions_and_data(tmp_path):
    cf = _meta(tmp_path)
    set_coord(cf, "x", [1.0, 2.0])
    f = create_file(str(tmp_path / "out.nc"), cf)
    f.close()
    with netCDF4.Dataset(tmp_path / "out.nc") as f:
        assert f.title == "t" and f.dimensions["x"].size == 2 and f.dimensions["y"].size == 3
        assert list(f["x"][:]) == [1.0, 2.0]
        assert f["v"]._FillValue == -1.0 and f["v"].units == "1"


def test_create_file_requires_all_dimension_sizes(tmp_path):
    with pytest.raises(ValueError, match="x"):
        create_file(str(tmp_path / "out.nc"), _meta(tmp_path))


def test_chunk_sizes_are_limited_to_the_dimension_sizes(tmp_path):
    cf = _meta(tmp_path, chunks=[15, 24])
    set_coord(cf, "x", [1.0, 2.0])
    f = create_file(str(tmp_path / "out.nc"), cf)
    assert f["v"].chunking() == [2, 3]
    f.close()
