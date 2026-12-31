import pytest

from cloudred.cli import _parse_args


def test_parse_jch():
    a = _parse_args(["jch", "-y", "2022", "-c", "config.json"])
    assert (a.command, a.year, a.config) == ("jch", 2022, "config.json")


def test_parse_label():
    a = _parse_args(["label", "-c", "config.json", "a.nc", "b.nc"])
    assert (a.command, a.jch_files, a.batch_size) == ("label", ["a.nc", "b.nc"], 96)
    assert _parse_args(["label", "-c", "c.json", "--batch-size", "8", "a.nc"]).batch_size == 8


def test_command_is_required():
    with pytest.raises(SystemExit):
        _parse_args([])
