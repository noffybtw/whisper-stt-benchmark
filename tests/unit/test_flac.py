from __future__ import annotations

import pytest

from stt_bench import flac
from tests.helpers import flac_bytes


def test_duration_from_streaminfo():
    assert flac.parse_duration(flac_bytes(2.5)) == 2.5
    assert flac.parse_duration(flac_bytes(10.0, rate=8000)) == 10.0


def test_duration_reads_a_file(tmp_path):
    f = tmp_path / "a.flac"
    f.write_bytes(flac_bytes(3.25, tail=b"frames"))
    assert flac.duration(f) == 3.25


@pytest.mark.parametrize(
    "data",
    [b"", b"fLaC", b"RIFF" + bytes(30), b"fLaC" + bytes([0x84]) + bytes(30), flac_bytes(0.0)],
    ids=["empty", "truncated", "not-flac", "not-streaminfo", "no-samples"],
)
def test_bad_headers_are_refused(data):
    with pytest.raises(flac.FlacError):
        flac.parse_duration(data)


def test_missing_file_is_a_flac_error(tmp_path):
    with pytest.raises(flac.FlacError):
        flac.duration(tmp_path / "nope.flac")
