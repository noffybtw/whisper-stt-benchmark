from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from stt_bench import fetch
from stt_bench.cli import main
from tests.helpers import make_tarball

MEMBERS = {
    "LibriSpeech/test-clean/1/2/1-2-0000.flac": b"fLaC-not-really",
    "LibriSpeech/test-clean/1/2/1-2.trans.txt": b"1-2-0000 HELLO\n",
}


@pytest.fixture
def tarball(tmp_path):
    path = make_tarball(tmp_path / "tiny.tar.gz", MEMBERS)
    return path, hashlib.md5(path.read_bytes()).hexdigest()


def test_the_published_md5_is_the_one_in_the_brief():
    assert fetch.MD5 == "32fa31d27d2e1cad72775fee3f4849a9"
    assert fetch.URL.startswith("https://www.openslr.org/resources/12/")


def test_a_matching_md5_extracts_into_a_new_directory(tmp_path, tarball):
    path, md5 = tarball
    dest = tmp_path / "cache"
    root = fetch.extract(path, dest, expected_md5=md5)
    assert root == dest.resolve() / "LibriSpeech" / "test-clean"
    assert (root / "1" / "2" / "1-2.trans.txt").read_text() == "1-2-0000 HELLO\n"


def test_an_existing_empty_directory_is_accepted(tmp_path, tarball):
    path, md5 = tarball
    dest = tmp_path / "empty"
    dest.mkdir()
    assert fetch.extract(path, dest, expected_md5=md5).is_dir()


def test_a_wrong_md5_is_refused_and_nothing_is_extracted(tmp_path, tarball):
    path, _md5 = tarball
    dest = tmp_path / "cache"
    with pytest.raises(fetch.FetchError, match="md5 mismatch"):
        fetch.extract(path, dest)  # the real published md5 does not match the fake archive
    assert not dest.exists()
    dest.mkdir()
    with pytest.raises(fetch.FetchError, match="md5 mismatch"):
        fetch.extract(path, dest, expected_md5="0" * 32)
    assert list(dest.iterdir()) == []


def test_a_non_empty_directory_is_refused(tmp_path, tarball):
    path, md5 = tarball
    dest = tmp_path / "full"
    dest.mkdir()
    (dest / "keep.txt").write_text("mine")
    with pytest.raises(fetch.FetchError, match="not empty"):
        fetch.extract(path, dest, expected_md5=md5)
    assert [p.name for p in dest.iterdir()] == ["keep.txt"]


def test_a_directory_inside_the_repository_is_refused(tarball):
    path, md5 = tarball
    with pytest.raises(fetch.FetchError, match="inside the repository"):
        fetch.extract(path, fetch.REPO_ROOT / "cache-test", expected_md5=md5)
    assert not (fetch.REPO_ROOT / "cache-test").exists()


def test_a_relative_or_dotdot_path_into_the_repository_is_refused(monkeypatch):
    monkeypatch.chdir(fetch.REPO_ROOT)
    for dest in ("data/cache", Path("cache-test"), fetch.REPO_ROOT / "x" / ".."):
        with pytest.raises(fetch.FetchError, match="inside the repository"):
            fetch.check_dest(dest)
    assert not (fetch.REPO_ROOT / "data" / "cache").exists()


def test_a_member_that_escapes_the_directory_is_refused_before_anything_is_written(tmp_path):
    evil = make_tarball(
        tmp_path / "evil.tar.gz", {"LibriSpeech/test-clean/ok.txt": b"x", "../escape.txt": b"y"}
    )
    md5 = hashlib.md5(evil.read_bytes()).hexdigest()
    dest = tmp_path / "cache"
    with pytest.raises(fetch.FetchError):
        fetch.extract(evil, dest, expected_md5=md5)
    assert not dest.exists()
    assert not (tmp_path / "escape.txt").exists()


def test_download_from_a_file_url_then_verify(tmp_path, tarball):
    path, md5 = tarball
    dest = tmp_path / "work" / "cache"
    dest.parent.mkdir()
    root = fetch.fetch(dest, url=path.as_uri(), expected_md5=md5)
    assert (root / "1" / "2" / "1-2-0000.flac").is_file()
    assert (dest.parent / "tiny.tar.gz").is_file()
    with pytest.raises(fetch.FetchError, match="already exists"):
        fetch.fetch(tmp_path / "work" / "cache2", url=path.as_uri(), expected_md5=md5)


def test_cli_reports_a_wrong_md5_with_exit_2_and_one_line(tmp_path, tarball, capsys):
    path, _md5 = tarball
    code = main(["fetch", "--dest", str(tmp_path / "cache"), "--tarball", str(path)])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("stt_bench: md5 mismatch") and err.count("\n") == 1
    assert not (tmp_path / "cache").exists()
