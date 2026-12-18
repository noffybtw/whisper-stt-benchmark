"""Fetch LibriSpeech test-clean: checksum first, then extraction into a new empty directory.

The archive is untrusted data until its md5 matches the value published on openslr.org/12
(md5sum.txt). Extraction happens only after that, only into an empty directory outside this
repository, and every member is checked with tarfile's "data" filter before anything is written.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
MD5 = "32fa31d27d2e1cad72775fee3f4849a9"
REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 20


class FetchError(Exception):
    """A refusal or failure that the CLI turns into one error line."""


def md5_of(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    try:
        with Path(path).open("rb") as fh:
            while block := fh.read(CHUNK):
                digest.update(block)
    except OSError as exc:
        raise FetchError(f"cannot read {path}: {exc.strerror}") from exc
    return digest.hexdigest()


def check_dest(dest: Path) -> Path:
    """A new or empty directory outside the repository."""
    dest = Path(dest).resolve()
    if dest == REPO_ROOT or REPO_ROOT in dest.parents:
        raise FetchError(f"refusing to extract inside the repository: {dest}")
    if dest.exists() and not dest.is_dir():
        raise FetchError(f"{dest} exists and is not a directory")
    if dest.is_dir() and any(dest.iterdir()):
        raise FetchError(f"{dest} is not empty; extraction needs a new or empty directory")
    return dest


def download(url: str, target: Path) -> Path:
    target = Path(target)
    if target.exists():
        raise FetchError(f"{target} already exists; pass it with --tarball to reuse it")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, target.open("wb") as out:  # noqa: S310
            while block := resp.read(CHUNK):
                out.write(block)
    except (urllib.error.URLError, OSError) as exc:
        raise FetchError(f"download failed: {exc}") from exc
    return target


def extract(tarball: Path, dest: Path, expected_md5: str = MD5) -> Path:
    """Verify the md5 of `tarball`, then extract into `dest`; returns the test-clean directory."""
    dest = check_dest(dest)
    actual = md5_of(tarball)
    if actual != expected_md5:
        raise FetchError(f"md5 mismatch: expected {expected_md5}, got {actual}; nothing extracted")
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            members = tf.getmembers()
            for member in members:
                tarfile.data_filter(member, str(dest))
            dest.mkdir(parents=True, exist_ok=True)
            tf.extractall(dest, members=members, filter="data")
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise FetchError(f"cannot extract {tarball}: {exc}") from exc
    root = dest / "LibriSpeech" / "test-clean"
    if not root.is_dir():
        raise FetchError("the archive holds no LibriSpeech/test-clean directory")
    return root


def fetch(dest: Path, tarball: Path | None = None, url: str = URL, expected_md5: str = MD5) -> Path:
    dest = check_dest(dest)
    if tarball is None:
        name = Path(urlparse(url).path).name or "test-clean.tar.gz"
        tarball = download(url, dest.parent / name)
    return extract(Path(tarball), dest, expected_md5)
