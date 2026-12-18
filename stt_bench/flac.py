"""Duration of a FLAC file from its STREAMINFO block (standard library only, no decoder)."""

from __future__ import annotations

from pathlib import Path


class FlacError(ValueError):
    """The file is not a FLAC stream with a readable STREAMINFO block."""


def parse_duration(head: bytes) -> float:
    """Seconds of audio from the first bytes of a FLAC file (marker, block header, STREAMINFO)."""
    if len(head) < 26 or head[:4] != b"fLaC":
        raise FlacError("not a FLAC stream")
    if head[4] & 0x7F != 0:
        raise FlacError("first metadata block is not STREAMINFO")
    # STREAMINFO bytes 10..17: 20 bits sample rate, 3 bits channels, 5 bits depth, 36 bits samples
    packed = int.from_bytes(head[18:26], "big")
    rate, samples = packed >> 44, packed & ((1 << 36) - 1)
    if rate == 0 or samples == 0:
        raise FlacError("STREAMINFO holds no sample rate or no samples")
    return samples / rate


def duration(path: Path) -> float:
    try:
        with Path(path).open("rb") as fh:
            head = fh.read(26)
    except OSError as exc:
        raise FlacError(f"cannot read {path}: {exc.strerror}") from exc
    return parse_duration(head)
