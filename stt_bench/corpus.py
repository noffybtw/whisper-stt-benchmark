"""LibriSpeech test-clean on disk: utterance ids, reference lines, FLAC paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stt_bench import flac


class CorpusError(ValueError):
    """The directory is not a LibriSpeech test-clean tree."""


@dataclass(frozen=True)
class Utterance:
    id: str
    path: Path
    text: str

    @property
    def speaker(self) -> str:
        return self.id.split("-", 1)[0]


def find_root(path: Path) -> Path:
    """The test-clean directory, given it or a parent that holds LibriSpeech/test-clean."""
    path = Path(path)
    for cand in (path, path / "test-clean", path / "LibriSpeech" / "test-clean"):
        if cand.is_dir() and cand.name == "test-clean":
            return cand
    raise CorpusError(f"no LibriSpeech/test-clean directory under {path}")


def load(path: Path) -> dict[str, Utterance]:
    """Every utterance of the corpus, keyed by id, in id order."""
    root = find_root(path)
    found: dict[str, Utterance] = {}
    for trans in sorted(root.glob("*/*/*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, _, text = line.strip().partition(" ")
            if not uid or not text:
                continue
            flac_path = trans.parent / f"{uid}.flac"
            if flac_path.is_file():
                found[uid] = Utterance(uid, flac_path, text)
    if not found:
        raise CorpusError(f"no utterances found under {root}")
    return dict(sorted(found.items()))


def durations(utts: dict[str, Utterance]) -> dict[str, float]:
    return {uid: flac.duration(u.path) for uid, u in utts.items()}
