"""The fixed clip lists and the rule that produces them.

Rule (seeded, no random-number generator, so the same corpus always gives the same ids):
  1. eligible = utterances whose FLAC duration is inside the range of the list;
  2. speakers are ordered by sha256(seed | purpose | "speaker" | speaker id);
  3. inside a speaker, utterances are ordered by sha256(seed | purpose | "utt" | utterance id);
  4. round robin: the first utterance of every speaker in speaker order, then the second of every
     speaker that has one, and so on - this spreads the picks over speakers;
  5. ids listed in data/excluded.txt are skipped, so an excluded clip is replaced by the next
     eligible id of the same sequence.
Three lists come from three purposes: `clips` (50 ids, 2 to 20 s: the measurement), `sample`
(10 ids, 2 to 6 s, not in clips: the demo clips; only their ids and reference lines are committed,
the demo reads the audio from the corpus) and `warmup` (1 id, 2 to 8 s, in neither: one untimed
transcription before the timing starts).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from stt_bench.corpus import Utterance

SEED = "stt-bench-1218"
CLIP_COUNT = 50
SAMPLE_COUNT = 10
RANGES = {"clips": (2.0, 20.0), "sample": (2.0, 6.0), "warmup": (2.0, 8.0)}
DATA = Path(__file__).resolve().parents[1] / "data"


def _key(purpose: str, kind: str, name: str) -> str:
    return hashlib.sha256("|".join((SEED, purpose, kind, name)).encode()).hexdigest()


def ranked(durations: Mapping[str, float], purpose: str) -> list[str]:
    """Every eligible id of `purpose` in rule order (round robin over speakers)."""
    lo, hi = RANGES[purpose]
    by_speaker: dict[str, list[str]] = {}
    for uid, seconds in durations.items():
        if lo <= seconds <= hi:
            by_speaker.setdefault(uid.split("-", 1)[0], []).append(uid)
    speakers = sorted(by_speaker, key=lambda s: _key(purpose, "speaker", s))
    for spk in speakers:
        by_speaker[spk].sort(key=lambda u: _key(purpose, "utt", u))
    out: list[str] = []
    depth = 0
    while layer := [by_speaker[s][depth] for s in speakers if depth < len(by_speaker[s])]:
        out += layer
        depth += 1
    return out


@dataclass(frozen=True)
class Selection:
    clips: list[str]
    sample: list[str]
    warmup: str


def select(durations: Mapping[str, float], excluded: set[str] = frozenset()) -> Selection:
    def take(purpose: str, count: int, used: set[str]) -> list[str]:
        ids = [u for u in ranked(durations, purpose) if u not in excluded and u not in used]
        if len(ids) < count:
            raise ValueError(f"only {len(ids)} eligible ids for {purpose}, need {count}")
        return ids[:count]

    clips = take("clips", CLIP_COUNT, set())
    sample = take("sample", SAMPLE_COUNT, set(clips))
    warmup = take("warmup", 1, set(clips) | set(sample))[0]
    return Selection(clips, sample, warmup)


def read_ids(path: Path) -> list[str]:
    """Ids of a list file: one per line, `#` starts a comment, blank lines ignored."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if text:
            ids.append(text)
    return ids


def read_references(path: Path) -> dict[str, str]:
    """data/references.jsonl: one {"id", "reference"} object per line."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["id"]] = row["reference"]
    return out


def read_sample_references(path: Path) -> dict[str, str]:
    """data/sample/references.txt: LibriSpeech format, `ID TEXT` per line."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        uid, _, text = line.strip().partition(" ")
        if uid:
            out[uid] = text
    return out


def _header(what: str) -> str:
    return (
        f"# {what}\n# rule: stt_bench/pick.py (seed {SEED}); "
        "recomputed by `python -m stt_bench pick --check`\n"
    )


def render(utts: Mapping[str, Utterance], sel: Selection) -> dict[str, str]:
    """Text of the committed list files, keyed by path relative to data/."""
    refs = "".join(
        json.dumps({"id": u, "reference": utts[u].text}, ensure_ascii=False) + "\n"
        for u in sel.clips
    )
    return {
        "clips.txt": _header("fixed clip ids of the measurement")
        + "".join(f"{u}\n" for u in sel.clips),
        "references.jsonl": refs,
        "warmup.txt": _header("untimed warm-up clip") + f"{sel.warmup}\n",
        "sample/references.txt": "".join(f"{u} {utts[u].text}\n" for u in sel.sample),
    }


def write(utts: Mapping[str, Utterance], sel: Selection, data: Path = DATA) -> list[Path]:
    """Write the list files (text only, no audio); overwrites in place."""
    written = []
    for rel, text in render(utts, sel).items():
        target = Path(data) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written


def check(
    utts: Mapping[str, Utterance], durations: Mapping[str, float], data: Path = DATA
) -> list[str]:
    """Recompute from the corpus and compare with the committed files; returns the differences."""
    data = Path(data)
    excluded_file = data / "excluded.txt"
    excluded = set(read_ids(excluded_file)) if excluded_file.is_file() else set()
    sel = select(durations, excluded)
    problems = []
    for rel, text in render(utts, sel).items():
        path = data / rel
        if not path.is_file():
            problems.append(f"{rel}: missing")
        elif path.read_text(encoding="utf-8") != text:
            problems.append(f"{rel}: differs from the list recomputed from the corpus")
    return problems
