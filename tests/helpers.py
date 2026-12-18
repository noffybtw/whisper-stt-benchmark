"""Shared test helpers: a reference Levenshtein, FLAC headers, a tiny corpus, a fake run."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

from stt_bench import normalise, runner, worker
from stt_bench.engines.fake import FakeEngine
from stt_bench.runner import Clip


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    """Word-level edit distance (substitution, deletion, insertion all cost one), two-row DP."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def reference_wer(ref: str, hyp: str) -> float:
    r, h = normalise.words(ref), normalise.words(hyp)
    return levenshtein(r, h) / len(r)


def flac_bytes(seconds: float, rate: int = 16000, tail: bytes = b"") -> bytes:
    samples = round(seconds * rate)
    packed = (rate << 44) | (0 << 41) | (15 << 36) | samples
    body = (4096).to_bytes(2, "big") * 2 + bytes(6) + packed.to_bytes(8, "big") + bytes(16)
    return b"fLaC" + bytes([0x80]) + len(body).to_bytes(3, "big") + body + tail


def make_corpus(root: Path, speakers: int = 8, per_speaker: int = 10) -> Path:
    """LibriSpeech-shaped tree with tiny FLAC headers; durations 2.0 to 5.9 s, text from the id."""
    base = root / "LibriSpeech" / "test-clean"
    for s in range(speakers):
        spk = 100 + s
        chapter = base / str(spk) / "1"
        chapter.mkdir(parents=True)
        lines = []
        for u in range(per_speaker):
            uid = f"{spk}-1-{u:04d}"
            (chapter / f"{uid}.flac").write_bytes(flac_bytes(2.0 + 0.4 * u, tail=uid.encode()))
            lines.append(f"{uid} WORD NUMBER {'ABCDEFGHIJ'[u]} OF SPEAKER {'ABCDEFGHIJKLMNOP'[s]}")
        (chapter / f"{spk}-1.trans.txt").write_text("\n".join(lines) + "\n")
    return base


def make_tarball(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


class StepClock:
    """Each call moves the time on by `step`; no sleeping, no real time."""

    def __init__(self, step: float = 0.5) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class FixedLoad:
    """A load average that rises by 0.25 per call: (0.5, 0.75, 1.0), then (0.75, 1.0, 1.25)..."""

    def __init__(self, start: float = 0.5, step: float = 0.25) -> None:
        self.now = start - step
        self.step = step

    def __call__(self) -> tuple[float, float, float]:
        self.now += self.step
        return (self.now, self.now + 0.25, self.now + 0.5)


REFS = [
    "the quick brown fox jumps over the lazy dog today",
    "she sells sea shells by the sea shore",
    "he said that they couldn't go home yet",
    "all is well that ends well",
    "a stitch in time saves nine",
    "better late than never",
]
IDS = [f"{10 + i}-20-{i:04d}" for i in range(len(REFS))]
DURATIONS = [4.5, 3.25, 5.0, 2.5, 3.0, 2.75]
HYPS = {
    IDS[0]: "The quick brown fox jumps over the lazy dog today.",
    IDS[1]: "she sells sea shells by the sea shore",
    IDS[2]: "he said that they could not go home yet",
    IDS[3]: "",
    IDS[4]: "a stitch in time saves 9",
    IDS[5]: "better late than never",
}


def clips_for(ids=IDS, refs=REFS, durations=DURATIONS) -> list[Clip]:
    return [
        Clip(i, Path(f"/nonexistent/{i}.flac"), r, d)
        for i, r, d in zip(ids, refs, durations, strict=True)
    ]


def write_lists(root: Path, ids=IDS, refs=REFS) -> tuple[Path, Path]:
    clips_file = root / "clips.txt"
    clips_file.write_text("# test list\n" + "".join(f"{i}\n" for i in ids))
    refs_file = root / "references.jsonl"
    refs_file.write_text(
        "".join(
            json.dumps({"id": i, "reference": r}) + "\n" for i, r in zip(ids, refs, strict=True)
        )
    )
    return clips_file, refs_file


def fake_spawn(answers=HYPS, clock=None, rss=lambda: 100.0):
    clock = clock or StepClock()

    def spawn(job: dict) -> dict:
        engine = FakeEngine(answers)
        out = worker.run_job(job, engine, clock=clock, rss=rss)
        out["calls"] = engine.calls
        return out

    return spawn


def make_run(root: Path, sizes=("tiny.en", "base.en"), answers=HYPS) -> tuple[Path, Path, Path]:
    """A complete run directory written by runner.run_all with the fake engine; returns
    (run dir, clips file, references file)."""
    models = root / "models"
    for size in sizes:
        (models / f"faster-whisper-{size}").mkdir(parents=True)
    clips_file, refs_file = write_lists(root)
    out = root / "run"
    runner.run_all(
        clips_for(),
        ("99-1-0000", Path("/nonexistent/warm.flac")),
        list(sizes),
        models,
        out,
        spawn=fake_spawn(answers),
        date_utc="2026-12-18",
        loadavg=FixedLoad(),
        cpu_count=lambda: 6,
    )
    return out, clips_file, refs_file
