"""Run model sizes over the fixed clips and write the raw files.

Per size, in a fresh process (worker.py): `<size>.jsonl` (clip id, reference, hypothesis, duration,
per-clip WER), `perf-<size>.json` (load time, per-clip and total transcription time, real-time
factor, peak RSS). Once per run: `env.json` (host class and library versions, no host name, and
the load average and CPU count right before and right after each size; rewritten after each size).
With a calm rule, `run_all` first waits before each size until the host load is under its limits,
or runs that size anyway once the waiting budget of that size is spent (the budget is per size,
not for the whole run), and records `calm_reached` and the seconds waited for it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from stt_bench import perf
from stt_bench.engines import faster_whisper as fw
from stt_bench.wer import clip_counts

SIZES = ("tiny.en", "base.en", "small.en")
Spawn = Callable[[dict], dict]


class RunError(Exception):
    """A refusal or a failed worker; the CLI prints one line."""


@dataclass(frozen=True)
class Clip:
    id: str
    path: Path
    reference: str
    duration: float


@dataclass(frozen=True)
class CalmRule:
    """Wait before each size until the 1-minute load average is below `load_1m` and the 5-minute
    one below `load_5m`, checking every `every_s` seconds; at most `budget_per_size_s` seconds of
    waiting before each size (every size gets the whole budget), after that the size runs anyway."""

    load_1m: float = 1.5
    load_5m: float = 2.0
    every_s: float = 30.0
    budget_per_size_s: float = 60 * 60.0


def load_snapshot(
    loadavg: Callable[[], tuple[float, float, float]] = os.getloadavg,
    cpu_count: Callable[[], int | None] = os.cpu_count,
) -> dict:
    """os.getloadavg() (1, 5 and 15 minutes) and os.cpu_count() at this moment."""
    return {"loadavg": [round(x, 2) for x in loadavg()], "cpu_count": cpu_count()}


def wait_for_calm(
    rule: CalmRule,
    deadline: float,
    loadavg: Callable[[], tuple[float, float, float]] = os.getloadavg,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[bool, float]:
    """(calm reached, seconds waited); gives up at `deadline` (a `clock` value)."""
    start = clock()
    while True:
        one, five, _fifteen = loadavg()
        if one < rule.load_1m and five < rule.load_5m:
            return True, round(clock() - start, 1)
        now = clock()
        if now >= deadline:
            return False, round(now - start, 1)
        sleep(min(rule.every_s, deadline - now))


def model_dir(models_dir: Path, size: str) -> Path:
    return Path(models_dir) / f"faster-whisper-{size}"


def read_revision(directory: Path) -> str | None:
    rev = Path(directory) / "REVISION"
    return rev.read_text(encoding="utf-8").strip()[:8] if rev.is_file() else None


def spawn_subprocess(job: dict) -> dict:
    """Run the worker in a fresh interpreter; job and answer go through files in a new temp dir."""
    work = Path(tempfile.mkdtemp(prefix="stt-bench-"))
    job_file, out_file = work / "job.json", work / "out.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    here = str(
        Path(__file__).resolve().parents[1]
    )  # the worker imports this very copy of the package
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(p for p in (here, os.environ.get("PYTHONPATH", "")) if p),
    }
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "stt_bench.worker",
        "--job",
        str(job_file),
        "--out",
        str(out_file),
    ]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ["no message"])[-1]
        raise RunError(f"worker failed (exit {done.returncode}): {last}")
    return json.loads(out_file.read_text(encoding="utf-8"))


def build_outputs(
    size: str, clips: Sequence[Clip], result: dict, warmup_id: str | None, revision: str | None
) -> tuple[list[dict], dict]:
    """Raw rows and the perf object of one size from a worker result."""
    got = [c["id"] for c in result["clips"]]
    if got != [c.id for c in clips]:
        raise RunError("the worker answered for other clips than it was given")
    rows, per_clip = [], []
    for clip, answer in zip(clips, result["clips"], strict=True):
        counts = clip_counts(clip.reference, answer["hypothesis"])
        seconds = round(answer["transcribe_s"], 4)
        rows.append(
            {
                "id": clip.id,
                "reference": clip.reference,
                "hypothesis": answer["hypothesis"],
                "duration_s": round(clip.duration, 3),
                "wer": round(counts.wer, 6),
            }
        )
        per_clip.append(
            {
                "id": clip.id,
                "audio_s": round(clip.duration, 3),
                "transcribe_s": seconds,
                "rtf": round(perf.rtf(seconds, round(clip.duration, 3)), 4),
            }
        )
    meta = {
        "model": size,
        "engine": "faster-whisper",
        "compute_type": fw.COMPUTE_TYPE,
        "beam_size": fw.TRANSCRIBE_KWARGS["beam_size"],
        "cpu_threads": fw.CPU_THREADS,
        "vad_filter": fw.TRANSCRIBE_KWARGS["vad_filter"],
        "language": fw.TRANSCRIBE_KWARGS["language"],
        "model_revision": revision,
        "warmup_clip": warmup_id,
        "clips": len(clips),
        "load_s": round(result["load_s"], 3),
        "peak_rss_mib": round(result["peak_rss_mib"], 1),
    }
    return rows, {**meta, **perf.summarize(per_clip), "per_clip": per_clip}


def run_size(
    size: str,
    clips: Sequence[Clip],
    directory: Path,
    warmup: tuple[str, Path] | None,
    spawn: Spawn = spawn_subprocess,
    engine: str = "faster-whisper",
    extra: dict | None = None,
) -> tuple[list[dict], dict]:
    job = {
        "engine": engine,
        "model_dir": str(directory),
        "warmup": str(warmup[1]) if warmup else None,
        "clips": [{"id": c.id, "path": str(c.path)} for c in clips],
        **(extra or {}),
    }
    result = spawn(job)
    return build_outputs(
        size, clips, result, warmup[0] if warmup else None, read_revision(directory)
    )


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def check_out_dir(out: Path) -> Path:
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise RunError(
            f"{out} is not empty; a measurement is never overwritten, use a new directory"
        )
    return out


def run_all(
    clips: Sequence[Clip],
    warmup: tuple[str, Path] | None,
    sizes: Sequence[str],
    models_dir: Path,
    out: Path,
    spawn: Spawn = spawn_subprocess,
    date_utc: str | None = None,
    progress: Callable[[str], None] = lambda _msg: None,
    calm: CalmRule | None = None,
    loadavg: Callable[[], tuple[float, float, float]] = os.getloadavg,
    cpu_count: Callable[[], int | None] = os.cpu_count,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> list[Path]:
    out = check_out_dir(out)
    for size in sizes:
        if not model_dir(models_dir, size).is_dir():
            raise RunError(f"no model directory for {size} under {models_dir}")
    out.mkdir(parents=True, exist_ok=True)
    env = {
        "date_utc": date_utc,
        **perf.environment(),
        "calm_rule": None if calm is None else asdict(calm),
        "per_size": {},
    }
    env_file = out / "env.json"

    def write_env() -> None:
        env_file.write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")

    write_env()
    written = []
    for size in sizes:
        record: dict = {}
        if calm is not None:
            progress(f"waiting for a calm host before {size}")
            is_calm, waited = wait_for_calm(
                calm, clock() + calm.budget_per_size_s, loadavg, sleep, clock
            )
            record["calm_reached"], record["waited_s"] = is_calm, waited
            if not is_calm:
                progress(f"the host did not calm down within the budget; running {size} anyway")
        record["load_before"] = load_snapshot(loadavg, cpu_count)
        progress(f"running {size}")
        rows, perf_obj = run_size(size, clips, model_dir(models_dir, size), warmup, spawn)
        record["load_after"] = load_snapshot(loadavg, cpu_count)
        write_jsonl(out / f"{size}.jsonl", rows)
        (out / f"perf-{size}.json").write_text(
            json.dumps(perf_obj, indent=1) + "\n", encoding="utf-8"
        )
        written += [out / f"{size}.jsonl", out / f"perf-{size}.json"]
        env["per_size"][size] = record
        write_env()
    return [*written, env_file]
