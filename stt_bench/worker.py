"""One model size in one fresh process: load, one untimed warm-up, the timed clips, peak RSS.

`python -m stt_bench.worker --job JOB.json --out OUT.json`. A fresh process per size keeps the
peak-RSS figure of one size from carrying the memory of an earlier one.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from stt_bench.engines.base import Engine
from stt_bench.perf import peak_rss_mib


def run_job(
    job: dict,
    engine: Engine,
    clock: Callable[[], float] = time.perf_counter,
    rss: Callable[[], float] = peak_rss_mib,
) -> dict:
    t0 = clock()
    engine.load()
    load_s = clock() - t0
    if job.get("warmup"):
        engine.transcribe(job["warmup"])
    clips = []
    for clip in job["clips"]:
        t0 = clock()
        hypothesis = engine.transcribe(clip["path"])
        clips.append({"id": clip["id"], "hypothesis": hypothesis, "transcribe_s": clock() - t0})
    return {"load_s": load_s, "clips": clips, "peak_rss_mib": rss()}


def build_engine(job: dict) -> Engine:
    kind = job["engine"]
    if kind == "faster-whisper":
        from stt_bench.engines.faster_whisper import FasterWhisperEngine

        return FasterWhisperEngine(job["model_dir"])
    if kind == "fake":
        from stt_bench.engines.fake import FakeEngine

        return FakeEngine(job.get("fake_answers", {}))
    raise ValueError(f"unknown engine {kind!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stt_bench.worker")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    result = run_job(job, build_engine(job))
    args.out.write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
