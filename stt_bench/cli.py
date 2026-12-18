"""Command line: python -m stt_bench fetch | pick | run | report | demo.

Exit codes: 0 done and checks passed, 1 a check found a difference (pick --check), 2 bad input,
refusal or failed run (one error line on stderr, no traceback).
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from stt_bench import corpus, fetch, flac, pick
from stt_bench.demo import run_demo
from stt_bench.report import ReportError, load_run, render
from stt_bench.runner import SIZES, CalmRule, Clip, RunError, model_dir, run_all


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stt_bench", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser(
        "fetch", help="verify and extract LibriSpeech test-clean into a new empty directory"
    )
    f.add_argument(
        "--dest", type=Path, required=True, help="new or empty directory outside the repository"
    )
    f.add_argument(
        "--tarball",
        type=Path,
        help="a local test-clean.tar.gz (default: download from openslr.org)",
    )
    f.add_argument("--url", default=fetch.URL)

    k = sub.add_parser("pick", help="write or re-check the fixed clip lists against the corpus")
    mode = k.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    k.add_argument("--corpus", type=Path, required=True)
    k.add_argument("--data", type=Path, default=pick.DATA)

    r = sub.add_parser(
        "run", help="transcribe the fixed clips with every model size, write the raw files"
    )
    r.add_argument("--corpus", type=Path, required=True)
    r.add_argument(
        "--models-dir", type=Path, required=True, help="holds faster-whisper-<size> directories"
    )
    r.add_argument("--out", type=Path, required=True, help="a new or empty directory")
    r.add_argument("--sizes", default=",".join(SIZES))
    r.add_argument("--data", type=Path, default=pick.DATA)
    r.add_argument(
        "--wait-calm",
        action="store_true",
        help="before each size wait until the 1-minute load average is below 1.5 and the "
        "5-minute below 2.0 (checked every 30 s, at most 60 minutes of waiting per size, then "
        "that size runs anyway)",
    )

    t = sub.add_parser("report", help="check the raw files of a run and print the table")
    t.add_argument("run_dir", type=Path)
    t.add_argument("--out", type=Path, help="also write the table to this file")
    t.add_argument("--clips", type=Path)
    t.add_argument("--refs", type=Path)

    d = sub.add_parser(
        "demo",
        help="tiny.en over the ten sample clips of the extracted corpus "
        "(downloads the model unless --model-dir)",
    )
    d.add_argument("--model-dir", type=Path)
    d.add_argument("--out", type=Path, default=Path("out/demo"))
    d.add_argument(
        "--corpus", type=Path, help="the directory `fetch --dest` extracted into (required)"
    )
    return p


def _err(msg: str) -> int:
    print(f"stt_bench: {msg}", file=sys.stderr)
    return 2


def cmd_fetch(a: argparse.Namespace) -> int:
    root = fetch.fetch(a.dest, a.tarball, a.url)
    print(f"md5 ok; extracted to {root}")
    return 0


def cmd_pick(a: argparse.Namespace) -> int:
    utts = corpus.load(a.corpus)
    durations = corpus.durations(utts)
    if a.write:
        excluded_file = a.data / "excluded.txt"
        excluded = set(pick.read_ids(excluded_file)) if excluded_file.is_file() else set()
        written = pick.write(utts, pick.select(durations, excluded), a.data)
        print(f"wrote {len(written)} files under {a.data}")
        return 0
    problems = pick.check(utts, durations, a.data)
    for line in problems:
        print(f"pick --check: {line}")
    print(f"pick --check: {'FAIL' if problems else 'OK'} ({len(problems)} differences)")
    return 1 if problems else 0


def cmd_run(a: argparse.Namespace) -> int:
    sizes = [s for s in a.sizes.split(",") if s]
    unknown = [s for s in sizes if s not in SIZES]
    if not sizes or unknown:
        return _err(f"sizes must be a comma list of {', '.join(SIZES)}")
    utts = corpus.load(a.corpus)
    ids = pick.read_ids(a.data / "clips.txt")
    refs = pick.read_references(a.data / "references.jsonl")
    clips = []
    for uid in ids:
        if uid not in utts:
            return _err(f"clip {uid} is not in the corpus")
        if utts[uid].text != refs.get(uid):
            return _err(f"reference of {uid} differs between the corpus and data/references.jsonl")
        clips.append(Clip(uid, utts[uid].path, utts[uid].text, flac.duration(utts[uid].path)))
    warm = pick.read_ids(a.data / "warmup.txt")[0]
    if warm in ids or warm not in utts:
        return _err("the warm-up clip is missing from the corpus or is one of the measured clips")
    date = datetime.now(UTC).date().isoformat()
    for size in sizes:
        if not model_dir(a.models_dir, size).is_dir():
            return _err(f"no model directory for {size} under {a.models_dir}")
    files = run_all(
        clips,
        (warm, utts[warm].path),
        sizes,
        a.models_dir,
        a.out,
        date_utc=date,
        progress=lambda m: print(m, flush=True),
        calm=CalmRule() if a.wait_calm else None,
    )
    print(f"wrote {len(files)} files under {a.out}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    results, env = load_run(a.run_dir, a.clips, a.refs)
    table = render(results, env)
    if a.out:
        a.out.write_text(table, encoding="utf-8")
    sys.stdout.write(table)
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    table = run_demo(a.out, a.model_dir, corpus_dir=a.corpus)
    print(table, end="")
    print(f"output: {a.out}")
    return 0


COMMANDS = {
    "fetch": cmd_fetch,
    "pick": cmd_pick,
    "run": cmd_run,
    "report": cmd_report,
    "demo": cmd_demo,
}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (fetch.FetchError, corpus.CorpusError, flac.FlacError, RunError, ReportError) as exc:
        return _err(str(exc))
    except (OSError, ValueError, KeyError) as exc:
        return _err(f"{type(exc).__name__}: {exc}")
