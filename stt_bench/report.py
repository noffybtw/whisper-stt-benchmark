"""Read the raw files of a run, check them against the fixed clip list, and render the table.

The id check refuses a run whose rows are not exactly the fixed clips in the fixed order, or
whose reference text is not the committed reference of that id: shifted ids, shifted references
and shifted rows are errors (exit code 2 in the CLI), never averaged. WER of each row is
recomputed and must equal the stored value. A size whose corpus WER is above 100 % is refused too:
that many errors on clean read speech points to hypotheses that do not belong to their clips.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from stt_bench import perf
from stt_bench.normalise import count_digit_tokens, normalise
from stt_bench.pick import DATA, read_ids, read_references
from stt_bench.runner import SIZES
from stt_bench.wer import Counts, bootstrap_interval, clip_counts, counts, paired_difference

ROW_KEYS = {"id": str, "reference": str, "hypothesis": str}


class ReportError(Exception):
    """The run does not pass the checks; nothing is averaged."""


@dataclass(frozen=True)
class SizeResult:
    size: str
    rows: list[dict]
    perf: dict


def _load_json(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportError(f"{path.name}: cannot read as JSON ({type(exc).__name__})") from exc
    if not isinstance(obj, dict):
        raise ReportError(f"{path.name}: not a JSON object")
    return obj


def _load_rows(path: Path) -> list[dict]:
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReportError(f"{path.name}: cannot read ({exc.strerror})") from exc
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ReportError(f"{path.name}:{n}: not JSON") from exc
        if not isinstance(row, dict):
            raise ReportError(f"{path.name}:{n}: not a JSON object")
        for key, kind in ROW_KEYS.items():
            if not isinstance(row.get(key), kind):
                raise ReportError(f"{path.name}:{n}: field {key!r} missing or not text")
        for key in ("duration_s", "wer"):
            v = row.get(key)
            if isinstance(v, bool) or not isinstance(v, int | float):
                raise ReportError(f"{path.name}:{n}: field {key!r} missing or not a number")
        rows.append(row)
    return rows


def check_ids(name: str, ids: list[str], clip_ids: list[str]) -> None:
    if len(set(ids)) != len(ids):
        raise ReportError(f"id check: {name} repeats a clip id")
    if ids != clip_ids:
        if sorted(ids) == sorted(clip_ids):
            where = next(i for i, (a, b) in enumerate(zip(ids, clip_ids, strict=True)) if a != b)
            raise ReportError(
                f"id check: {name} has the clips in another order (first at position {where + 1})"
            )
        missing, extra = sorted(set(clip_ids) - set(ids)), sorted(set(ids) - set(clip_ids))
        raise ReportError(
            f"id check: {name} does not hold the fixed clips "
            f"({len(missing)} missing, {len(extra)} unexpected)"
        )


def check_size(
    size: str, rows: list[dict], perf_obj: dict, clip_ids: list[str], refs: dict[str, str]
) -> None:
    check_ids(f"{size}.jsonl", [r["id"] for r in rows], clip_ids)
    for r in rows:
        if r["reference"] != refs[r["id"]]:
            raise ReportError(
                f"id check: reference of {r['id']} in {size}.jsonl is not the committed "
                "reference of that id"
            )
        if round(clip_counts(r["reference"], r["hypothesis"]).wer, 6) != r["wer"]:
            raise ReportError(
                f"{size}.jsonl: wer of {r['id']} does not match its reference and hypothesis"
            )
    per_clip = perf_obj.get("per_clip")
    if not isinstance(per_clip, list) or not all(isinstance(c, dict) for c in per_clip):
        raise ReportError(f"perf-{size}.json: no per_clip list")
    check_ids(f"perf-{size}.json", [c.get("id") for c in per_clip], clip_ids)
    for c, r in zip(per_clip, rows, strict=True):
        if c.get("audio_s") != r["duration_s"]:
            raise ReportError(
                f"perf-{size}.json: audio_s of {c['id']} differs from duration_s in {size}.jsonl"
            )
    try:
        again = perf.summarize(per_clip)
    except (KeyError, TypeError) as exc:
        raise ReportError(f"perf-{size}.json: per_clip entries are incomplete") from exc
    for key, value in again.items():
        if perf_obj.get(key) != value:
            raise ReportError(f"perf-{size}.json: {key} does not match its per_clip values")
    for key in ("load_s", "peak_rss_mib"):
        v = perf_obj.get(key)
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise ReportError(f"perf-{size}.json: {key} missing")
    total = counts([r["reference"] for r in rows], [r["hypothesis"] for r in rows])
    if total.wer > 1.0:
        raise ReportError(
            f"{size}.jsonl: corpus WER {total.wer * 100:.2f} % is above 100 %; "
            "refused (hypotheses that do not belong to their clips?)"
        )


def load_run(
    run_dir: Path, clips_file: Path | None = None, refs_file: Path | None = None
) -> tuple[list[SizeResult], dict]:
    run_dir = Path(run_dir)
    try:
        clip_ids = read_ids(clips_file or DATA / "clips.txt")
        refs = read_references(refs_file or DATA / "references.jsonl")
    except (OSError, ValueError, KeyError) as exc:
        raise ReportError(
            f"cannot read the fixed clip list or its references ({type(exc).__name__})"
        ) from exc
    check_ids("data/references.jsonl", list(refs), clip_ids)
    sizes = [s for s in SIZES if (run_dir / f"{s}.jsonl").is_file()]
    if not sizes:
        raise ReportError(f"no <size>.jsonl file in {run_dir}")
    results = []
    for size in sizes:
        rows = _load_rows(run_dir / f"{size}.jsonl")
        perf_obj = (
            _load_json(run_dir / f"perf-{size}.json")
            if (run_dir / f"perf-{size}.json").is_file()
            else None
        )
        if perf_obj is None:
            raise ReportError(f"perf-{size}.json is missing")
        check_size(size, rows, perf_obj, clip_ids, refs)
        results.append(SizeResult(size, rows, perf_obj))
    env_file = run_dir / "env.json"
    env = _load_json(env_file) if env_file.is_file() else {}
    return results, env


def summary(res: SizeResult) -> dict:
    """Every number of one size, from the raw rows and the perf object."""
    clips = [clip_counts(r["reference"], r["hypothesis"]) for r in res.rows]
    total: Counts = counts([r["reference"] for r in res.rows], [r["hypothesis"] for r in res.rows])
    lo, hi = bootstrap_interval(clips)
    p = res.perf
    return {
        "size": res.size,
        "clips": len(res.rows),
        "ref_words": total.ref_words,
        "wer_pct": round(total.wer * 100, 2),
        "ci_low_pct": round(lo * 100, 2),
        "ci_high_pct": round(hi * 100, 2),
        "substitutions": total.substitutions,
        "deletions": total.deletions,
        "insertions": total.insertions,
        "empty_hypotheses": sum(1 for r in res.rows if not normalise(r["hypothesis"])),
        "digit_tokens": sum(count_digit_tokens(r["hypothesis"]) for r in res.rows),
        "digit_clip_errors": sum(
            c.errors
            for r, c in zip(res.rows, clips, strict=True)
            if count_digit_tokens(r["hypothesis"])
        ),
        "load_s": p["load_s"],
        "transcribe_s": p["transcribe_s_total"],
        "audio_s": p["audio_s_total"],
        "rtf_total": p["rtf_total"],
        "rtf_median": p["rtf_median"],
        "peak_rss_mib": p["peak_rss_mib"],
    }


def paired(results: list[SizeResult]) -> list[dict]:
    """Each size against the last one of the run (the largest): pooled WER difference in
    percentage points with its 95 % interval, on the same bootstrap draws for both sides."""
    if len(results) < 2:
        return []
    clips = {
        r.size: [clip_counts(x["reference"], x["hypothesis"]) for x in r.rows] for r in results
    }
    base = results[-1].size
    out = []
    for r in results[:-1]:
        point, lo, hi = paired_difference(clips[r.size], clips[base])
        out.append(
            {
                "pair": f"{r.size} - {base}",
                "diff_pp": round(point * 100, 2),
                "ci_low_pp": round(lo * 100, 2),
                "ci_high_pp": round(hi * 100, 2),
            }
        )
    return out


def _load(env: dict, size: str, when: str) -> str:
    """`1-minute / 5-minute` load average of env.json for one size, or n/a."""
    per = env.get("per_size")
    rec = per.get(size) if isinstance(per, dict) else None
    snap = rec.get(when) if isinstance(rec, dict) else None
    avg = snap.get("loadavg") if isinstance(snap, dict) else None
    if not isinstance(avg, list) or len(avg) < 2:
        return "n/a"
    return f"{avg[0]:.2f} / {avg[1]:.2f}"


def render(results: list[SizeResult], env: dict) -> str:
    s = [summary(r) for r in results]
    pk = env.get("packages", {}) if isinstance(env.get("packages"), dict) else {}
    versions = ", ".join(f"{k} {v}" for k, v in pk.items() if v)
    first = results[0].perf
    head = (
        f"host: {env.get('cpu_model', 'unknown')}, {env.get('cpu_cores', '?')} cores, "
        f"{env.get('ram_gb', '?')} GB RAM; {versions}\n"
        f"engine: faster-whisper {first.get('compute_type')} on CPU, "
        f"beam size {first.get('beam_size')}, {first.get('cpu_threads')} threads, "
        f"language {first.get('language')}, no voice-activity filter; "
        f"one run per model, {s[0]['clips']} clips\n"
    )
    acc = [
        "| model | reference words | WER % | 95% interval % | substitutions | deletions "
        "| insertions "
        "| empty hypotheses | digit tokens in hypotheses | errors in clips with a digit token |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s:
        acc.append(
            f"| {r['size']} | {r['ref_words']} | {r['wer_pct']:.2f} "
            f"| {r['ci_low_pct']:.2f} to {r['ci_high_pct']:.2f} "
            f"| {r['substitutions']} | {r['deletions']} | {r['insertions']} "
            f"| {r['empty_hypotheses']} "
            f"| {r['digit_tokens']} | {r['digit_clip_errors']} |"
        )
    spd = [
        "| model | load s | transcribe s | audio s | real-time factor, total "
        "| real-time factor, median | peak RSS MiB "
        "| host load 1 / 5 min, before | host load 1 / 5 min, after |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s:
        spd.append(
            f"| {r['size']} | {r['load_s']:.3f} | {r['transcribe_s']:.3f} | {r['audio_s']:.3f} "
            f"| {r['rtf_total']:.4f} | {r['rtf_median']:.4f} | {r['peak_rss_mib']:.1f} "
            f"| {_load(env, r['size'], 'load_before')} | {_load(env, r['size'], 'load_after')} |"
        )
    text = head + "\n" + "\n".join(acc) + "\n\n" + "\n".join(spd) + "\n"
    pairs = paired(results)
    if pairs:
        rows = [
            "| pair, same clips | WER difference, points | 95% interval, points |",
            "|---|---|---|",
        ]
        rows += [
            f"| {p['pair']} | {p['diff_pp']:.2f} | {p['ci_low_pp']:.2f} to {p['ci_high_pp']:.2f} |"
            for p in pairs
        ]
        text += "\n" + "\n".join(rows) + "\n"
    return text
