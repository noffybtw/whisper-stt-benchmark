"""Pins the committed raw files of the local measurement: the table, the README block and the
RESULTS rows are regenerated from the raw files and compared. Skipped (one test) in the code commit,
which comes before the raw files; the results commit adds them."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from stt_bench import report, wer
from stt_bench.normalise import count_digit_tokens, normalise, words
from stt_bench.pick import read_ids, read_references
from tests.helpers import levenshtein

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results" / "20261218-rerun"
_spec = importlib.util.spec_from_file_location(
    "check_results", ROOT / "scripts" / "check_results.py"
)
check_results = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_results)

PCT, SEC, RTF, MIB = "{:.2f}", "{:.3f}", "{:.4f}", "{:.1f}"


def expected(size: str) -> dict[str, str]:
    """Every per-size row value, computed from the raw files (own Levenshtein where possible)."""
    rows = [json.loads(x) for x in (RUN / f"{size}.jsonl").read_text().splitlines()]
    perf = json.loads((RUN / f"perf-{size}.json").read_text())
    host = json.loads((RUN / "env.json").read_text())["per_size"][size]
    before, after = host["load_before"]["loadavg"], host["load_after"]["loadavg"]
    errors = sum(levenshtein(words(r["reference"]), words(r["hypothesis"])) for r in rows)
    digit_errors = sum(
        levenshtein(words(r["reference"]), words(r["hypothesis"]))
        for r in rows
        if any(ch.isdigit() for ch in r["hypothesis"])
    )
    total = sum(len(words(r["reference"])) for r in rows)
    clips = [wer.clip_counts(r["reference"], r["hypothesis"]) for r in rows]
    lo, hi = wer.bootstrap_interval(clips, resamples=1000, seed=1218)
    return {
        "corpus WER": PCT.format(100 * errors / total),
        "bootstrap interval, lower bound": PCT.format(100 * lo),
        "bootstrap interval, upper bound": PCT.format(100 * hi),
        "reference words": str(total),
        "empty hypotheses": str(sum(1 for r in rows if not normalise(r["hypothesis"]))),
        "digit tokens in hypotheses": str(sum(count_digit_tokens(r["hypothesis"]) for r in rows)),
        "errors in clips with a digit token": str(digit_errors),
        "model load time": SEC.format(perf["load_s"]),
        "transcribe time, all clips": SEC.format(sum(c["transcribe_s"] for c in perf["per_clip"])),
        "real-time factor, total": RTF.format(
            sum(c["transcribe_s"] for c in perf["per_clip"])
            / sum(c["audio_s"] for c in perf["per_clip"])
        ),
        "real-time factor, median": RTF.format(perf["rtf_median"]),
        "peak RSS of the fresh process": MIB.format(perf["peak_rss_mib"]),
        "host load average before the size, 1 minute": PCT.format(before[0]),
        "host load average before the size, 5 minutes": PCT.format(before[1]),
        "host load average after the size, 1 minute": PCT.format(after[0]),
        "host load average after the size, 5 minutes": PCT.format(after[1]),
        "seconds waited for a calm host before the size": "{:.1f}".format(host["waited_s"]),
        "host under the calm limits when the size started": "yes" if host["calm_reached"] else "no",
    }


def test_committed_results_regenerate_byte_for_byte():
    if not RUN.is_dir():
        pytest.skip("the raw results come with the results commit")
    results, env = report.load_run(RUN)
    table = report.render(results, env)
    assert table == (RUN / "table.md").read_text()
    readme = (ROOT / "README.md").read_text()
    assert f"```text\n{table}```" in readme
    ids = read_ids(ROOT / "data" / "clips.txt")
    assert list(read_references(ROOT / "data" / "references.jsonl")) == ids
    rows, problems = check_results.parse_results((ROOT / "docs" / "RESULTS.md").read_text())
    assert problems == []
    env = json.loads((RUN / "env.json").read_text())
    cpus = {str(v["load_before"]["cpu_count"]) for v in env["per_size"].values()}
    cpu_rows = [r for r in rows.values() if r["Metric"].startswith("logical CPUs")]
    assert len(cpus) == 1 and [r["Value"] for r in cpu_rows] == list(cpus)
    paired = {
        f"{p['pair']}: paired WER difference{part}": PCT.format(p[key])
        for p in report.paired(results)
        for part, key in (
            ("", "diff_pp"),
            (", interval lower bound", "ci_low_pp"),
            (", interval upper bound", "ci_high_pp"),
        )
    }
    assert [r["Value"] for r in rows.values() if r["Metric"] in paired] == list(paired.values())
    assert len(paired) == 3 * (len(results) - 1)
    seen = 0
    for res in results:
        want = expected(res.size)
        for rid, row in rows.items():
            m = re.fullmatch(rf"{re.escape(res.size)}: (.+)", row["Metric"])
            if m and m.group(1) in want:
                assert row["Value"] == want[m.group(1)], f"{rid} {row['Metric']}"
                seen += 1
    assert seen == 18 * len(results)
