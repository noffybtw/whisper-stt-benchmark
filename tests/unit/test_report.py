from __future__ import annotations

import json

import pytest

from stt_bench import report, wer
from stt_bench.cli import main
from tests.helpers import HYPS, IDS, REFS, make_run

PACKAGES = {
    "faster-whisper": "1.2.1",
    "ctranslate2": "4.9.4",
    "av": "16.1.0",
    "jiwer": "4.0.0",
    "numpy": "2.5.5",
}

TABLE_PIN = """host: Test CPU, 2 cores, 8 GB RAM; faster-whisper 1.2.1, ctranslate2 4.9.4, av 16.1.0, jiwer 4.0.0, numpy 2.5.5
engine: faster-whisper int8 on CPU, beam size 5, 4 threads, language en, no voice-activity filter; one run per model, 6 clips

| model | reference words | WER % | 95% interval % | substitutions | deletions | insertions | empty hypotheses | digit tokens in hypotheses | errors in clips with a digit token |
|---|---|---|---|---|---|---|---|---|---|
| tiny.en | 42 | 21.43 | 2.17 to 52.50 | 2 | 6 | 1 | 1 | 1 | 1 |
| base.en | 42 | 21.43 | 2.17 to 52.50 | 2 | 6 | 1 | 1 | 1 | 1 |

| model | load s | transcribe s | audio s | real-time factor, total | real-time factor, median | peak RSS MiB | host load 1 / 5 min, before | host load 1 / 5 min, after |
|---|---|---|---|---|---|---|---|---|
| tiny.en | 0.500 | 3.000 | 21.000 | 0.1429 | 0.1603 | 100.0 | 0.50 / 0.75 | 0.75 / 1.00 |
| base.en | 0.500 | 3.000 | 21.000 | 0.1429 | 0.1603 | 100.0 | 1.00 / 1.25 | 1.25 / 1.50 |

| pair, same clips | WER difference, points | 95% interval, points |
|---|---|---|
| tiny.en - base.en | 0.00 | 0.00 to 0.00 |
"""  # noqa: E501


def test_the_table_of_a_fake_run_is_pinned(tmp_path):
    run, clips_file, refs_file = make_run(tmp_path)
    results, env = report.load_run(run, clips_file, refs_file)
    host = {"cpu_model": "Test CPU", "cpu_cores": 2, "ram_gb": 8, "packages": PACKAGES}
    table = report.render(results, {**env, **host})
    assert table == TABLE_PIN


def test_summary_counts_digit_tokens_and_empty_hypotheses(tmp_path):
    run, clips_file, refs_file = make_run(tmp_path)
    results, _env = report.load_run(run, clips_file, refs_file)
    s = report.summary(results[0])
    assert s["digit_tokens"] == 1 and s["empty_hypotheses"] == 1
    assert s["clips"] == 6 and s["peak_rss_mib"] == 100.0
    assert 0 <= s["ci_low_pct"] <= s["ci_high_pct"]


def test_report_cli_prints_the_table_and_writes_it_when_asked(tmp_path, capsys):
    run, clips_file, refs_file = make_run(tmp_path)
    out = tmp_path / "table.md"
    args = [
        "report",
        str(run),
        "--clips",
        str(clips_file),
        "--refs",
        str(refs_file),
        "--out",
        str(out),
    ]
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert printed == out.read_text()
    assert "| tiny.en |" in printed and "| base.en |" in printed


def test_a_stored_wer_that_does_not_match_the_texts_is_refused(tmp_path, capsys):
    run, clips_file, refs_file = make_run(tmp_path)
    path = run / "tiny.en.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[1]["wer"] = 0.5
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert main(["report", str(run), "--clips", str(clips_file), "--refs", str(refs_file)]) == 2
    assert "does not match" in capsys.readouterr().err


def test_a_changed_perf_total_is_refused(tmp_path, capsys):
    run, clips_file, refs_file = make_run(tmp_path)
    path = run / "perf-tiny.en.json"
    obj = json.loads(path.read_text())
    obj["rtf_total"] = 0.01
    path.write_text(json.dumps(obj))
    assert main(["report", str(run), "--clips", str(clips_file), "--refs", str(refs_file)]) == 2
    assert "rtf_total" in capsys.readouterr().err


@pytest.mark.parametrize(
    "damage",
    ["not json", "[]", '{"id": "x"}'],
    ids=["not-json", "not-object", "missing-fields"],
)
def test_unreadable_rows_are_one_error_line(tmp_path, capsys, damage):
    run, clips_file, refs_file = make_run(tmp_path)
    (run / "tiny.en.jsonl").write_text(damage + "\n")
    assert main(["report", str(run), "--clips", str(clips_file), "--refs", str(refs_file)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("stt_bench:") and "Traceback" not in err


def test_a_run_directory_without_raw_files_is_refused(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert main(["report", str(tmp_path / "empty")]) == 2
    assert main(["report", str(tmp_path / "missing")]) == 2
    assert "no <size>.jsonl" in capsys.readouterr().err.splitlines()[0]


def test_a_repeated_clip_id_is_refused(tmp_path, capsys):
    run, clips_file, refs_file = make_run(tmp_path)
    path = run / "tiny.en.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], *lines[1:-1], lines[0]]) + "\n")
    assert main(["report", str(run), "--clips", str(clips_file), "--refs", str(refs_file)]) == 2
    assert "repeats a clip id" in capsys.readouterr().err


def test_a_punctuation_only_hypothesis_counts_as_empty(tmp_path):
    answers = {**HYPS, IDS[1]: "...", IDS[2]: " ?! "}
    run, clips_file, refs_file = make_run(tmp_path, answers=answers)
    results, _env = report.load_run(run, clips_file, refs_file)
    assert report.summary(results[0])["empty_hypotheses"] == 3  # "", "..." and " ?! "


def test_errors_in_clips_with_a_digit_token_are_counted(tmp_path):
    run, clips_file, refs_file = make_run(tmp_path)
    results, _env = report.load_run(run, clips_file, refs_file)
    s = report.summary(results[0])
    assert s["digit_tokens"] == 1 and s["digit_clip_errors"] == 1  # "saves 9" against "saves nine"
    answers = {**HYPS, IDS[4]: "a stitch on 1 time saved 9"}
    run2, _c, _r = make_run(tmp_path / "two", answers=answers)
    results2, _env = report.load_run(run2, clips_file, refs_file)
    s2 = report.summary(results2[0])
    assert s2["digit_tokens"] == 2 and s2["digit_clip_errors"] == 4


def test_a_size_whose_corpus_wer_is_above_100_percent_is_refused(tmp_path, capsys):
    answers = {i: f"{r} {'z ' * 12}" for i, r in zip(IDS, REFS, strict=True)}
    run, clips_file, refs_file = make_run(tmp_path, answers=answers)
    assert main(["report", str(run), "--clips", str(clips_file), "--refs", str(refs_file)]) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.startswith("stt_bench: tiny.en.jsonl: corpus WER ") and out.err.count("\n") == 1
    assert "above 100 %" in out.err


def test_a_corpus_wer_of_exactly_100_percent_is_still_reported(tmp_path):
    answers = {i: " ".join("q" for _ in r.split()) for i, r in zip(IDS, REFS, strict=True)}
    run, clips_file, refs_file = make_run(tmp_path, answers=answers)
    results, _env = report.load_run(run, clips_file, refs_file)
    assert report.summary(results[0])["wer_pct"] == 100.0


def test_the_paired_table_compares_each_size_with_the_last_on_the_same_draws(tmp_path):
    rows_a = [{"reference": r, "hypothesis": HYPS[i]} for i, r in zip(IDS, REFS, strict=True)]
    rows_b = [{"reference": r, "hypothesis": r} for r in REFS]
    results = [
        report.SizeResult("tiny.en", rows_a, {}),
        report.SizeResult("base.en", rows_a, {}),
        report.SizeResult("small.en", rows_b, {}),
    ]
    got = report.paired(results)
    a = [wer.clip_counts(r["reference"], r["hypothesis"]) for r in rows_a]
    lo, hi = wer.bootstrap_interval(a)  # the last size is perfect: the interval of the other
    want = {
        "diff_pp": round(wer.pooled_wer(a) * 100, 2),
        "ci_low_pp": round(lo * 100, 2),
        "ci_high_pp": round(hi * 100, 2),
    }
    assert got == [{"pair": "tiny.en - small.en", **want}, {"pair": "base.en - small.en", **want}]
    assert report.paired(results[:1]) == []


def test_the_load_columns_say_n_a_when_env_json_has_no_load(tmp_path):
    run, clips_file, refs_file = make_run(tmp_path)
    results, env = report.load_run(run, clips_file, refs_file)
    assert "| 0.50 / 0.75 | 0.75 / 1.00 |" in report.render(results, env)
    assert "| n/a | n/a |" in report.render(results, {})
