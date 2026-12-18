"""The three bad samples of the card, as named tests (tests/bad_samples/README.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stt_bench import report, runner, wer
from stt_bench.cli import main
from tests.helpers import REFS, clips_for, fake_spawn, make_run


def test_bad_sample_1_one_substituted_word_in_ten_gives_wer_one_tenth_exactly():
    ref = "the quick brown fox jumps over the lazy dog today"
    hyp = "the quick brown fox jumps over the sleepy dog today"
    assert len(ref.split()) == 10
    counts = wer.clip_counts(ref, hyp)
    assert counts.errors == 1 and counts.substitutions == 1
    assert counts.wer == 0.1
    assert wer.corpus_wer([ref], [hyp]) == 0.1


def test_bad_sample_1_the_stored_row_value_is_one_tenth_too():
    clips = clips_for(ids=["1-1-0000"], refs=[REFS[0]], durations=[4.0])
    answers = {"1-1-0000": "the quick brown fox jumps over the sleepy dog today"}
    rows, _perf = runner.run_size("tiny.en", clips, Path("x"), None, spawn=fake_spawn(answers))
    assert rows[0]["wer"] == 0.1


def test_bad_sample_2_an_empty_hypothesis_gives_wer_one_and_is_counted_not_skipped():
    counts = wer.clip_counts("all is well that ends well", "")
    assert counts.wer == 1.0
    assert counts.deletions == counts.ref_words == 6
    refs, hyps = ["a b c d", "e f"], ["", "e f"]
    assert wer.corpus_wer(refs, hyps) == pytest.approx(4 / 6)  # the empty clip is in the total


def test_bad_sample_2_the_report_keeps_the_empty_clip_and_says_so(tmp_path, capsys):
    run, clips_file, refs_file = make_run(tmp_path)
    rows = [json.loads(line) for line in (run / "tiny.en.jsonl").read_text().splitlines()]
    empty = [r for r in rows if r["hypothesis"] == ""]
    assert len(empty) == 1 and empty[0]["wer"] == 1.0
    assert len(rows) == len(REFS)
    results, _env = report.load_run(run, clips_file, refs_file)
    summary = report.summary(results[0])
    assert summary["clips"] == len(REFS)
    assert summary["empty_hypotheses"] == 1
    assert summary["deletions"] >= empty[0]["reference"].count(" ") + 1


def _shift_ids(rows):
    ids = [r["id"] for r in rows]
    for r, new in zip(rows, ids[1:] + ids[:1], strict=True):
        r["id"] = new


def _shift_references(rows):
    refs = [r["reference"] for r in rows]
    for r, new in zip(rows, refs[1:] + refs[:1], strict=True):
        r["reference"] = new


def _shift_rows(rows):
    rows.append(rows.pop(0))


def _drop_first_and_shift_ids_down(rows):
    ids = [r["id"] for r in rows]
    rows.pop()
    for r, new in zip(rows, ids[1:], strict=False):
        r["id"] = new


@pytest.mark.parametrize(
    "shift",
    [_shift_ids, _shift_references, _shift_rows, _drop_first_and_shift_ids_down],
    ids=["ids", "references", "rows", "ids-one-fewer"],
)
def test_bad_sample_3_ids_shifted_by_one_are_refused_with_exit_2_not_averaged(
    tmp_path, capsys, shift
):
    run, clips_file, refs_file = make_run(tmp_path)
    args = ["report", str(run), "--clips", str(clips_file), "--refs", str(refs_file)]
    assert main(args) == 0  # control: the untouched run is accepted
    assert "tiny.en" in capsys.readouterr().out
    path = run / "tiny.en.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    shift(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert main(args) == 2
    out = capsys.readouterr()
    assert "id check" in out.err
    assert out.out == ""  # no table, nothing averaged


def test_bad_sample_3_a_hypothesis_file_shifted_against_the_committed_references(tmp_path, capsys):
    run, clips_file, refs_file = make_run(tmp_path)
    # the references file is the trusted side: rotate it by one clip
    lines = refs_file.read_text().splitlines()
    shifted = tmp_path / "refs-shifted.jsonl"
    shifted.write_text("\n".join(lines[1:] + lines[:1]) + "\n")
    assert main(["report", str(run), "--clips", str(clips_file), "--refs", str(shifted)]) == 2
    assert "id check" in capsys.readouterr().err
