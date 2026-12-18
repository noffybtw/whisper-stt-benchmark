from __future__ import annotations

from pathlib import Path

import pytest

from stt_bench import corpus, pick
from stt_bench.cli import main
from tests.helpers import make_corpus

DATA = Path(__file__).resolve().parents[2] / "data"


def synthetic(speakers=6, per=12) -> dict[str, float]:
    return {f"{100 + s}-1-{u:04d}": 2.0 + 0.5 * u for s in range(speakers) for u in range(per)}


def test_ranked_is_pinned_for_the_fixed_seed():
    got = pick.ranked(synthetic(speakers=3, per=4), "clips")
    assert got == [
        "102-1-0001", "101-1-0000", "100-1-0002", "102-1-0003", "101-1-0001", "100-1-0003",
        "102-1-0000", "101-1-0003", "100-1-0001", "102-1-0002", "101-1-0002", "100-1-0000",
    ]  # fmt: skip


def test_ranked_does_not_depend_on_the_order_of_the_input():
    d = synthetic()
    reversed_d = dict(reversed(list(d.items())))
    assert pick.ranked(d, "clips") == pick.ranked(reversed_d, "clips")


def test_the_first_round_takes_one_clip_of_every_speaker():
    d = synthetic(speakers=6, per=12)
    order = pick.ranked(d, "clips")
    assert len({u.split("-")[0] for u in order[:6]}) == 6
    assert len({u.split("-")[0] for u in order[6:12]}) == 6


def test_the_duration_range_is_applied_inclusive():
    d = {"1-1-0000": 1.99, "1-1-0001": 2.0, "2-1-0000": 20.0, "2-1-0001": 20.01, "3-1-0000": 10.0}
    assert sorted(pick.ranked(d, "clips")) == ["1-1-0001", "2-1-0000", "3-1-0000"]
    assert pick.ranked({"1-1-0000": 6.5, "1-1-0001": 6.0}, "sample") == ["1-1-0001"]


def test_an_excluded_clip_is_replaced_by_the_next_id_of_the_same_sequence():
    d = synthetic(speakers=8, per=12)
    base = pick.select(d)
    victim = base.clips[3]
    again = pick.select(d, {victim})
    assert victim not in again.clips
    full = [u for u in pick.ranked(d, "clips")]
    assert again.clips == [u for u in full if u != victim][: pick.CLIP_COUNT]
    assert again.clips[:3] == base.clips[:3]


def test_the_three_lists_do_not_overlap():
    sel = pick.select(synthetic(speakers=8, per=12))
    assert len(sel.clips) == pick.CLIP_COUNT and len(sel.sample) == pick.SAMPLE_COUNT
    assert not set(sel.clips) & set(sel.sample)
    assert sel.warmup not in sel.clips and sel.warmup not in sel.sample


def test_too_few_eligible_ids_is_an_error():
    with pytest.raises(ValueError, match="eligible"):
        pick.select(synthetic(speakers=2, per=5))


def test_write_then_check_on_a_small_corpus_then_a_change_is_found(tmp_path):
    root = make_corpus(tmp_path / "corpus", speakers=8, per_speaker=10)
    utts = corpus.load(root)
    durations = corpus.durations(utts)
    data = tmp_path / "data"
    pick.write(utts, pick.select(durations), data)
    assert pick.check(utts, durations, data) == []
    clips = data / "clips.txt"
    lines = clips.read_text().splitlines()
    clips.write_text("\n".join(lines[:2] + lines[3:2:-1] + lines[2:3] + lines[4:]) + "\n")
    assert any("clips.txt" in p for p in pick.check(utts, durations, data))
    pick.write(utts, pick.select(durations), data)
    assert pick.check(utts, durations, data) == []
    sample = data / "sample" / "references.txt"
    lines = sample.read_text().splitlines()
    sample.write_text("\n".join(lines[1:]) + "\n")  # one sample clip fewer
    assert any("sample/references.txt" in p for p in pick.check(utts, durations, data))


def test_pick_writes_no_audio(tmp_path):
    root = make_corpus(tmp_path / "corpus", speakers=8, per_speaker=10)
    utts = corpus.load(root)
    data = tmp_path / "data"
    written = pick.write(utts, pick.select(corpus.durations(utts)), data)
    names = sorted(str(p.relative_to(data)) for p in written)
    assert names == ["clips.txt", "references.jsonl", "sample/references.txt", "warmup.txt"]
    assert sorted(str(p.relative_to(data)) for p in data.rglob("*") if p.is_file()) == names


def test_an_excluded_id_listed_in_the_data_dir_is_honoured_by_check(tmp_path):
    root = make_corpus(tmp_path / "corpus", speakers=8, per_speaker=10)
    utts = corpus.load(root)
    durations = corpus.durations(utts)
    data = tmp_path / "data"
    first = pick.select(durations)
    (data).mkdir()
    (data / "excluded.txt").write_text(f"{first.clips[0]}  # reason\n")
    pick.write(utts, pick.select(durations, {first.clips[0]}), data)
    assert pick.check(utts, durations, data) == []
    assert first.clips[0] not in pick.read_ids(data / "clips.txt")


def test_cli_pick_check_exit_codes(tmp_path, capsys):
    root = make_corpus(tmp_path / "corpus", speakers=8, per_speaker=10)
    data = tmp_path / "data"
    assert main(["pick", "--write", "--corpus", str(root), "--data", str(data)]) == 0
    assert main(["pick", "--check", "--corpus", str(root), "--data", str(data)]) == 0
    (data / "warmup.txt").write_text("# x\n100-1-0000\n")
    assert main(["pick", "--check", "--corpus", str(root), "--data", str(data)]) == 1
    assert "warmup.txt" in capsys.readouterr().out
    assert main(["pick", "--check", "--corpus", str(tmp_path / "nothing")]) == 2


def test_the_committed_lists_are_consistent():
    clips = pick.read_ids(DATA / "clips.txt")
    refs = pick.read_references(DATA / "references.jsonl")
    sample = pick.read_sample_references(DATA / "sample" / "references.txt")
    warm = pick.read_ids(DATA / "warmup.txt")
    assert len(clips) == pick.CLIP_COUNT == len(set(clips))
    assert list(refs) == clips and all(refs.values())
    assert len({c.split("-")[0] for c in clips}) == 40  # every test-clean speaker
    assert len(sample) == pick.SAMPLE_COUNT and not set(sample) & set(clips)
    assert all(u.count("-") == 2 and text for u, text in sample.items())
    assert len(warm) == 1 and warm[0] not in clips and warm[0] not in sample
    for uid in clips:
        assert uid.count("-") == 2
    excluded = pick.read_ids(DATA / "excluded.txt") if (DATA / "excluded.txt").is_file() else []
    assert not set(excluded) & (set(clips) | set(sample) | set(warm))
