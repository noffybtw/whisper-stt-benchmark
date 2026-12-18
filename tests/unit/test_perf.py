from __future__ import annotations

import inspect

from stt_bench import perf

CPUINFO = """processor\t: 0
vendor_id\t: SomeVendor
model name\t: Example CPU  @ 3.00GHz
cpu MHz\t\t: 3000.000

processor\t: 1
model name\t: Example CPU  @ 3.00GHz
"""


def test_cpuinfo_gives_the_model_string_and_the_core_count():
    assert perf.parse_cpuinfo(CPUINFO) == {"cpu_model": "Example CPU @ 3.00GHz", "cpu_cores": 2}
    assert perf.parse_cpuinfo("") == {"cpu_model": "unknown", "cpu_cores": 0}


def test_cpu_info_of_a_missing_file_is_unknown_not_a_crash(tmp_path):
    assert perf.cpu_info(str(tmp_path / "nope"))["cpu_cores"] == 0
    assert perf.ram_gb(str(tmp_path / "nope")) == 0


def test_ram_in_whole_gigabytes(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:       16384000 kB\nMemFree: 1 kB\n")
    assert perf.ram_gb(str(f)) == 16


def test_the_environment_holds_host_class_only_never_a_host_name():
    env = perf.environment()
    assert set(env) == {"os", "machine", "cpu_model", "cpu_cores", "ram_gb", "python", "packages"}
    source = inspect.getsource(perf)
    assert "platform.node" not in source and "gethostname" not in source and "getpass" not in source


def test_real_time_factor_is_time_over_audio():
    assert perf.rtf(2.0, 8.0) == 0.25


def test_summarize_uses_total_and_median_of_the_per_clip_values():
    per_clip = [
        {"audio_s": 2.0, "transcribe_s": 1.0, "rtf": 0.5},
        {"audio_s": 4.0, "transcribe_s": 1.0, "rtf": 0.25},
        {"audio_s": 4.0, "transcribe_s": 3.0, "rtf": 0.75},
        {"audio_s": 10.0, "transcribe_s": 3.0, "rtf": 0.3},
    ]
    assert perf.summarize(per_clip) == {
        "audio_s_total": 20.0,
        "transcribe_s_total": 8.0,
        "rtf_total": 0.4,
        "rtf_median": 0.4,
    }


def test_peak_rss_is_positive_and_does_not_shrink():
    first = perf.peak_rss_mib()
    block = bytearray(50 * 1024 * 1024)
    block[::4096] = b"x" * len(block[::4096])
    second = perf.peak_rss_mib()
    assert first > 0 and second >= first
    del block
    assert perf.peak_rss_mib() >= second
