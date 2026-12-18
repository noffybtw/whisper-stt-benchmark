"""Speed and memory figures: real-time factor, peak RSS of the process, host class.

The host name is never read; the CPU model string and the core count come from /proc/cpuinfo.
"""

from __future__ import annotations

import platform
import resource
import statistics
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

PACKAGES = ("faster-whisper", "ctranslate2", "av", "jiwer", "numpy")


def parse_cpuinfo(text: str) -> dict[str, object]:
    model = None
    cores = 0
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key == "processor":
            cores += 1
        elif key == "model name" and model is None:
            model = " ".join(value.split())
    return {"cpu_model": model or "unknown", "cpu_cores": cores}


def cpu_info(path: str = "/proc/cpuinfo") -> dict[str, object]:
    try:
        return parse_cpuinfo(Path(path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return {"cpu_model": "unknown", "cpu_cores": 0}


def ram_gb(path: str = "/proc/meminfo") -> int:
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024)
    except (OSError, ValueError, IndexError):
        pass
    return 0


def peak_rss_mib() -> float:
    """Peak resident set size of this process in MiB (ru_maxrss is in KiB on Linux)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def rtf(transcribe_s: float, audio_s: float) -> float:
    """Real-time factor: transcription time over audio duration (below one is faster)."""
    return transcribe_s / audio_s


def environment() -> dict[str, object]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "os": platform.system(),
        "machine": platform.machine(),
        **cpu_info(),
        "ram_gb": ram_gb(),
        "python": platform.python_version(),
        "packages": versions,
    }


def summarize(per_clip: Sequence[dict[str, float]]) -> dict[str, float]:
    """Totals from the stored per-clip values (`audio_s`, `transcribe_s`, `rtf`).

    Rounded the same way on write and on check, so the report can recompute them exactly."""
    audio = round(sum(c["audio_s"] for c in per_clip), 3)
    spent = round(sum(c["transcribe_s"] for c in per_clip), 4)
    return {
        "audio_s_total": audio,
        "transcribe_s_total": spent,
        "rtf_total": round(rtf(spent, audio), 4),
        "rtf_median": round(statistics.median(c["rtf"] for c in per_clip), 4),
    }
