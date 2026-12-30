"""Runtime benchmark: how fast is the detector relative to real time?

Pan & Tompkins titled their paper "A Real-Time QRS Detection Algorithm",
so the rebuild reports its speed honestly. Method: each MIT-BIH record
(30 min, 360 Hz, first channel) is loaded once, then ``detect_qrs`` is
timed with ``time.perf_counter`` over repeated runs (median reported).
Signal loading / disk I/O is excluded; resampling 360 -> 200 Hz is
included, as it is part of detection. One warm-up run precedes timing.
The WFDB XQRS comparator is timed the same way for context.

Requires the ``eval`` extra: ``pip install -e ".[eval]"``.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

from .data import RECORDS, download_mitbih
from .evaluate import load_record, run_detector

REPEATS = 3


def time_detector(signal, fs: float, detector: str, repeats: int = REPEATS) -> float:
    """Median wall-clock seconds for one detection pass over ``signal``."""
    run_detector(signal, fs, detector)  # warm-up, untimed
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run_detector(signal, fs, detector)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def benchmark_all(data_dir: Path, results_dir: Path) -> dict:
    rows = []
    for record in RECORDS:
        header, signal, _, _ = load_record(data_dir, record, channel=0)
        duration_s = len(signal) / header.fs
        row = {"record": record, "duration_s": duration_s}
        for detector, key in (("pan-tompkins", "pan_tompkins"), ("xqrs", "xqrs")):
            seconds = time_detector(signal, header.fs, detector)
            row[f"{key}_ms"] = seconds * 1000
            row[f"{key}_x_realtime"] = duration_s / seconds
        rows.append(row)
    summary = {
        "method": (
            "Median of 3 timed detect passes per record after 1 warm-up; "
            "signal pre-loaded (I/O excluded); resampling included for "
            "Pan-Tompkins. Records are 30 min at 360 Hz, first channel."
        ),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor() or "unknown",
        },
        "records": len(rows),
        "pan_tompkins": {
            "median_ms_per_record": statistics.median(
                r["pan_tompkins_ms"] for r in rows
            ),
            "median_x_realtime": statistics.median(
                r["pan_tompkins_x_realtime"] for r in rows
            ),
        },
        "xqrs": {
            "median_ms_per_record": statistics.median(r["xqrs_ms"] for r in rows),
            "median_x_realtime": statistics.median(r["xqrs_x_realtime"] for r in rows),
        },
        "per_record": rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "runtime_benchmark.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    with (results_dir / "runtime_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not (args.data_dir / "100.dat").exists():
        download_mitbih(args.data_dir)
    summary = benchmark_all(args.data_dir, args.results_dir)
    for name in ("pan_tompkins", "xqrs"):
        s = summary[name]
        print(
            f"{name}: median {s['median_ms_per_record']:.0f} ms per 30-min record "
            f"({s['median_x_realtime']:.0f}x real time)"
        )


if __name__ == "__main__":
    main()
