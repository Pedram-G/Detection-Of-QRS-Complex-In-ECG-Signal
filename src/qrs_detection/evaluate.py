"""MIT-BIH evaluation: sensitivity and positive predictivity (ANSI/AAMI).

Detections are matched to reference beat annotations within +/-150 ms,
following ANSI/AAMI EC57. Results are reported per record and overall,
both gross (pooled counts) and average (mean of per-record values), for
all 48 records (comparable to Pan & Tompkins 1985) and for the 44-record
AAMI set that excludes the paced records 102, 104, 107 and 217.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import wfdb

from .data import PACED_RECORDS, RECORDS, download_mitbih
from .detector import detect_qrs

# WFDB beat annotation symbols (non-beat annotations are ignored).
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
MATCH_TOLERANCE_S = 0.150


@dataclass
class RecordResult:
    record: str
    channel: str
    beats: int
    tp: int
    fp: int
    fn: int
    sensitivity: float
    positive_predictivity: float


def match_detections(
    reference: np.ndarray, detected: np.ndarray, tolerance: int
) -> tuple[int, int, int]:
    """Greedy one-to-one matching within +/-tolerance samples -> TP, FP, FN."""
    reference = np.sort(np.asarray(reference, dtype=int))
    detected = np.sort(np.asarray(detected, dtype=int))
    used = np.zeros(len(detected), dtype=bool)
    tp = 0
    for ref in reference:
        lo = np.searchsorted(detected, ref - tolerance)
        hi = np.searchsorted(detected, ref + tolerance, side="right")
        candidates = [i for i in range(lo, hi) if not used[i]]
        if candidates:
            best = min(candidates, key=lambda i: abs(detected[i] - ref))
            used[best] = True
            tp += 1
    fn = len(reference) - tp
    fp = len(detected) - tp
    return tp, fp, fn


def evaluate_record(data_dir: Path, record: str) -> RecordResult:
    path = str(data_dir / record)
    header = wfdb.rdheader(path)
    signal, _ = wfdb.rdsamp(path, channels=[0])
    annotation = wfdb.rdann(path, "atr")
    reference = np.array(
        [
            sample
            for sample, symbol in zip(annotation.sample, annotation.symbol, strict=True)
            if symbol in BEAT_SYMBOLS
        ],
        dtype=int,
    )
    result = detect_qrs(signal[:, 0], header.fs)
    tolerance = int(round(MATCH_TOLERANCE_S * header.fs))
    tp, fp, fn = match_detections(reference, result.r_peaks, tolerance)
    return RecordResult(
        record=record,
        channel=header.sig_name[0],
        beats=len(reference),
        tp=tp,
        fp=fp,
        fn=fn,
        sensitivity=tp / (tp + fn) if tp + fn else float("nan"),
        positive_predictivity=tp / (tp + fp) if tp + fp else float("nan"),
    )


def summarise(results: list[RecordResult]) -> dict:
    tp = sum(r.tp for r in results)
    fp = sum(r.fp for r in results)
    fn = sum(r.fn for r in results)
    beats = sum(r.beats for r in results)
    return {
        "records": len(results),
        "beats": beats,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gross_sensitivity": tp / (tp + fn),
        "gross_positive_predictivity": tp / (tp + fp),
        "average_sensitivity": float(np.mean([r.sensitivity for r in results])),
        "average_positive_predictivity": float(
            np.mean([r.positive_predictivity for r in results])
        ),
        "failure_rate": (fp + fn) / beats,
    }


def evaluate_all(data_dir: Path, results_dir: Path) -> dict:
    results = [evaluate_record(data_dir, record) for record in RECORDS]
    aami = [r for r in results if r.record not in PACED_RECORDS]
    summary = {
        "protocol": {
            "database": "MIT-BIH Arrhythmia Database (PhysioNet mitdb 1.0.0)",
            "channel": "first channel of each record",
            "matching_tolerance_ms": 150,
            "metrics": "sensitivity and positive predictivity per ANSI/AAMI EC57",
        },
        "all_48_records": summarise(results),
        "aami_44_records_excl_paced": summarise(aami),
        "per_record": [asdict(r) for r in results],
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "mitbih_results.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    with (results_dir / "mitbih_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not (args.data_dir / "100.dat").exists():
        download_mitbih(args.data_dir)
    summary = evaluate_all(args.data_dir, args.results_dir)
    for key in ("all_48_records", "aami_44_records_excl_paced"):
        s = summary[key]
        print(
            f"{key}: Se {s['gross_sensitivity'] * 100:.2f}%  "
            f"+P {s['gross_positive_predictivity'] * 100:.2f}%  "
            f"FP {s['fp']}  FN {s['fn']}  beats {s['beats']}"
        )


if __name__ == "__main__":
    main()
