"""MIT-BIH evaluation: sensitivity and positive predictivity (ANSI/AAMI).

Detections are matched to reference beat annotations within +/-150 ms,
following ANSI/AAMI EC57. Results are reported per record and overall,
both gross (pooled counts) and average (mean of per-record values), for
all 48 records (comparable to Pan & Tompkins 1985) and for the 44-record
AAMI set that excludes the paced records 102, 104, 107 and 217.

The same protocol is reused for the WFDB XQRS comparator and the
second-channel robustness check (see ``compare.py``), so every detector
is scored identically. WFDB is imported lazily: it is only needed for
evaluation (``pip install -e ".[eval]"``), not for detection itself.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .data import PACED_RECORDS, RECORDS, download_mitbih
from .detector import detect_qrs

# WFDB beat annotation symbols (non-beat annotations are ignored).
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
MATCH_TOLERANCE_S = 0.150
DETECTORS = ("pan-tompkins", "xqrs")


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


def matched_reference_mask(
    reference: np.ndarray, detected: np.ndarray, tolerance: int
) -> np.ndarray:
    """Greedy one-to-one matching; True where a reference beat was matched."""
    reference = np.sort(np.asarray(reference, dtype=int))
    detected = np.sort(np.asarray(detected, dtype=int))
    used = np.zeros(len(detected), dtype=bool)
    matched = np.zeros(len(reference), dtype=bool)
    for i, ref in enumerate(reference):
        lo = np.searchsorted(detected, ref - tolerance)
        hi = np.searchsorted(detected, ref + tolerance, side="right")
        candidates = [j for j in range(lo, hi) if not used[j]]
        if candidates:
            best = min(candidates, key=lambda j: abs(detected[j] - ref))
            used[best] = True
            matched[i] = True
    return matched


def match_detections(
    reference: np.ndarray, detected: np.ndarray, tolerance: int
) -> tuple[int, int, int]:
    """Greedy one-to-one matching within +/-tolerance samples -> TP, FP, FN."""
    matched = matched_reference_mask(reference, detected, tolerance)
    tp = int(matched.sum())
    fn = len(reference) - tp
    fp = len(detected) - tp
    return tp, fp, fn


def run_detector(signal: np.ndarray, fs: float, detector: str) -> np.ndarray:
    """Run a named detector on one channel; return R-peak sample indices."""
    if detector == "pan-tompkins":
        return detect_qrs(signal, fs).r_peaks
    if detector == "xqrs":
        from wfdb.processing import XQRS

        xqrs = XQRS(sig=np.asarray(signal, dtype=float), fs=fs)
        xqrs.detect(verbose=False)
        return np.asarray(xqrs.qrs_indices, dtype=int)
    raise ValueError(f"unknown detector {detector!r}; choose from {DETECTORS}")


def load_record(data_dir: Path, record: str, channel: int = 0):
    """Load one MIT-BIH channel plus reference beat samples and symbols."""
    import wfdb

    path = str(data_dir / record)
    header = wfdb.rdheader(path)
    signal, _ = wfdb.rdsamp(path, channels=[channel])
    annotation = wfdb.rdann(path, "atr")
    beats = [
        (sample, symbol)
        for sample, symbol in zip(annotation.sample, annotation.symbol, strict=True)
        if symbol in BEAT_SYMBOLS
    ]
    reference = np.array([sample for sample, _ in beats], dtype=int)
    symbols = [symbol for _, symbol in beats]
    return header, signal[:, 0], reference, symbols


def evaluate_record(
    data_dir: Path,
    record: str,
    channel: int = 0,
    detector: str = "pan-tompkins",
) -> tuple[RecordResult, Counter, Counter]:
    """Score one record; also return FN and total counts by beat symbol."""
    header, signal, reference, symbols = load_record(data_dir, record, channel)
    detected = run_detector(signal, header.fs, detector)
    tolerance = int(round(MATCH_TOLERANCE_S * header.fs))
    matched = matched_reference_mask(reference, detected, tolerance)
    tp = int(matched.sum())
    fn = len(reference) - tp
    fp = len(detected) - tp
    result = RecordResult(
        record=record,
        channel=header.sig_name[channel],
        beats=len(reference),
        tp=tp,
        fp=fp,
        fn=fn,
        sensitivity=tp / (tp + fn) if tp + fn else float("nan"),
        positive_predictivity=tp / (tp + fp) if tp + fp else float("nan"),
    )
    fn_by_type = Counter(
        symbol for symbol, hit in zip(symbols, matched, strict=True) if not hit
    )
    total_by_type = Counter(symbols)
    return result, fn_by_type, total_by_type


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


def fn_by_beat_type_table(fn_by_type: Counter, total_by_type: Counter) -> list[dict]:
    """Missed beats by annotation symbol, most missed first."""
    rows = [
        {
            "symbol": symbol,
            "beats": total,
            "fn": fn_by_type.get(symbol, 0),
            "miss_rate": fn_by_type.get(symbol, 0) / total if total else float("nan"),
        }
        for symbol, total in total_by_type.items()
    ]
    return sorted(rows, key=lambda r: (-r["fn"], r["symbol"]))


def evaluate_all(data_dir: Path, results_dir: Path) -> dict:
    evaluated = [evaluate_record(data_dir, record) for record in RECORDS]
    results = [r for r, _, _ in evaluated]
    fn_by_type: Counter = Counter()
    total_by_type: Counter = Counter()
    for _, fn_counter, total_counter in evaluated:
        fn_by_type.update(fn_counter)
        total_by_type.update(total_counter)
    aami = [r for r in results if r.record not in PACED_RECORDS]
    beat_type_rows = fn_by_beat_type_table(fn_by_type, total_by_type)
    summary = {
        "protocol": {
            "database": "MIT-BIH Arrhythmia Database (PhysioNet mitdb 1.0.0)",
            "channel": "first channel of each record",
            "matching_tolerance_ms": 150,
            "metrics": "sensitivity and positive predictivity per ANSI/AAMI EC57",
        },
        "all_48_records": summarise(results),
        "aami_44_records_excl_paced": summarise(aami),
        "fn_by_beat_type": beat_type_rows,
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
    with (results_dir / "fn_by_beat_type.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["symbol", "beats", "fn", "miss_rate"]
        )
        writer.writeheader()
        writer.writerows(beat_type_rows)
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
