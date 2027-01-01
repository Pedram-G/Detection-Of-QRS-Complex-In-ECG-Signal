"""Second-dataset evaluation on the PhysioNet QT Database (qtdb 1.0.0).

The QT Database's manual ``q1c`` annotations cover only selected beats
(roughly 30-50 per record, chosen for waveform-boundary annotation), so
positive predictivity against them would count every unannotated true
beat as a false positive. Two honest numbers are therefore reported:

* sensitivity on the manually annotated ``q1c`` beats, and
* sensitivity / positive predictivity against the automatic ``pu0``
  annotations, labelled as automatic reference, not ground truth.

Records are 15 min, 250 Hz, two channels; the first channel is used,
matching the MIT-BIH protocol. Data is downloaded from PhysioNet and
never committed.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .detector import detect_qrs
from .evaluate import BEAT_SYMBOLS, RecordResult, match_detections, summarise

BASE_URL = "https://physionet.org/files/qtdb/1.0.0"
EXTENSIONS = ("hea", "dat", "q1c", "pu0")


def download_qt(data_dir: Path) -> list[str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    records_file = data_dir / "RECORDS"
    if not records_file.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/RECORDS", records_file)
    records = records_file.read_text().split()
    for record in records:
        for ext in EXTENSIONS:
            target = data_dir / f"{record}.{ext}"
            if not target.exists():
                urllib.request.urlretrieve(f"{BASE_URL}/{record}.{ext}", target)
    return records


def _reference(data_dir: Path, record: str, extension: str) -> np.ndarray:
    import wfdb

    try:
        annotation = wfdb.rdann(str(data_dir / record), extension)
    except FileNotFoundError:
        return np.empty(0, dtype=int)
    return np.array(
        [
            sample
            for sample, symbol in zip(annotation.sample, annotation.symbol, strict=True)
            if symbol in BEAT_SYMBOLS
        ],
        dtype=int,
    )


def evaluate_qt(data_dir: Path, results_dir: Path) -> dict:
    import wfdb

    records = download_qt(data_dir)
    manual: list[RecordResult] = []
    automatic: list[RecordResult] = []
    for record in records:
        header = wfdb.rdheader(str(data_dir / record))
        signal, _ = wfdb.rdsamp(str(data_dir / record), channels=[0])
        detected = detect_qrs(signal[:, 0], header.fs).r_peaks
        tolerance = int(round(0.150 * header.fs))
        for extension, bucket in (("q1c", manual), ("pu0", automatic)):
            reference = _reference(data_dir, record, extension)
            if len(reference) == 0:
                continue
            tp, fp, fn = match_detections(reference, detected, tolerance)
            bucket.append(
                RecordResult(
                    record=record,
                    channel=header.sig_name[0],
                    beats=len(reference),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    sensitivity=tp / (tp + fn) if tp + fn else float("nan"),
                    positive_predictivity=tp / (tp + fp) if tp + fp else float("nan"),
                )
            )
    summary = {
        "protocol": {
            "database": "QT Database (PhysioNet qtdb 1.0.0)",
            "channel": "first channel of each record",
            "matching_tolerance_ms": 150,
            "manual_q1c": "selected beats only; sensitivity only is meaningful",
            "automatic_pu0": "automatic annotations, not manual ground truth",
        },
        "manual_q1c_sensitivity": {
            "records": len(manual),
            "annotated_beats": sum(r.beats for r in manual),
            "tp": sum(r.tp for r in manual),
            "fn": sum(r.fn for r in manual),
            "gross_sensitivity": summarise(manual)["gross_sensitivity"],
            "average_sensitivity": summarise(manual)["average_sensitivity"],
        },
        "automatic_pu0": summarise(automatic),
        "per_record_manual": [asdict(r) for r in manual],
        "per_record_automatic": [asdict(r) for r in automatic],
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "qt_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (results_dir / "qt_results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["reference", "record", "beats", "tp", "fp", "fn", "se", "ppv"])
        for name, rows in (("q1c", manual), ("pu0", automatic)):
            for r in rows:
                writer.writerow(
                    [
                        name,
                        r.record,
                        r.beats,
                        r.tp,
                        r.fp,
                        r.fn,
                        f"{r.sensitivity:.4f}",
                        f"{r.positive_predictivity:.4f}",
                    ]
                )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/qtdb"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    summary = evaluate_qt(args.data_dir, args.results_dir)
    print(json.dumps(summary["manual_q1c_sensitivity"], indent=2))
    print(json.dumps(summary["automatic_pu0"], indent=2))


if __name__ == "__main__":
    main()
