"""Comparator evaluation under the identical MIT-BIH protocol.

Two robustness/comparison runs, scored exactly like the headline result
(first channel unless stated, +/-150 ms matching, ANSI/AAMI EC57,
all 48 records and the AAMI 44):

- **WFDB XQRS** (``wfdb.processing.XQRS``), the reference QRS detector
  shipped with the WFDB Python package, on the first channel.
- **This detector on the second channel**, as a lead-dependence check
  (the second channel is usually V1/V2/V4/V5 depending on the record).

Requires the ``eval`` extra: ``pip install -e ".[eval]"``.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from .data import PACED_RECORDS, RECORDS, download_mitbih
from .evaluate import evaluate_record, summarise

CONFIGURATIONS = [
    ("pan_tompkins_channel_1", "pan-tompkins", 0),
    ("xqrs_channel_1", "xqrs", 0),
    ("pan_tompkins_channel_2", "pan-tompkins", 1),
]


def compare_all(data_dir: Path, results_dir: Path) -> dict:
    summary: dict = {
        "protocol": {
            "database": "MIT-BIH Arrhythmia Database (PhysioNet mitdb 1.0.0)",
            "matching_tolerance_ms": 150,
            "metrics": "sensitivity and positive predictivity per ANSI/AAMI EC57",
            "note": (
                "Identical protocol for every configuration; "
                "XQRS is wfdb.processing.XQRS with default settings."
            ),
        },
        "configurations": {},
    }
    rows = []
    for name, detector, channel in CONFIGURATIONS:
        results = [
            evaluate_record(data_dir, record, channel=channel, detector=detector)[0]
            for record in RECORDS
        ]
        aami = [r for r in results if r.record not in PACED_RECORDS]
        summary["configurations"][name] = {
            "detector": detector,
            "channel_index": channel,
            "all_48_records": summarise(results),
            "aami_44_records_excl_paced": summarise(aami),
            "per_record": [asdict(r) for r in results],
        }
        for label, subset in (("all_48", results), ("aami_44", aami)):
            s = summarise(subset)
            rows.append(
                {
                    "configuration": name,
                    "evaluation_set": label,
                    "beats": s["beats"],
                    "tp": s["tp"],
                    "fp": s["fp"],
                    "fn": s["fn"],
                    "gross_sensitivity": s["gross_sensitivity"],
                    "gross_positive_predictivity": s["gross_positive_predictivity"],
                    "average_sensitivity": s["average_sensitivity"],
                    "average_positive_predictivity": s["average_positive_predictivity"],
                    "failure_rate": s["failure_rate"],
                }
            )
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (results_dir / "comparison.csv").open("w", newline="") as handle:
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
    summary = compare_all(args.data_dir, args.results_dir)
    for name, config in summary["configurations"].items():
        s = config["all_48_records"]
        print(
            f"{name}: Se {s['gross_sensitivity'] * 100:.2f}%  "
            f"+P {s['gross_positive_predictivity'] * 100:.2f}%  "
            f"FP {s['fp']}  FN {s['fn']}"
        )


if __name__ == "__main__":
    main()
