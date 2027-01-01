"""One-at-a-time parameter sensitivity on MIT-BIH (all 48 records).

Each tunable parameter is varied around its 1985 default while the
others stay fixed, under the same +/-150 ms EC57 protocol as
``qrs-evaluate``. This shows which choices the headline numbers
actually depend on; it is not a parameter search and the defaults
are not re-tuned on the test database.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

from .data import RECORDS
from .detector import DetectorParams, detect_qrs
from .evaluate import load_record, match_detections

GRID: dict[str, list[float]] = {
    "threshold_factor": [0.15, 0.25, 0.35],
    "refractory_ms": [160.0, 200.0, 240.0],
    "integration_ms": [120.0, 150.0, 180.0],
    "searchback_factor": [1.40, 1.66, 1.90],
}


def _score(args: tuple[str, str, DetectorParams]) -> tuple[int, int, int, int]:
    data_dir, record, params = args
    header, signal, reference, _ = load_record(Path(data_dir), record)
    detected = detect_qrs(signal, header.fs, params).r_peaks
    tolerance = int(round(0.150 * header.fs))
    tp, fp, fn = match_detections(reference, detected, tolerance)
    return tp, fp, fn, len(reference)


def run_sensitivity(data_dir: Path, results_dir: Path, workers: int = 4) -> dict:
    rows = []
    seen: set[DetectorParams] = set()
    for name, values in GRID.items():
        for value in values:
            params = replace(DetectorParams(), **{name: value})
            if params in seen and name != "threshold_factor":
                # Baseline repeats across parameters; score it once and
                # reuse the row so every parameter shows its default.
                baseline = next(r for r in rows if r["is_default"])
                rows.append({**baseline, "parameter": name, "value": value})
                continue
            seen.add(params)
            jobs = [(str(data_dir), record, params) for record in RECORDS]
            with Pool(workers) as pool:
                scored = pool.map(_score, jobs)
            tp = sum(s[0] for s in scored)
            fp = sum(s[1] for s in scored)
            fn = sum(s[2] for s in scored)
            beats = sum(s[3] for s in scored)
            rows.append(
                {
                    "parameter": name,
                    "value": value,
                    "is_default": params == DetectorParams(),
                    "beats": beats,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "sensitivity": tp / (tp + fn),
                    "positive_predictivity": tp / (tp + fp),
                    "failure_rate": (fp + fn) / beats,
                }
            )
            print(
                name, value, rows[-1]["sensitivity"], rows[-1]["positive_predictivity"]
            )
    summary = {
        "protocol": "MIT-BIH all 48 records, first channel, +/-150 ms, "
        "one parameter varied at a time around the 1985 defaults",
        "rows": rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "sensitivity.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (results_dir / "sensitivity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_sensitivity(args.data_dir, args.results_dir)


if __name__ == "__main__":
    main()
