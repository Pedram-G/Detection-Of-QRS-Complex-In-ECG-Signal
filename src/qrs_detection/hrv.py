"""Downstream demo: RR intervals and HRV from detected R peaks.

On a clean MIT-BIH record (100), RR intervals from this detector are
compared with RR intervals from the reference annotations, and the
standard time-domain HRV measures SDNN and RMSSD are computed both
ways. This is a sanity demo of what the detections are good for, not
a clinical HRV analysis (no ectopic-beat editing beyond dropping
implausible RR intervals outside 300-2000 ms).

Requires the ``eval`` extra: ``pip install -e ".[eval]"``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import download_mitbih
from .detector import detect_qrs
from .evaluate import load_record

RECORD = "100"
RR_MIN_MS = 300.0
RR_MAX_MS = 2000.0


def rr_intervals_ms(peaks: np.ndarray, fs: float) -> np.ndarray:
    """Plausible RR intervals in milliseconds from R-peak sample indices."""
    rr = np.diff(np.sort(np.asarray(peaks, dtype=float))) / fs * 1000.0
    return rr[(rr >= RR_MIN_MS) & (rr <= RR_MAX_MS)]


def hrv_measures(rr_ms: np.ndarray) -> dict:
    """SDNN and RMSSD (ms) plus mean heart rate from RR intervals."""
    return {
        "intervals": int(len(rr_ms)),
        "mean_rr_ms": float(np.mean(rr_ms)),
        "mean_hr_bpm": float(60000.0 / np.mean(rr_ms)),
        "sdnn_ms": float(np.std(rr_ms, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr_ms) ** 2))),
    }


def hrv_demo(data_dir: Path, results_dir: Path, record: str = RECORD) -> dict:
    header, signal, reference, _ = load_record(data_dir, record, channel=0)
    detected = detect_qrs(signal, header.fs).r_peaks
    summary = {
        "record": record,
        "channel": header.sig_name[0],
        "note": (
            "RR intervals outside 300-2000 ms dropped; no ectopic editing. "
            "Demo only, not clinical HRV."
        ),
        "from_annotations": hrv_measures(rr_intervals_ms(reference, header.fs)),
        "from_detections": hrv_measures(rr_intervals_ms(detected, header.fs)),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "hrv_demo.json").write_text(json.dumps(summary, indent=2) + "\n")
    _figure(signal, header.fs, reference, detected, results_dir / "hrv_demo.png")
    return summary


def _figure(signal, fs, reference, detected, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rr_ref = rr_intervals_ms(reference, fs)
    rr_det = rr_intervals_ms(detected, fs)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    seconds = 10
    t = np.arange(int(seconds * fs)) / fs
    axes[0].plot(t, signal[: len(t)], lw=0.8)
    for peaks, marker, label in (
        (reference, "o", "annotation"),
        (detected, "x", "detected"),
    ):
        in_window = peaks[peaks < seconds * fs]
        axes[0].plot(in_window / fs, signal[in_window], marker, ms=7, label=label)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("ECG (mV)")
    axes[0].set_title(f"MIT-BIH record {RECORD}, first {seconds} s")
    axes[0].legend(loc="upper right")
    axes[1].plot(rr_ref, lw=0.7, label="from annotations")
    axes[1].plot(rr_det, lw=0.7, alpha=0.8, label="from detections")
    axes[1].set_xlabel("Beat number")
    axes[1].set_ylabel("RR interval (ms)")
    axes[1].set_title("RR tachogram: annotations vs detections (full record)")
    axes[1].legend(loc="upper right")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not (args.data_dir / "100.dat").exists():
        download_mitbih(args.data_dir)
    summary = hrv_demo(args.data_dir, args.results_dir)
    for key in ("from_annotations", "from_detections"):
        s = summary[key]
        print(
            f"{key}: SDNN {s['sdnn_ms']:.1f} ms  RMSSD {s['rmssd_ms']:.1f} ms  "
            f"mean HR {s['mean_hr_bpm']:.1f} bpm"
        )


if __name__ == "__main__":
    main()
