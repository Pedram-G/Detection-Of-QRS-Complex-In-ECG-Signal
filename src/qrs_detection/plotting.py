"""Pipeline-stage figure on a real MIT-BIH segment, mirroring the report."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb

from .detector import detect_qrs
from .filters import DESIGN_FS


def pipeline_figure(
    data_dir: Path,
    record: str = "100",
    start_s: float = 10.0,
    seconds: float = 8.0,
    out: Path = Path("results/pipeline_stages.png"),
) -> Path:
    path = str(data_dir / record)
    header = wfdb.rdheader(path)
    signal, _ = wfdb.rdsamp(path, channels=[0])
    result = detect_qrs(signal[:, 0], header.fs)
    lo = int(start_s * DESIGN_FS)
    hi = lo + int(seconds * DESIGN_FS)
    t = np.arange(lo, hi) / DESIGN_FS
    peaks = result.r_peaks_200hz[
        (result.r_peaks_200hz >= lo) & (result.r_peaks_200hz < hi)
    ]

    panels = [
        ("Raw ECG (200 Hz)", result.signal_200hz, "tab:blue"),
        ("Band-pass filtered (5-15 Hz)", result.stages["bandpass"], "tab:purple"),
        ("Derivative", result.stages["derivative"], "tab:orange"),
        ("Squared", result.stages["squared"], "tab:brown"),
        (
            "Moving-window integration (150 ms)",
            result.stages["integrated"],
            "tab:green",
        ),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 9), sharex=True)
    for ax, (title, waveform, colour) in zip(axes, panels, strict=True):
        ax.plot(t, waveform[lo:hi], colour, lw=0.9)
        ax.set_ylabel(title, fontsize=8)
        ax.grid(alpha=0.3)
        for peak in peaks:
            ax.axvline(peak / DESIGN_FS, color="red", alpha=0.35, lw=0.8)
    axes[0].plot(
        peaks / DESIGN_FS,
        result.signal_200hz[peaks],
        "ro",
        ms=5,
        label="Detected R peaks",
    )
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].plot(t, result.threshold_i1[lo:hi], "k--", lw=1.0, label="Threshold I1")
    axes[-1].plot(t, result.spki[lo:hi], "r:", lw=1.0, label="SPKI (signal level)")
    axes[-1].plot(
        t, result.npki[lo:hi], "gray", ls=":", lw=1.0, label="NPKI (noise level)"
    )
    axes[-1].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(
        f"Pan-Tompkins pipeline - MIT-BIH record {record} "
        f"({header.sig_name[0]}), {start_s:.0f}-{start_s + seconds:.0f} s"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--record", default="100")
    parser.add_argument("--out", type=Path, default=Path("results/pipeline_stages.png"))
    args = parser.parse_args()
    print(pipeline_figure(args.data_dir, args.record, out=args.out))


if __name__ == "__main__":
    main()
