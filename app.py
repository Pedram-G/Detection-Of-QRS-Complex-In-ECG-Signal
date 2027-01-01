"""Interactive QRS demo (Gradio, local only).

Upload a single-lead ECG as CSV/TXT (one sample per row, first column
used) or use the built-in synthetic example, set the sampling rate,
and see detected R peaks, heart rate and RR statistics.

Run: pip install -e ".[demo]" && python app.py
"""

from __future__ import annotations

import numpy as np

from qrs_detection import detect_qrs
from qrs_detection.streaming import StreamingDetector


def synthetic_ecg(fs: int = 360, seconds: int = 20, bpm: float = 72) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(fs * seconds) / fs
    signal = 0.1 * np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.02, len(t))
    for beat in np.arange(1.0, seconds - 1, 60.0 / bpm):
        signal += np.exp(-0.5 * ((t - beat) / 0.012) ** 2)
        signal += 0.25 * np.exp(-0.5 * ((t - beat - 0.32) / 0.045) ** 2)
    return signal


def analyse(signal: np.ndarray, fs: float) -> tuple[object, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    peaks = detect_qrs(signal, fs).r_peaks
    # Same signal through the streaming detector, 1 s chunks.
    streamer = StreamingDetector(fs)
    streamed = [
        streamer.push(signal[i : i + int(fs)]) for i in range(0, len(signal), int(fs))
    ]
    streamed.append(streamer.flush())
    n_streamed = sum(len(s) for s in streamed)
    rr_ms = np.diff(peaks) / fs * 1000
    rr_ms = rr_ms[(rr_ms >= 300) & (rr_ms <= 2000)]
    fig, ax = plt.subplots(figsize=(10, 3))
    t = np.arange(len(signal)) / fs
    ax.plot(t, signal, lw=0.7)
    ax.plot(peaks / fs, signal[peaks], "ro", ms=4, label="R peaks")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude")
    ax.legend(loc="upper right")
    fig.tight_layout()
    if len(rr_ms):
        text = (
            f"{len(peaks)} beats detected ({n_streamed} via streaming) | "
            f"mean HR {60000 / rr_ms.mean():.1f} bpm | "
            f"SDNN {rr_ms.std(ddof=1):.1f} ms | "
            f"RMSSD {np.sqrt(np.mean(np.diff(rr_ms) ** 2)):.1f} ms"
        )
    else:
        text = f"{len(peaks)} beats detected; not enough RR intervals for HRV."
    return fig, text


def run(upload, fs, use_example):
    if use_example or upload is None:
        return analyse(synthetic_ecg(int(fs)), float(fs))
    data = np.loadtxt(upload, delimiter=",", ndmin=2)
    return analyse(data[:, 0], float(fs))


def main() -> None:
    import gradio as gr

    demo = gr.Interface(
        fn=run,
        inputs=[
            gr.File(label="ECG CSV/TXT (optional)"),
            gr.Number(value=360, label="Sampling rate (Hz)"),
            gr.Checkbox(value=True, label="Use synthetic example"),
        ],
        outputs=[
            gr.Plot(label="ECG with detected R peaks"),
            gr.Textbox(label="Summary"),
        ],
        title="Pan-Tompkins QRS detector",
        description="Classical single-lead QRS detection. Research/teaching demo, "
        "not a medical device.",
    )
    demo.launch()


if __name__ == "__main__":
    main()
