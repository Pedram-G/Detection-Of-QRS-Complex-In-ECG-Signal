"""Pan-Tompkins filter stages, implemented from the 1985 paper.

All filters assume the original design sampling rate of 200 samples/s.
Signals sampled at other rates are resampled to 200 Hz by the detector,
exactly as in the original MATLAB implementation described in the
accompanying bachelor's report (``docs/qrs-detection-report.pdf``).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

DESIGN_FS = 200  # samples/s, the rate the integer filters were designed for
MWI_WINDOW = 30  # samples = 150 ms at 200 Hz, roughly the widest QRS

# Group delays (samples at 200 Hz) of each stage, used to map a peak in the
# integrated waveform back to the R wave in the raw signal.
LOWPASS_DELAY = 6
HIGHPASS_DELAY = 16
DERIVATIVE_DELAY = 2
BANDPASS_DELAY = LOWPASS_DELAY + HIGHPASS_DELAY


def lowpass(x: np.ndarray) -> np.ndarray:
    """Integer-coefficient low-pass, cut-off ~11 Hz, gain 36, delay 6.

    y(n) = 2y(n-1) - y(n-2) + x(n) - 2x(n-6) + x(n-12)
    """
    x = np.asarray(x, dtype=float)
    b = np.zeros(13)
    b[0], b[6], b[12] = 1.0, -2.0, 1.0
    return lfilter(b, [1.0, -2.0, 1.0], x)


def highpass(x: np.ndarray) -> np.ndarray:
    """Integer-coefficient high-pass, cut-off ~5 Hz, gain 32, delay 16.

    All-pass (16-sample delay) minus a 32-sample moving average:
    H(z) = (-1 + 32z^-16 - 32z^-17 + z^-32) / (1 - z^-1), i.e.
    y(n) = y(n-1) - x(n) + 32x(n-16) - 32x(n-17) + x(n-32).
    """
    x = np.asarray(x, dtype=float)
    b = np.zeros(33)
    b[0], b[16], b[17], b[32] = -1.0, 32.0, -32.0, 1.0
    return lfilter(b, [1.0, -1.0], x)


def bandpass(x: np.ndarray) -> np.ndarray:
    """Cascade of low-pass and high-pass: passband roughly 5-15 Hz."""
    return highpass(lowpass(x))


def derivative(x: np.ndarray) -> np.ndarray:
    """Five-point derivative, near-ideal differentiator DC-30 Hz, delay 2.

    y(n) = [2x(n) + x(n-1) - x(n-3) - 2x(n-4)] / 8
    """
    x = np.asarray(x, dtype=float)
    xp = np.pad(x, (4, 0))
    return (2 * xp[4:] + xp[3:-1] - xp[1:-3] - 2 * xp[:-4]) / 8.0


def moving_window_integration(x: np.ndarray, window: int = MWI_WINDOW) -> np.ndarray:
    """Causal moving average over ``window`` samples (150 ms by default)."""
    x = np.asarray(x, dtype=float)
    csum = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(len(x))
    lo = np.maximum(0, idx - window + 1)
    return (csum[idx + 1] - csum[lo]) / window


def pan_tompkins_stages(
    x: np.ndarray, integration_window: int = MWI_WINDOW
) -> dict[str, np.ndarray]:
    """Run the linear/non-linear stages; returns every intermediate signal."""
    bp = bandpass(x)
    deriv = derivative(bp)
    squared = deriv**2
    integrated = moving_window_integration(squared, window=integration_window)
    return {
        "bandpass": bp,
        "derivative": deriv,
        "squared": squared,
        "integrated": integrated,
    }
