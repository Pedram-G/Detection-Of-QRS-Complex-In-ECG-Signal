"""Pan-Tompkins QRS detector: adaptive dual-threshold decision logic.

Faithful to Pan & Tompkins (1985) and to the implementation described in
chapter 5 of the accompanying bachelor's report:

* signal resampled to the 200 samples/s design rate,
* dual adaptive thresholds on the integrated waveform (SPKI/NPKI -> I1/I2)
  and on the band-pass-filtered signal (SPKF/NPKF -> F1/F2),
* search-back at 166% of the average RR interval using the lower thresholds,
* two RR averages with 92%/116% regularity limits; thresholds halved while
  the rhythm is irregular,
* 200 ms refractory blanking after each detected QRS,
* T-wave discrimination by slope for candidates 200-360 ms after a QRS,
* learning phase 1 (2 s threshold initialisation) and learning phase 2
  (RR-interval initialisation over the first beats).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.signal import find_peaks, resample_poly

from .filters import BANDPASS_DELAY, DESIGN_FS, pan_tompkins_stages

REFRACTORY = int(0.200 * DESIGN_FS)  # 200 ms blanking


@dataclass(frozen=True)
class DetectorParams:
    """Tunable decision parameters; defaults are the 1985 values."""

    threshold_factor: float = 0.25  # I1 = NPKI + factor * (SPKI - NPKI)
    refractory_ms: float = 200.0
    integration_ms: float = 150.0
    searchback_factor: float = 1.66

    @property
    def refractory_samples(self) -> int:
        return int(round(self.refractory_ms / 1000 * DESIGN_FS))

    @property
    def integration_samples(self) -> int:
        return max(1, int(round(self.integration_ms / 1000 * DESIGN_FS)))


T_WAVE_END = int(0.360 * DESIGN_FS)  # T-wave window ends 360 ms after QRS
LEARNING_SAMPLES = 2 * DESIGN_FS  # learning phase 1: first 2 s


@dataclass
class Candidate:
    index: int  # peak position in the integrated waveform (200 Hz)
    peak_i: float  # integrated-waveform peak value
    peak_f: float  # band-pass peak magnitude near the candidate
    slope: float  # maximum |derivative| near the candidate


@dataclass
class DetectionResult:
    r_peaks: np.ndarray  # R-peak indices in the original sampling rate
    r_peaks_200hz: np.ndarray  # R-peak indices at the 200 Hz design rate
    signal_200hz: np.ndarray  # resampled input signal
    stages: dict[str, np.ndarray]  # filter-stage waveforms at 200 Hz
    threshold_i1: np.ndarray  # adaptive threshold I1 over time (200 Hz)
    spki: np.ndarray = field(default_factory=lambda: np.empty(0))
    npki: np.ndarray = field(default_factory=lambda: np.empty(0))


class _DecisionLogic:
    """Stateful Pan-Tompkins decision algorithm over candidate peaks."""

    def __init__(
        self, stages: dict[str, np.ndarray], params: DetectorParams | None = None
    ) -> None:
        self.params = params or DetectorParams()
        integrated = stages["integrated"]
        bandpass = stages["bandpass"]
        learn_i = integrated[:LEARNING_SAMPLES]
        learn_f = np.abs(bandpass[:LEARNING_SAMPLES])
        # Learning phase 1: initial signal/noise peak estimates.
        self.spki = float(np.max(learn_i)) if len(learn_i) else 0.0
        self.npki = float(np.mean(learn_i)) if len(learn_i) else 0.0
        self.spkf = float(np.max(learn_f)) if len(learn_f) else 0.0
        self.npkf = float(np.mean(learn_f)) if len(learn_f) else 0.0
        self.qrs: list[Candidate] = []
        self.rejected: list[Candidate] = []  # peaks above I2, for search-back
        self.rr_recent: list[float] = []  # last 8 RR intervals (samples)
        self.rr_regular: list[float] = []  # last 8 RR inside 92-116% limits
        self.irregular = False
        self.history: list[tuple[int, float, float, float]] = []

    # -- thresholds -----------------------------------------------------
    @property
    def threshold_i1(self) -> float:
        value = self.npki + self.params.threshold_factor * (self.spki - self.npki)
        return 0.5 * value if self.irregular else value

    @property
    def threshold_i2(self) -> float:
        return 0.5 * self.threshold_i1

    @property
    def threshold_f1(self) -> float:
        value = self.npkf + self.params.threshold_factor * (self.spkf - self.npkf)
        return 0.5 * value if self.irregular else value

    @property
    def threshold_f2(self) -> float:
        return 0.5 * self.threshold_f1

    @property
    def rr_average(self) -> float | None:
        """Second RR average (regular intervals); falls back to the first."""
        if self.rr_regular:
            return float(np.mean(self.rr_regular))
        if self.rr_recent:
            return float(np.mean(self.rr_recent))
        return None

    # -- state updates --------------------------------------------------
    def _record(self, cand: Candidate) -> None:
        self.history.append((cand.index, self.threshold_i1, self.spki, self.npki))

    def _accept_qrs(self, cand: Candidate, searchback: bool = False) -> None:
        weight = 0.25 if searchback else 0.125
        self.spki = weight * cand.peak_i + (1 - weight) * self.spki
        self.spkf = weight * cand.peak_f + (1 - weight) * self.spkf
        if self.qrs:
            rr = float(cand.index - self.qrs[-1].index)
            avg = self.rr_average
            if avg is not None and len(self.rr_recent) >= 2:
                # Halve thresholds only after an unexpectedly long RR
                # (a possibly missed beat); short intervals must not
                # lower thresholds, or P/T-wave false positives cascade.
                regular = 0.92 * avg <= rr <= 1.16 * avg
                self.irregular = rr > 1.16 * avg
                if regular:
                    self.rr_regular = (self.rr_regular + [rr])[-8:]
            else:
                # Learning phase 2: seed both averages with the first beats.
                self.rr_regular = (self.rr_regular + [rr])[-8:]
            self.rr_recent = (self.rr_recent + [rr])[-8:]
        self.qrs.append(cand)
        self.rejected = [c for c in self.rejected if c.index > cand.index]
        self._record(cand)

    def _accept_noise(self, cand: Candidate) -> None:
        self.npki = 0.125 * cand.peak_i + 0.875 * self.npki
        self.npkf = 0.125 * cand.peak_f + 0.875 * self.npkf
        if cand.peak_i > self.threshold_i2:
            self.rejected.append(cand)
        self._record(cand)

    def _searchback(self, upto: int, include: Candidate | None = None) -> bool:
        """Accept the largest missed peak above the lower thresholds."""
        pool = [c for c in self.rejected if c.index < upto]
        if include is not None:
            pool.append(include)
        # Search-back uses the lower integrated threshold I2; requiring
        # F2 as well would block recovery after an amplitude drop, when
        # SPKF still reflects the earlier large beats.
        pool = [c for c in pool if c.peak_i > self.threshold_i2]
        if not pool or not self.qrs:
            return False
        best = max(pool, key=lambda c: c.peak_i)
        if best.index - self.qrs[-1].index < self.params.refractory_samples:
            return False
        self._accept_qrs(best, searchback=True)
        return True

    # -- main loop ------------------------------------------------------
    def process(self, candidates: list[Candidate]) -> list[Candidate]:
        for cand in candidates:
            # Search-back: no QRS within 166% of the average RR interval.
            # A strong current peak is a new QRS, not the missed one, so it
            # is excluded from the pool and processed normally afterwards;
            # a weak current peak may itself be the missed QRS.
            while self.qrs and (avg := self.rr_average) is not None:
                if (
                    cand.index - self.qrs[-1].index
                    <= self.params.searchback_factor * avg
                ):
                    break
                strong = (
                    cand.peak_i > self.threshold_i1 and cand.peak_f > self.threshold_f1
                )
                if not self._searchback(cand.index, include=None if strong else cand):
                    break
                if self.qrs[-1].index == cand.index:
                    break
            if self.qrs and self.qrs[-1].index == cand.index:
                continue  # current peak was accepted by search-back
            if self.qrs:
                dt = cand.index - self.qrs[-1].index
                if dt < self.params.refractory_samples:
                    continue  # refractory blanking: ignore entirely
                if dt <= T_WAVE_END and cand.slope < 0.5 * self.qrs[-1].slope:
                    self._accept_noise(cand)  # T wave, not a QRS
                    continue
            if cand.peak_i > self.threshold_i1 and cand.peak_f > self.threshold_f1:
                self._accept_qrs(cand)
            elif cand.peak_i > self.threshold_i2:
                self._accept_noise(cand)
            # Peaks below I2 are ignored: they carry no decision information.
        # Final search-back for a missed beat at the end of the record.
        avg = self.rr_average
        if self.qrs and avg is not None and self.rejected:
            last = self.rejected[-1].index
            if last - self.qrs[-1].index > 1.0 * avg:
                self._searchback(last + 1)
        return self.qrs


def _candidates(
    stages: dict[str, np.ndarray], params: DetectorParams | None = None
) -> list[Candidate]:
    params = params or DetectorParams()
    integrated = stages["integrated"]
    bandpass = stages["bandpass"]
    derivative = stages["derivative"]
    peaks, _ = find_peaks(integrated, distance=max(1, params.refractory_samples // 2))
    out = []
    for peak in peaks:
        # The integrated peak lags the R wave; search the preceding window
        # for the corresponding band-pass peak and maximum slope.
        lo = max(0, peak - 60)
        hi = max(lo + 1, peak - 5)
        out.append(
            Candidate(
                index=int(peak),
                peak_i=float(integrated[peak]),
                peak_f=float(np.max(np.abs(bandpass[lo:hi]))),
                slope=float(np.max(np.abs(derivative[lo:hi]))),
            )
        )
    return out


def _refine_r_peaks(
    signal: np.ndarray, stages: dict[str, np.ndarray], qrs: list[Candidate]
) -> np.ndarray:
    """Locate the true R index in the raw signal for each detection."""
    bandpass = stages["bandpass"]
    refined = []
    for cand in qrs:
        lo = max(0, cand.index - 60)
        hi = max(lo + 1, cand.index - 5)
        bp_peak = lo + int(np.argmax(np.abs(bandpass[lo:hi])))
        estimate = bp_peak - BANDPASS_DELAY
        lo = max(0, estimate - 15)
        hi = min(len(signal), estimate + 16)
        segment = signal[lo:hi]
        refined.append(lo + int(np.argmax(np.abs(segment - np.median(segment)))))
    return np.array(sorted(set(refined)), dtype=int)


def resample_to_design_rate(signal: np.ndarray, fs: float) -> np.ndarray:
    if fs == DESIGN_FS:
        return np.asarray(signal, dtype=float)
    ratio = Fraction(DESIGN_FS, int(round(fs))).limit_denominator(1000)
    return resample_poly(
        np.asarray(signal, dtype=float), ratio.numerator, ratio.denominator
    )


def detect_qrs(
    signal: np.ndarray, fs: float, params: DetectorParams | None = None
) -> DetectionResult:
    """Detect QRS complexes; returns R-peak indices at the input rate."""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("signal must be a non-empty 1-D array")
    signal_200 = resample_to_design_rate(signal, fs)
    # Remove DC offset: some databases (e.g. QT) carry a ~5 mV baseline,
    # whose filter start-up transient would poison threshold learning.
    signal_200 = signal_200 - np.median(signal_200)
    params = params or DetectorParams()
    stages = pan_tompkins_stages(signal_200, params.integration_samples)
    logic = _DecisionLogic(stages, params)
    qrs = logic.process(_candidates(stages, params))
    r_200 = _refine_r_peaks(signal_200, stages, qrs)
    r_orig = np.round(r_200 * (fs / DESIGN_FS)).astype(int)
    r_orig = np.clip(r_orig, 0, len(signal) - 1)

    threshold = np.full(len(signal_200), np.nan)
    spki = np.full(len(signal_200), np.nan)
    npki = np.full(len(signal_200), np.nan)
    for index, i1, spk, npk in logic.history:
        threshold[index] = i1
        spki[index] = spk
        npki[index] = npk
    for arr in (threshold, spki, npki):
        known = ~np.isnan(arr)
        if known.any():
            arr[: np.argmax(known)] = arr[np.argmax(known)]
            last = arr[np.argmax(known)]
            for i in range(len(arr)):
                if np.isnan(arr[i]):
                    arr[i] = last
                else:
                    last = arr[i]
    return DetectionResult(
        r_peaks=r_orig,
        r_peaks_200hz=r_200,
        signal_200hz=signal_200,
        stages=stages,
        threshold_i1=threshold,
        spki=spki,
        npki=npki,
    )
