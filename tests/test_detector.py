import numpy as np
import pytest

from qrs_detection import detect_qrs
from qrs_detection.evaluate import match_detections
from qrs_detection.filters import (
    bandpass,
    derivative,
    moving_window_integration,
    pan_tompkins_stages,
)


def synthetic_ecg(fs=360, seconds=30, bpm=72, seed=42):
    """ECG-like signal: narrow R spikes, smaller T waves, wander and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(fs * seconds) / fs
    signal = 0.1 * np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.02, len(t))
    rr = 60.0 / bpm
    beats = np.arange(1.0, seconds - 1, rr)
    for beat in beats:
        signal += 1.0 * np.exp(-0.5 * ((t - beat) / 0.012) ** 2)  # R wave
        signal += 0.25 * np.exp(-0.5 * ((t - beat - 0.32) / 0.045) ** 2)  # T wave
        signal -= 0.15 * np.exp(-0.5 * ((t - beat + 0.03) / 0.008) ** 2)  # Q dip
    return signal, np.round(beats * fs).astype(int)


def test_bandpass_attenuates_baseline_and_mains():
    fs = 200
    t = np.arange(fs * 10) / fs
    wander = np.sin(2 * np.pi * 0.5 * t)
    mains = np.sin(2 * np.pi * 60 * t)
    qrs_band = np.sin(2 * np.pi * 10 * t)
    # Integer filters have large passband gain (36 x 32); compare relative
    # attenuation against the 10 Hz passband response.
    passband = np.std(bandpass(qrs_band)[fs:])
    assert np.std(bandpass(wander)[fs:]) < 0.05 * passband
    assert np.std(bandpass(mains)[fs:]) < 0.05 * passband


def test_derivative_of_ramp_is_constant():
    ramp = np.arange(100, dtype=float)
    assert np.allclose(derivative(ramp)[10:], 1.25)  # paper's gain


def test_moving_window_integration_window():
    x = np.zeros(100)
    x[50] = 30.0
    integrated = moving_window_integration(x, window=30)
    assert integrated[50] == pytest.approx(1.0)
    assert integrated[79] == pytest.approx(1.0)
    assert integrated[80] == pytest.approx(0.0)


def test_stages_shapes():
    stages = pan_tompkins_stages(np.random.default_rng(0).normal(size=1000))
    assert set(stages) == {"bandpass", "derivative", "squared", "integrated"}
    assert all(len(v) == 1000 for v in stages.values())
    assert np.all(stages["squared"] >= 0)


def test_detects_synthetic_beats_at_360hz():
    signal, reference = synthetic_ecg(fs=360)
    result = detect_qrs(signal, fs=360)
    tp, fp, fn = match_detections(reference, result.r_peaks, tolerance=54)
    assert fn == 0
    assert fp == 0
    assert tp == len(reference)


def test_detects_synthetic_beats_at_200hz():
    signal, reference = synthetic_ecg(fs=200)
    result = detect_qrs(signal, fs=200)
    tp, fp, fn = match_detections(reference, result.r_peaks, tolerance=30)
    assert (fp, fn) == (0, 0)
    assert tp == len(reference)


def test_t_wave_not_detected_as_qrs():
    signal, reference = synthetic_ecg(fs=360, bpm=60)
    result = detect_qrs(signal, fs=360)
    assert len(result.r_peaks) == len(reference)


def test_match_detections_counts():
    reference = np.array([100, 200, 300])
    detected = np.array([105, 260, 300, 400])
    tp, fp, fn = match_detections(reference, detected, tolerance=54)
    assert (tp, fp, fn) == (2, 2, 1)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        detect_qrs(np.array([]), fs=360)
    with pytest.raises(ValueError):
        detect_qrs(np.zeros((2, 100)), fs=360)


def test_matched_reference_mask_and_fn_by_beat_type():
    from collections import Counter

    from qrs_detection.evaluate import fn_by_beat_type_table, matched_reference_mask

    reference = np.array([100, 200, 300, 400])
    detected = np.array([102, 305])
    mask = matched_reference_mask(reference, detected, tolerance=10)
    assert mask.tolist() == [True, False, True, False]
    rows = fn_by_beat_type_table(Counter({"N": 1, "V": 1}), Counter({"N": 3, "V": 1}))
    assert rows[0]["symbol"] == "N"  # ties broken by symbol
    assert {r["symbol"]: r["miss_rate"] for r in rows} == {"N": 1 / 3, "V": 1.0}


def test_hrv_measures_on_regular_rhythm():
    from qrs_detection.hrv import hrv_measures, rr_intervals_ms

    peaks = np.arange(0, 360 * 60, 360)  # 60 bpm at 360 Hz
    rr = rr_intervals_ms(peaks, fs=360)
    measures = hrv_measures(rr)
    assert measures["mean_hr_bpm"] == pytest.approx(60.0)
    assert measures["sdnn_ms"] == pytest.approx(0.0)
    assert measures["rmssd_ms"] == pytest.approx(0.0)


def test_streaming_matches_batch():
    from qrs_detection.streaming import StreamingDetector

    signal, reference = synthetic_ecg(fs=360, seconds=60)
    streamer = StreamingDetector(fs=360)
    emitted = [streamer.push(signal[i : i + 360]) for i in range(0, len(signal), 360)]
    emitted.append(streamer.flush())
    peaks = np.concatenate(emitted)
    tp, fp, fn = match_detections(reference, peaks, tolerance=54)
    assert (fp, fn) == (0, 0)
    assert tp == len(reference)


def test_detector_params_change_behaviour():
    from qrs_detection.detector import DetectorParams

    signal, reference = synthetic_ecg(fs=360)
    default = detect_qrs(signal, fs=360)
    explicit = detect_qrs(signal, fs=360, params=DetectorParams())
    assert np.array_equal(default.r_peaks, explicit.r_peaks)
    # A very long refractory period must suppress real beats.
    blind = detect_qrs(signal, fs=360, params=DetectorParams(refractory_ms=900))
    assert len(blind.r_peaks) < len(reference)


def test_dc_offset_does_not_break_detection():
    signal, reference = synthetic_ecg(fs=360)
    result = detect_qrs(signal + 5.0, fs=360)
    tp, fp, fn = match_detections(reference, result.r_peaks, tolerance=54)
    assert (fp, fn) == (0, 0)
