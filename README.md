# QRS Detection in ECG Signals — Pan–Tompkins Rebuilt in Python

[![CI](https://github.com/Pedram-G/Detection-Of-QRS-Complex-In-ECG-Signal/actions/workflows/ci.yml/badge.svg)](https://github.com/Pedram-G/Detection-Of-QRS-Complex-In-ECG-Signal/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A from-scratch Python re-implementation of the classic Pan–Tompkins QRS
detector, evaluated beat-by-beat on the full MIT-BIH Arrhythmia Database.

This project began as my bachelor's project report,
[«تشخیص کمپلکس QRS در سیگنال ECG»](docs/qrs-detection-report.pdf)
(*Detection of the QRS complex in the ECG signal*, Islamic Azad University,
Tehran East Branch, Tir 1400 / 2021, supervisor: Dr Ahmadreza Eskandari).
The report described the algorithm and a MATLAB-style implementation but
never quantified its own detector. This repository rebuilds the same method
in Python and adds the missing evaluation: sensitivity and positive
predictivity per ANSI/AAMI EC57 on all 48 MIT-BIH records.

## Results (MIT-BIH, first channel, ±150 ms matching)

| Evaluation set | Beats | Sensitivity | Positive predictivity | FP | FN |
|---|---|---|---|---|---|
| All 48 records | 109,494 | **98.97%** | **99.45%** | 598 | 1,129 |
| AAMI 44 records (excl. paced 102/104/107/217) | 100,733 | **98.91%** | **99.42%** | 586 | 1,093 |

Gross (pooled) figures; per-record results, gross and average statistics are
in [`results/mitbih_results.csv`](results/mitbih_results.csv) and
[`results/mitbih_results.json`](results/mitbih_results.json).
Average (per-record mean) sensitivity / positive predictivity are
99.00% / 99.40% over 48 records and 98.95% / 99.36% over the AAMI 44.
Eight records are detected perfectly (no FP, no FN) and 20 records reach
sensitivity >= 99.9%; errors concentrate in a few hard records (below).

For context, Pan & Tompkins (1985) reported a 0.675% total detection failure
(507 FP + 277 FN over 116,137 beats) on the same database. This rebuild's total failure rate is 1.58% (598 FP + 1,129 FN over
109,494 beat annotations) - worse than the 1985 result, and reported as
measured. The beat count also differs (the paper's 116,137 vs 109,494
beat annotations in the current PhysioNet release), and the setups differ
in channel choice, resampling 360->200 Hz, and decision-logic details, so
the numbers are a reference point rather than a like-for-like race. The
same records are hard in both: 108 and 222 were the paper's worst, and
they remain among the worst here.

![Pan-Tompkins pipeline stages on MIT-BIH record 100](results/pipeline_stages.png)

## Error analysis

Errors are concentrated, not uniform. The five hardest records account for
most failures, for the classic Pan-Tompkins reasons:

| Record | Se | +P | FP | FN | Dominant failure mode |
|---|---|---|---|---|---|
| 203 | 88.02% | 99.47% | 14 | 357 | Wide, variable ventricular morphologies; amplitude swings leave normal beats below the adapted thresholds |
| 228 | 89.92% | 99.35% | 12 | 207 | Abrupt amplitude drops (integrated peaks fall ~10x); thresholds re-adapt over several beats |
| 222 | 94.64% | 98.82% | 28 | 133 | Unusual QRS-like morphologies (also a hard record in the 1985 paper) |
| 108 | 95.12% | 90.40% | 178 | 86 | Tall, peaked P waves detected as QRS, then refractory blanking hides true beats (the paper's worst record, 12.54% failure) |
| 207 | 99.41% | 88.05% | 251 | 11 | Ventricular flutter/tachycardia episodes with QRS-like waves but few annotated beats |

By beat type, missed beats are mostly normal beats in the hard records
above (801 of 1,129 FN) and ventricular ectopics (198 FN, 2.78% of all V
beats); aberrated atrial premature beats are missed half the time
(75 of 150), consistent with early, aberrantly conducted beats falling in
the T-wave/refractory logic. Bundle-branch-block beats are almost never
missed (L: 6 of 8,075; R: 0 of 7,259).

## Method

Faithful to Pan & Tompkins (1985) and to the implementation described in
chapter 5 of the report:

1. **Resampling** — the integer-coefficient filters were designed for
   200 samples/s, so the signal is resampled to 200 Hz first (MIT-BIH is
   360 Hz), exactly as the original implementation did.
2. **Band-pass filter (≈5–15 Hz)** — cascade of the integer low-pass
   (`y(n)=2y(n-1)-y(n-2)+x(n)-2x(n-6)+x(n-12)`, cut-off ≈11 Hz, gain 36)
   and high-pass (all-pass minus 32-sample average,
   `H(z)=(-1+32z⁻¹⁶-32z⁻¹⁷+z⁻³²)/(1-z⁻¹)`, cut-off ≈5 Hz, gain 32).
3. **Derivative** — five-point differentiator for slope information.
4. **Squaring** — emphasises QRS slopes, makes all values positive.
5. **Moving-window integration** — 150 ms window (30 samples at 200 Hz).
6. **Adaptive dual thresholds** — signal/noise peak estimates on both the
   integrated waveform (SPKI/NPKI → thresholds I1/I2) and the band-pass
   signal (SPKF/NPKF → F1/F2), updated with 0.125/0.875 weights (0.25/0.75
   for search-back detections).
7. **Decision rules** — search-back at 166% of the average RR interval,
   two RR averages with 92%/116% regularity limits (thresholds halved while
   the rhythm is irregular), 200 ms refractory blanking, and T-wave
   discrimination by slope for candidates 200–360 ms after a QRS.
8. **Learning phases** — 2 s threshold initialisation, then RR-interval
   initialisation over the first beats. Detected peaks are refined against
   the raw signal to locate the true R index.

Deliberate choices, documented rather than hidden:

- **Channel:** first channel of each record (usually MLII), single-lead
  detection like the original algorithm.
- **Matching:** ±150 ms tolerance per ANSI/AAMI EC57; reference beats are
  all WFDB beat annotations.
- **Threshold halving:** thresholds are halved after an unexpectedly long
  RR interval (>116% of the average, a possibly missed beat), not after
  short intervals; halving after short intervals let P/T-wave false
  positives cascade in records such as 108.
- **Paced records:** reported both ways — all 48 records for comparability
  with the 1985 paper, and the 44-record AAMI set excluding paced records
  102, 104, 107, 217.

## Usage

```bash
pip install -e .
qrs-download            # MIT-BIH -> data/mitdb (SHA-256 verified, gitignored)
qrs-evaluate            # per-record + overall Se/+P -> results/
qrs-figure              # pipeline-stage figure -> results/pipeline_stages.png
```

```python
from qrs_detection import detect_qrs

result = detect_qrs(signal, fs=360)  # any sampling rate; resampled to 200 Hz
r_peaks = result.r_peaks  # R-peak indices at the input rate
```

## Repository layout

```
src/qrs_detection/
  filters.py    integer-coefficient Pan-Tompkins filter stages
  detector.py   adaptive dual-threshold decision logic
  data.py       MIT-BIH download with SHA-256 verification
  evaluate.py   ANSI/AAMI sensitivity / positive predictivity evaluation
  plotting.py   pipeline-stage figure
tests/          synthetic-ECG and filter tests (no dataset needed)
results/        MIT-BIH results (CSV/JSON) and pipeline figure
docs/           original bachelor's report (Persian, 2021)
```

## Limitations

- Classical single-lead detector: performance drops on records with
  unusual QRS morphologies, tall P/T waves, pacemaker spikes and heavy
  noise (see the error analysis above) — the same failure modes the
  original paper reported.
- Database performance is a comparison baseline, not clinical validation;
  the detector is not a medical device.
- Thresholds are initialised from the first 2 s of each record, so the
  first beats are detected with learning-phase estimates.

## References

1. Pan, J. & Tompkins, W. J. "A Real-Time QRS Detection Algorithm."
   *IEEE Transactions on Biomedical Engineering* BME-32(3), 230–236, 1985.
   [doi:10.1109/TBME.1985.325532](https://doi.org/10.1109/TBME.1985.325532)
2. Moody, G. B. & Mark, R. G. "The impact of the MIT-BIH Arrhythmia
   Database." *IEEE Engineering in Medicine and Biology Magazine* 20(3),
   45–50, 2001. Database: [PhysioNet mitdb 1.0.0](https://physionet.org/content/mitdb/1.0.0/)
3. ANSI/AAMI EC57: Testing and reporting performance results of cardiac
   rhythm and ST-segment measurement algorithms.
4. Ghiasvand, P. «تشخیص کمپلکس QRS در سیگنال ECG» (bachelor's project
   report, Islamic Azad University, Tehran East Branch, 2021) —
   [`docs/qrs-detection-report.pdf`](docs/qrs-detection-report.pdf).

## Licence

MIT — see [LICENSE](LICENSE). The MIT-BIH database is downloaded from
PhysioNet under its own licence and is never committed to this repository.
