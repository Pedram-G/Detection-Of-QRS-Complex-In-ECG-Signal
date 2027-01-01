# Detector card — Pan–Tompkins QRS detector (Python rebuild)

## What this is

A from-scratch Python re-implementation of the Pan–Tompkins QRS
detector (Pan & Tompkins, 1985), following the method described in the
author's bachelor's report (`docs/qrs-detection-report.pdf`, Persian,
2021). Single-lead, classical signal processing: integer-coefficient
band-pass filter, derivative, squaring, moving-window integration and
dual adaptive thresholds with search-back, refractory blanking and
T-wave discrimination. Input is resampled to 200 Hz, as in the
original implementation.

## Intended use

- Research, teaching and portfolio demonstration of classical ECG
  signal processing.
- A reproducible baseline for comparing newer QRS detectors under an
  ANSI/AAMI EC57 protocol.
- Downstream RR-interval / heart-rate-variability prototyping on
  clean, MLII-like single-lead recordings (see `qrs-hrv` demo).

## Not intended for

- **Clinical or diagnostic use. This is not a medical device.**
- Pacemaker-spike detection, arrhythmia classification, or any
  decision about a patient.
- Leads with strongly biphasic or predominantly negative QRS
  morphologies without re-validation (see lead dependence below).

## Evaluation protocol

MIT-BIH Arrhythmia Database (PhysioNet mitdb 1.0.0), first channel of
each record (usually MLII), detections matched to reference beat
annotations within ±150 ms, sensitivity (Se) and positive
predictivity (+P) per ANSI/AAMI EC57. Reported for all 48 records
and for the 44-record AAMI set excluding paced records
102/104/107/217. The dataset is downloaded by script with SHA-256
verification and is never committed. Reproduce with
`pip install -e ".[eval]"`, `qrs-download`, `qrs-evaluate`,
`qrs-compare`, `qrs-benchmark`, `qrs-hrv`.

## Headline performance (v1.2.0)

| Configuration | Se (48) | +P (48) | Se (AAMI 44) | +P (AAMI 44) |
|---|---|---|---|---|
| This detector, channel 1 | 98.97% | 99.45% | 98.91% | 99.42% |
| WFDB XQRS, channel 1 | 99.19% | 99.30% | 99.13% | 99.26% |
| This detector, channel 2 | 89.29% | 93.91% | 90.93% | 96.36% |

Second dataset (QT Database, 105 records): sensitivity 99.92% on
3,623 manually annotated selected beats; 99.82% / 98.97% against the
automatic all-beat annotations. Parameter sensitivity and the
streaming detector are documented in the README.

Total failure rate (FP+FN)/beats: this detector 1.58%, XQRS 1.52%,
Pan & Tompkins (1985) 0.675% on their beat count and setup — see the
README for why these are reference points, not a like-for-like race.
Per-record and per-beat-type results are in `results/`.

## Known failure modes

- **Hard records:** 203 (Se 88.02%, variable ventricular
  morphologies), 228 (89.92%, abrupt amplitude drops), 222 (94.64%),
  108 (+P 90.40%, tall peaked P waves), 207 (+P 88.05%, ventricular
  flutter/tachycardia). Errors concentrate in a few records; eight
  records are detected perfectly.
- **Beat types missed most:** aberrated atrial premature beats
  (75 of 150), ventricular ectopics (198 of 7,130, 2.78%) and normal
  beats inside the hard records (801 of 1,129 FN). Bundle-branch-block
  beats are almost never missed (L: 6 of 8,075; R: 0 of 7,259).
  Full table: `results/fn_by_beat_type.csv`.
- **Lead dependence:** on the second channel (usually V1/V2/V4/V5)
  sensitivity falls to 89.29%, driven by a few V1 records with
  biphasic QRS complexes (e.g. 221: Se 23.0%). The detector assumes
  an MLII-like lead with a dominant R wave.
- **Learning phase:** thresholds initialise from the first 2 s, so
  the first beats use learning-phase estimates.
- **Documented deviation:** thresholds are halved after unexpectedly
  long RR intervals only; halving after short intervals let P/T-wave
  false positives cascade (record 108).

## Runtime

Median 1,441 ms per 30-minute record (≈1,250× real time, single CPU
core, signal I/O excluded, resampling included); WFDB XQRS median
118 ms (≈15,300×) under the same method. Details:
`results/runtime_benchmark.json`.

## Data and licence

Code: MIT. MIT-BIH data: PhysioNet, under its own licence, never
committed. The bachelor's report in `docs/` is the author's own work.
