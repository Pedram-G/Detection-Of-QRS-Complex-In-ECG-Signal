# Changelog

## 1.2.0

- QT Database second-dataset evaluation (`qrs-qt`): 99.92% sensitivity
  on manually annotated beats.
- DC-offset removal before filtering (QT records carry ~5 mV offset);
  MIT-BIH headline results unchanged.
- Parameter sensitivity analysis (`qrs-sensitivity`) and
  `DetectorParams` for experimentation; 1985 defaults kept.
- Streaming detector with bounded latency and memory.
- Interactive Gradio demo (`app.py`).
