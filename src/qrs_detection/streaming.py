"""Streaming (chunked) QRS detection with bounded latency.

Samples are pushed in chunks of any size. Detection runs on a rolling
buffer; R peaks are emitted once they are older than ``latency_s`` so the
adaptive thresholds and search-back have seen enough context, and the
buffer is trimmed to a fixed context window so memory stays bounded.
``flush()`` emits the remaining peaks at end of stream.
"""

from __future__ import annotations

import numpy as np

from .detector import DetectorParams, detect_qrs


class StreamingDetector:
    """Push samples in, get newly confirmed R-peak indices out.

    Indices are absolute sample positions at the input sampling rate.
    """

    def __init__(
        self,
        fs: float,
        latency_s: float = 2.0,
        context_s: float = 10.0,
        params: DetectorParams | None = None,
    ) -> None:
        if latency_s < 0 or context_s <= latency_s:
            raise ValueError("need 0 <= latency_s < context_s")
        self.fs = float(fs)
        self.latency = int(round(latency_s * fs))
        self.context = int(round(context_s * fs))
        self.params = params
        self._buffer = np.empty(0)
        self._offset = 0  # absolute index of buffer[0]
        self._emitted_upto = 0  # peaks < this absolute index are emitted
        self._total = 0

    def _detect_buffer(self) -> np.ndarray:
        if len(self._buffer) < int(2.5 * self.fs):
            return np.empty(0, dtype=int)
        peaks = detect_qrs(self._buffer, self.fs, self.params).r_peaks
        return peaks + self._offset

    def push(self, chunk: np.ndarray) -> np.ndarray:
        """Add samples; return R peaks confirmed by this chunk."""
        chunk = np.asarray(chunk, dtype=float).ravel()
        self._buffer = np.concatenate([self._buffer, chunk])
        self._total += len(chunk)
        horizon = self._total - self.latency
        peaks = self._detect_buffer()
        new = peaks[(peaks >= self._emitted_upto) & (peaks < horizon)]
        self._emitted_upto = max(self._emitted_upto, horizon)
        # Trim to the context window behind the emission horizon.
        keep_from = max(self._offset, horizon - self.context)
        if keep_from > self._offset:
            self._buffer = self._buffer[keep_from - self._offset :]
            self._offset = keep_from
        return new

    def flush(self) -> np.ndarray:
        """Emit all remaining peaks; call once at end of stream."""
        peaks = self._detect_buffer()
        new = peaks[peaks >= self._emitted_upto]
        self._emitted_upto = self._total
        return new
