"""Pan-Tompkins QRS detection in Python, evaluated on MIT-BIH."""

from importlib.metadata import PackageNotFoundError, version

from .detector import DetectionResult, DetectorParams, detect_qrs
from .streaming import StreamingDetector

try:
    __version__ = version("qrs-detection-pan-tompkins")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "1.2.0"
__all__ = [
    "DetectionResult",
    "DetectorParams",
    "StreamingDetector",
    "detect_qrs",
    "__version__",
]
