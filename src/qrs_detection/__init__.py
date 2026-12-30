"""Pan-Tompkins QRS detection in Python, evaluated on MIT-BIH."""

from importlib.metadata import PackageNotFoundError, version

from .detector import DetectionResult, detect_qrs

try:
    __version__ = version("qrs-detection-pan-tompkins")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "1.1.0"
__all__ = ["DetectionResult", "detect_qrs", "__version__"]
