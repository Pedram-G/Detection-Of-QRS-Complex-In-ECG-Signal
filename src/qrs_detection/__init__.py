"""Pan-Tompkins QRS detection in Python, evaluated on MIT-BIH."""

from .detector import DetectionResult, detect_qrs

__version__ = "1.0.0"
__all__ = ["DetectionResult", "detect_qrs", "__version__"]
