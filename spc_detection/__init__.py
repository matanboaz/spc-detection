"""Two Gaussian change detectors based on the Shiryaev-Roberts statistic."""

from .auto import AutoResult, DirectionalAlarms, detect_auto
from .detectors import DetectionResult, detect_mean_shift, detect_variance_shift

__all__ = [
    "AutoResult",
    "DetectionResult",
    "DirectionalAlarms",
    "detect_auto",
    "detect_mean_shift",
    "detect_variance_shift",
]
