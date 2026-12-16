"""Fixed-alternative Gaussian detectors for independent observations."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import exp, expm1, fsum, inf, isfinite, log, log1p
from sys import float_info


@dataclass(frozen=True)
class DetectionResult:
    """First 1-based alarm position (or None), and log scores for all inputs."""

    alarm: int | None
    log_scores: tuple[float, ...]


def _finite(value: float, name: str) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _positive(value: float, name: str) -> None:
    _finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _as_float(value: Fraction) -> float:
    """Round an exact fallback result; let the scanner reject range overflow."""
    try:
        return float(value)
    except OverflowError:
        return inf if value > 0 else -inf


def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def _scan(
    observations: Iterable[float], threshold: float, log_lr: Callable[[float], float]
) -> DetectionResult:
    _positive(threshold, "threshold")
    log_threshold = log(threshold)
    log_score = float("-inf")  # R_0 = 0.
    alarm = None
    scores = []
    for t, x in enumerate(observations, start=1):
        _finite(x, f"observation {t}")
        # log(1 + exp(s)), computed without ever exponentiating a positive s.
        log_score = max(0.0, log_score) + log1p(exp(-abs(log_score))) + log_lr(x)
        if not isfinite(log_score):
            raise ValueError(
                f"log score out of floating-point range at observation {t}"
            )
        scores.append(log_score)
        if alarm is None and log_score >= log_threshold:
            alarm = t
    return DetectionResult(alarm, tuple(scores))


def detect_mean_shift(
    observations: Iterable[float],
    *,
    mean: float,
    sd: float,
    shift: float,
    threshold: float,
) -> DetectionResult:
    """Monitor N(mean, sd²) against N(mean + shift, sd²), for signed nonzero shift."""
    _finite(mean, "mean")
    _positive(sd, "sd")
    _finite(shift, "shift")
    if shift == 0:
        raise ValueError("shift must be nonzero")
    half_shift = shift / 2
    delta = shift / sd

    def exact_lr(x: float) -> float:
        # Compute on exact representations of the binary64 inputs, not decimals.
        d = _fraction(shift)
        residual = _fraction(x) - _fraction(mean) - d / 2
        return _as_float(d * residual / _fraction(sd) ** 2)

    def log_lr(x: float) -> float:
        if not isfinite(delta) or min(abs(delta), abs(half_shift)) < float_info.min:
            return exact_lr(x)
        try:
            # Sum the midpoint residual *before* standardizing, preserving small
            # offsets even when x, mean and half_shift have very different scales.
            residual = fsum((x, -mean, -half_shift))
        except OverflowError:
            return exact_lr(x)
        if not residual:
            return 0.0
        scaled = residual / sd
        if not isfinite(scaled) or abs(scaled) < float_info.min:
            return exact_lr(x)
        return delta * scaled

    return _scan(observations, threshold, log_lr)


def detect_variance_shift(
    observations: Iterable[float],
    *,
    mean: float,
    sd: float,
    sd_ratio: float,
    threshold: float,
) -> DetectionResult:
    """Monitor N(mean, sd²) against N(mean, (sd * sd_ratio)²), for sd_ratio != 1."""
    _finite(mean, "mean")
    _positive(sd, "sd")
    _positive(sd_ratio, "sd_ratio")
    if sd_ratio == 1:
        raise ValueError("sd_ratio must differ from 1")
    log_ratio = log(sd_ratio)
    try:
        coefficient = -0.5 * expm1(-2 * log_ratio)
    except OverflowError:
        coefficient = None

    def log_lr(x: float) -> float:
        z = (x - mean) / sd
        if coefficient is not None and isfinite(z):
            return (coefficient * z) * z - log_ratio
        # A very small ratio can overflow its coefficient even when the
        # resulting likelihood is finite. Evaluate the quadratic term exactly.
        exact_z = (_fraction(x) - _fraction(mean)) / _fraction(sd)
        exact_ratio = _fraction(sd_ratio)
        quadratic = exact_z**2 * (1 - 1 / exact_ratio**2) / 2
        return _as_float(quadratic) - log_ratio

    return _scan(observations, threshold, log_lr)
