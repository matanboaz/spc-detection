"""Joint finite-horizon screening for Gaussian mean and scale changes."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import isfinite
from random import Random
from secrets import randbits
from statistics import fmean, stdev

from .detectors import detect_mean_shift, detect_variance_shift

DEFAULT_ALPHA = 0.05
DEFAULT_TRIALS = 999
_MIN_BASELINE = 20
_MIN_TRIALS = 19
_MAX_TRIALS = 19_999
_MAX_WORK = 5_000_000
_MEAN_SHIFT = 1.0
_SD_RATIO = 1.5


@dataclass(frozen=True)
class DirectionalAlarms:
    """First indices on the original series, or None, for four model alternatives."""

    mean_increase: int | None
    mean_decrease: int | None
    variance_increase: int | None
    variance_decrease: int | None

    @property
    def first_alarm(self) -> int | None:
        alarms = (
            self.mean_increase,
            self.mean_decrease,
            self.variance_increase,
            self.variance_decrease,
        )
        return min((alarm for alarm in alarms if alarm is not None), default=None)


@dataclass(frozen=True)
class AutoResult:
    """Declared baseline, calibration record, and directional alarms for one scan."""

    baseline_size: int
    baseline_mean: float
    baseline_sd: float
    horizon: int
    alpha: float
    trials: int
    seed: int
    log_cutoff: float
    alarms: DirectionalAlarms

    @property
    def first_alarm(self) -> int | None:
        return self.alarms.first_alarm


def _fit_and_standardize(
    values: Sequence[float], baseline_size: int
) -> tuple[float, float, list[float]]:
    baseline = values[:baseline_size]
    try:
        center, scale = fmean(baseline), stdev(baseline)
    except OverflowError as exc:
        raise ValueError(
            "baseline numerical scale is too extreme; rescale the data"
        ) from exc
    if not isfinite(center) or not isfinite(scale) or scale <= 0:
        raise ValueError(
            "baseline must have finite, positive sample standard deviation"
        )
    standardized = [(value - center) / scale for value in values[baseline_size:]]
    if not all(map(isfinite, standardized)):
        raise ValueError(
            "some monitoring observations cannot be standardized; rescale the data"
        )
    return center, scale, standardized


def _directional_traces(values: Sequence[float]) -> tuple[tuple[float, ...], ...]:
    # The manual API returns the full trace. Its internal alarm at threshold 1
    # is ignored: auto uses a separately calibrated cutoff in log space.
    mean_traces = tuple(
        detect_mean_shift(values, mean=0, sd=1, shift=shift, threshold=1).log_scores
        for shift in (_MEAN_SHIFT, -_MEAN_SHIFT)
    )
    scale_traces = tuple(
        detect_variance_shift(
            values, mean=0, sd=1, sd_ratio=ratio, threshold=1
        ).log_scores
        for ratio in (_SD_RATIO, 1 / _SD_RATIO)
    )
    return mean_traces + scale_traces


def _calibration_cutoff(
    baseline_size: int, horizon: int, trials: int, tail_ranks: int, seed: int
) -> float:
    """Select one order statistic of null maxima over all directions and times."""
    rng = Random(seed)
    maxima = []
    for _ in range(trials):
        simulated = [rng.gauss(0, 1) for _ in range(baseline_size + horizon)]
        _, _, standardized = _fit_and_standardize(simulated, baseline_size)
        maxima.append(max(map(max, _directional_traces(standardized))))
    return sorted(maxima)[-tail_ranks]


def _first_crossing(trace: Sequence[float], cutoff: float, offset: int) -> int | None:
    # Strict crossing makes a tied Monte Carlo rank conservative.
    return next(
        (i for i, score in enumerate(trace, offset + 1) if score > cutoff), None
    )


def detect_auto(
    observations: Iterable[float],
    *,
    baseline_size: int,
    alpha: float = DEFAULT_ALPHA,
    trials: int = DEFAULT_TRIALS,
    seed: int | None = None,
) -> AutoResult:
    """Screen one series with a known stable prefix and a fixed monitoring horizon.

    Fits only the prefix. Calibrates for any of four directional crossings over
    the subsequent batch under the independent Gaussian null. Alarms describe
    the crossing scores, not unique causes or an estimate of change time.
    """
    if (
        not isinstance(baseline_size, int)
        or isinstance(baseline_size, bool)
        or baseline_size < _MIN_BASELINE
    ):
        raise ValueError(
            f"baseline_size must be an integer of at least {_MIN_BASELINE}"
        )
    if (
        not isinstance(trials, int)
        or isinstance(trials, bool)
        or not _MIN_TRIALS <= trials <= _MAX_TRIALS
    ):
        raise ValueError(
            f"trials must be an integer from {_MIN_TRIALS} to {_MAX_TRIALS}"
        )
    if not isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1, exclusive")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer or None")
    tail_ranks = int(Fraction(str(alpha)) * (trials + 1))
    if not tail_ranks:
        raise ValueError("too few trials for this alpha; need trials + 1 >= 1/alpha")
    max_horizon = (_MAX_WORK // trials - baseline_size) // 4
    if max_horizon < 1:
        raise ValueError("calibration is too large; reduce trials or baseline size")
    values = list(islice(observations, baseline_size + max_horizon + 1))
    horizon = len(values) - baseline_size
    if horizon < 1:
        raise ValueError("need at least one observation after the baseline")
    if horizon > max_horizon:
        raise ValueError(
            "calibration is too large; reduce trials or choose a shorter monitoring horizon"
        )
    for i, value in enumerate(values, 1):
        if not isfinite(value):
            raise ValueError(f"observation {i} must be finite")
    center, scale, standardized = _fit_and_standardize(values, baseline_size)
    traces = _directional_traces(standardized)
    if seed is None:
        seed = randbits(64)
    cutoff = _calibration_cutoff(baseline_size, horizon, trials, tail_ranks, seed)
    alarms = DirectionalAlarms(
        *(_first_crossing(trace, cutoff, baseline_size) for trace in traces)
    )
    return AutoResult(
        baseline_size, center, scale, horizon, alpha, trials, seed, cutoff, alarms
    )
