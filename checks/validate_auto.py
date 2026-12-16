"""Reproduce the optional auto mode's independent null check from a source tree."""

from bisect import bisect_right
from math import exp, sqrt
from random import Random
from statistics import NormalDist, mean, stdev

from spc_detection import detect_auto

BASELINE, HORIZON = 40, 50
TRIALS, CHECKS = 999, 10_000
CALIBRATION_SEED, CHECK_SEED = 1, 880234
NULL = NormalDist()
ALTERNATIVES = (
    NormalDist(1, 1),
    NormalDist(-1, 1),
    NormalDist(0, 1.5),
    NormalDist(0, 2 / 3),
)


def independent_maximum(values: list[float]) -> float:
    # Ordinary normal densities and raw scores; independent of the package's
    # standardization and log formulas. Used only on unchanged Gaussian streams.
    prefix = values[:BASELINE]
    center, scale = mean(prefix), stdev(prefix)
    scores = [0.0] * len(ALTERNATIVES)
    maximum = 0.0
    for value in values[BASELINE:]:
        z = (value - center) / scale
        null_density = NULL.pdf(z)
        for i, alternative in enumerate(ALTERNATIVES):
            scores[i] = (1 + scores[i]) * (alternative.pdf(z) / null_density)
            maximum = max(maximum, scores[i])
    return maximum


def main() -> None:
    fit_rng = Random(403)
    dummy = [fit_rng.gauss(0, 1) for _ in range(BASELINE + HORIZON)]
    calibration = detect_auto(
        dummy, baseline_size=BASELINE, trials=TRIALS, seed=CALIBRATION_SEED
    )
    cutoff = exp(calibration.log_cutoff)
    rng = Random(CHECK_SEED)
    maxima = sorted(
        independent_maximum([rng.gauss(7, 3) for _ in range(BASELINE + HORIZON)])
        for _ in range(CHECKS)
    )
    alarms = CHECKS - bisect_right(maxima, cutoff)
    p = alarms / CHECKS
    z = 1.959963984540054
    center = (p + z * z / (2 * CHECKS)) / (1 + z * z / CHECKS)
    half_width = (
        z * sqrt(p * (1 - p) / CHECKS + z * z / (4 * CHECKS**2)) / (1 + z * z / CHECKS)
    )
    print(f"First {BASELINE} observations used for baseline; {HORIZON} monitored.")
    print(
        f"Joint target {calibration.alpha:.1%}; calibration seed {CALIBRATION_SEED}, {TRIALS} trials; check seed {CHECK_SEED}."
    )
    print(f"Calibration log cutoff: {calibration.log_cutoff:.8f}")
    print(
        f"Any false crossing: {alarms}/{CHECKS} ({p:.2%}); 95% Wilson interval {center - half_width:.2%} to {center + half_width:.2%}."
    )

    print(
        "Other calibration draws, against the same check streams (not independent comparisons):"
    )
    for seed in range(2, 6):
        other = detect_auto(dummy, baseline_size=BASELINE, trials=TRIALS, seed=seed)
        rate = (CHECKS - bisect_right(maxima, exp(other.log_cutoff))) / CHECKS
        print(f"  seed {seed}: {rate:.2%}")


if __name__ == "__main__":
    main()
