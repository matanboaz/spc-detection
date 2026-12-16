"""Compare two joint scores at the same synthetic finite-horizon target."""

from math import floor
from statistics import median

import numpy as np

from spc_detection.correlation import _fit, _trace, detect_correlation

BASELINE = 100
HORIZON = 80
CHANGE = BASELINE + 21  # 1-based
PAIR = (0, 1)
FRACTION = 0.5
RATE = 0.05
R0 = np.array([[1, 0.2, 0.30], [0.2, 1, -0.25], [0.30, -0.25, 1]])
R1 = R0.copy()
R1[0, 1] = R1[1, 0] = 0.7
L0, L1 = np.linalg.cholesky(R0), np.linalg.cholesky(R1)


def generate(noise, scenario):
    values = noise @ L0.T
    if scenario == "correlation only":
        values[CHANGE - 1 :] = noise[CHANGE - 1 :] @ L1.T
    elif scenario == "mean only":
        values[CHANGE - 1 :, 0] += 1.7
    elif scenario == "two marginal means":
        values[CHANGE - 1 :, :2] += 1.7
    elif scenario == "scale only":
        values[CHANGE - 1 :, 0] *= 1.8
    return values


def joint_scores(values):
    model = _fit(values[:BASELINE], PAIR, "increase", FRACTION)
    after = values[BASELINE:]
    trace = _trace(model, after)
    z = (after - model.mean) / model.sd
    residual_products = z[:, 0] * z[:, 1] - model.correlation[0, 1]
    # A Page one-sided CUSUM on the centered cross-product, whose population
    # mean is the correlation under fixed marginals. Drift is half the simulated
    # target pair's increase from 0.2 to 0.7, fixed before evaluating the checks.
    score = 0.0
    comparator = []
    for residual in residual_products:
        score = max(0.0, score + residual - 0.25)
        comparator.append(score)
    return trace, comparator


def first_crossings(traces, cutoff):
    return [
        next(
            (i for i, value in enumerate(trace, BASELINE + 1) if value > threshold),
            None,
        )
        for trace, threshold in zip(traces, cutoff, strict=True)
    ]


def cutoff_from_independent_null(seed, runs):
    rng = np.random.default_rng(seed)
    null_maxima = [[], []]
    for _ in range(runs):
        traces = joint_scores(
            generate(rng.standard_normal((BASELINE + HORIZON, 3)), "null")
        )
        for samples, trace in zip(null_maxima, traces, strict=True):
            samples.append(max(trace))
    rank = floor(RATE * (runs + 1))
    return tuple(sorted(samples)[-rank] for samples in null_maxima)


def run_comparison():
    # Reference thresholds from a shared synthetic null distribution. This is
    # not the per-dataset parametric-bootstrap operating cutoff of the CLI.
    cutoff = cutoff_from_independent_null(28722, 3_999)
    rng = np.random.default_rng(6401)
    checks = 3_000
    noises = rng.standard_normal((checks, BASELINE + HORIZON, 3))
    print(
        f"Shared 5% null design; SR log cutoff {cutoff[0]:.6f}; cross-product CUSUM cutoff {cutoff[1]:.6f}"
    )
    print(
        "scenario,method,early,eligible,alarms-or-detections,rate,median_detected_delay"
    )
    for scenario in (
        "null",
        "correlation only",
        "mean only",
        "two marginal means",
        "scale only",
    ):
        alarms = [
            first_crossings(joint_scores(generate(noise, scenario)), cutoff)
            for noise in noises
        ]
        for method, firsts in zip(
            ("SR", "cross-product CUSUM"), zip(*alarms, strict=True), strict=True
        ):
            early = (
                sum(x is not None and x < CHANGE for x in firsts)
                if scenario != "null"
                else 0
            )
            delays = (
                [x - CHANGE for x in firsts if x is not None and x >= CHANGE]
                if scenario != "null"
                else []
            )
            events = (
                len(delays)
                if scenario != "null"
                else sum(x is not None for x in firsts)
            )
            eligible = checks - early
            print(
                f"{scenario},{method},{early},{eligible},{events},{events / eligible:.5f},{median(delays) if delays else ''}"
            )


def run_plugin_null():
    rng = np.random.default_rng(73019)
    checks, trials = 250, 159
    alarms = 0
    for _ in range(checks):
        values = generate(rng.standard_normal((BASELINE + HORIZON, 3)), "null")
        seed = int(rng.integers(2**62))
        result = detect_correlation(
            values,
            baseline_size=BASELINE,
            pair=PAIR,
            direction="increase",
            trials=trials,
            seed=seed,
        )
        alarms += result.alarm is not None
    print(
        f"Per-dataset fitted bootstrap: {alarms}/{checks} null streams crossed ({alarms / checks:.1%}); {trials} null replicates per stream; approximate target 5%."
    )


if __name__ == "__main__":
    run_comparison()
    run_plugin_null()
