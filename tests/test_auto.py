import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from random import Random
from statistics import NormalDist, mean, stdev
from unittest.mock import patch

from spc_detection import detect_auto


def noise(seed, n):
    rng = Random(seed)
    return [rng.gauss(0, 1) for _ in range(n)]


def direct_traces(xs, baseline_size):
    """Reference using ordinary Gaussian density ratios and raw SR scores."""
    prefix = xs[:baseline_size]
    center, scale = mean(prefix), stdev(prefix)
    null = NormalDist()
    for alternative in (
        NormalDist(1, 1),
        NormalDist(-1, 1),
        NormalDist(0, 1.5),
        NormalDist(0, 1 / 1.5),
    ):
        score = 0
        trace = []
        for x in xs[baseline_size:]:
            z = (x - center) / scale
            score = (1 + score) * (alternative.pdf(z) / null.pdf(z))
            trace.append(score)
        yield trace


class AutoTest(unittest.TestCase):
    def test_joint_cutoff_matches_independent_density_ratio_and_order_statistic(self):
        baseline, horizon, trials, seed = 20, 15, 39, 29
        simulated_rng = Random(seed)
        maxima = []
        for _ in range(trials):
            xs = [simulated_rng.gauss(0, 1) for _ in range(baseline + horizon)]
            maxima.append(max(max(trace) for trace in direct_traces(xs, baseline)))
        # Among 40 possible ranks, only the largest two may cross at alpha .05.
        expected = sorted(maxima)[-2]
        observations = noise(35, baseline + horizon)
        observed = detect_auto(
            observations, baseline_size=baseline, alpha=0.05, trials=trials, seed=seed
        )
        self.assertAlmostEqual(observed.log_cutoff, math.log(expected), places=12)
        expected_crossings = tuple(
            next(
                (i for i, score in enumerate(trace, baseline + 1) if score > expected),
                None,
            )
            for trace in direct_traces(observations, baseline)
        )
        self.assertEqual(tuple(vars(observed.alarms).values()), expected_crossings)

    def test_fit_uses_prefix_and_replay_is_invariant_to_location_and_scale(self):
        prefix = noise(10, 40)
        post = [x + (2 if i > 10 else 0) for i, x in enumerate(noise(12, 30))]
        base = detect_auto(prefix + post, baseline_size=40, trials=99, seed=7)
        transformed = detect_auto(
            [3 * x + 7 for x in prefix + post], baseline_size=40, trials=99, seed=7
        )
        different_post = detect_auto(
            prefix + [17] * 30, baseline_size=40, trials=99, seed=7
        )
        self.assertAlmostEqual(base.baseline_mean, mean(prefix), places=12)
        self.assertAlmostEqual(base.baseline_sd, stdev(prefix), places=12)
        self.assertEqual(base.log_cutoff, transformed.log_cutoff)
        self.assertEqual(base.alarms, transformed.alarms)
        self.assertEqual(base.baseline_mean, different_post.baseline_mean)
        self.assertEqual(base.baseline_sd, different_post.baseline_sd)

    def test_first_alarm_indices_exclude_baseline_and_critical_ties(self):
        for tail, expected in (((0.0, 0.2), None), ((0.0, 0.3), 22), ((0.3, 0.5), 21)):
            with self.subTest(tail=tail):
                trace = (tail, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
                with (
                    patch("spc_detection.auto._calibration_cutoff", return_value=0.2),
                    patch("spc_detection.auto._directional_traces", return_value=trace),
                ):
                    result = detect_auto(
                        noise(2, 22), baseline_size=20, trials=19, seed=10
                    )
                self.assertEqual(result.alarms.mean_increase, expected)
                self.assertEqual(result.first_alarm, expected)

    def test_supports_multiple_crossings_without_assigning_a_cause(self):
        rng = Random(35)
        xs = [rng.gauss(0, 1) + (3 if i >= 55 else 0) for i in range(90)]
        result = detect_auto(xs, baseline_size=40, trials=199, seed=1)
        self.assertGreater(result.alarms.mean_increase, 55)
        self.assertGreater(result.alarms.variance_increase, 55)
        self.assertIsNone(result.alarms.mean_decrease)
        self.assertIsNone(result.alarms.variance_decrease)
        self.assertEqual(
            result.first_alarm,
            min(result.alarms.mean_increase, result.alarms.variance_increase),
        )

    def test_invalid_baseline_sizes_ranges_and_trial_resolution(self):
        inputs = noise(2, 25)
        for values, args, message in (
            (inputs, {"baseline_size": 19}, "at least 20"),
            (inputs, {"baseline_size": 25}, "after the baseline"),
            ([1] * 20 + [2], {"baseline_size": 20}, "positive sample"),
            (inputs[:22] + [float("nan")], {"baseline_size": 20}, "observation 23"),
            (inputs, {"baseline_size": 20, "alpha": 0}, "alpha"),
            (inputs, {"baseline_size": 20, "alpha": 0.01}, "too few trials"),
            (inputs, {"baseline_size": 1_000_000}, "too large"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                detect_auto(values, **({"trials": 19, "seed": 10} | args))

    def test_csv_cli_matches_api_and_reports_explicit_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "observations.csv"
            xs = noise(8, 40)
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["value"])
                writer.writerows((x,) for x in xs)
            command = [
                sys.executable,
                "-m",
                "spc_detection.cli",
                "detect",
                "auto",
                str(path),
                "--column",
                "value",
                "--baseline-size",
                "20",
                "--trials",
                "99",
                "--seed",
                "1",
                "--json",
            ]
            actual = json.loads(subprocess.check_output(command, text=True))
            expected = detect_auto(xs, baseline_size=20, trials=99, seed=1)
            self.assertEqual(actual["first_alarm"], expected.first_alarm)
            self.assertEqual(actual["alarms"], vars(expected.alarms))
            self.assertEqual(actual["log_cutoff"], expected.log_cutoff)
            self.assertEqual(actual["horizon"], 20)
            missing = subprocess.run(
                command[:9], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("--baseline-size", missing.stderr)
