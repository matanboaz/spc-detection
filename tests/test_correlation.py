import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    from spc_detection.correlation import _alternative, _fit, _trace, detect_correlation


@unittest.skipUnless(np is not None, "install the multivariate extra")
class CorrelationTest(unittest.TestCase):
    def setUp(self):
        self.r0 = np.array([[1, 0.2, 0.3], [0.2, 1, -0.25], [0.3, -0.25, 1]])
        self.settings = {
            "baseline_size": 60,
            "pair": (0, 1),
            "direction": "increase",
            "trials": 39,
            "seed": 7,
        }
        self.rng = np.random.default_rng(610)
        self.baseline = self.rng.multivariate_normal([2, -3, 7], self.r0, 90)

    def test_alternative_preserves_original_diagonal_and_other_correlations(self):
        for direction, sign in (("increase", 1), ("decrease", -1)):
            candidate = _alternative(self.r0, (0, 1), direction, 0.85)
            self.assertGreater(sign * (candidate[0, 1] - self.r0[0, 1]), 0)
            np.linalg.cholesky(candidate)
            restored = candidate.copy()
            restored[0, 1] = restored[1, 0] = self.r0[0, 1]
            np.testing.assert_equal(restored, self.r0)
            sd = np.array([2, 3, 0.5])
            np.testing.assert_allclose(
                np.diag(sd[:, None] * candidate * sd[None, :]), sd**2
            )
        # A seemingly valid isolated correlation can be invalid jointly.
        invalid = self.r0.copy()
        invalid[0, 1] = invalid[1, 0] = 0.99
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.cholesky(invalid)

    def test_density_and_sr_trace_match_direct_full_covariance_calculation(self):
        prefix = self.baseline[:60] * [3, 0.5, 2]
        after = self.baseline[60:] * [3, 0.5, 2]
        model = _fit(prefix, (0, 1), "increase", 0.5)
        logs = _trace(model, after)
        baseline = model.sd[:, None] * model.correlation * model.sd[None, :]
        alternative = model.sd[:, None] * model.alternative * model.sd[None, :]

        def log_density(x, covariance):
            centered = x - model.mean
            return -0.5 * (
                np.linalg.slogdet(covariance)[1]
                + centered @ np.linalg.solve(covariance, centered)
            )

        ratios = [
            math.exp(log_density(x, alternative) - log_density(x, baseline))
            for x in after
        ]
        expected = [
            math.log(sum(math.prod(ratios[k:n]) for k in range(n)))
            for n in range(1, len(after) + 1)
        ]
        np.testing.assert_allclose(logs, expected, atol=2e-13, rtol=0)

    def test_scale_location_invariance_and_reproducible_bootstrap(self):
        original = detect_correlation(self.baseline, **self.settings)
        transformed = detect_correlation(
            self.baseline * [4, 0.25, 3] + [50, -11, 0], **self.settings
        )
        self.assertEqual(original, detect_correlation(self.baseline, **self.settings))
        self.assertEqual(original.alarm, transformed.alarm)
        self.assertAlmostEqual(original.log_cutoff, transformed.log_cutoff, places=12)
        np.testing.assert_allclose(
            original.log_scores, transformed.log_scores, atol=2e-13, rtol=0
        )
        expected = next(
            (
                i
                for i, score in enumerate(original.log_scores, 61)
                if score > original.log_cutoff
            ),
            None,
        )
        self.assertEqual(original.alarm, expected)

    def test_rejects_singular_local_models_bad_settings_and_bad_data(self):
        singular = self.baseline.copy()
        singular[:, 1] = singular[:, 0]
        zero = self.baseline.copy()
        zero[:, 2] = 0
        bad = self.baseline.copy()
        bad[-1, 0] = float("inf")
        for data, overrides, match in (
            (singular, {}, "positive definite|ill-conditioned"),
            (zero, {}, "positive SD"),
            (bad, {}, "finite"),
            (self.baseline, {"pair": (0, 0)}, "distinct"),
            (self.baseline, {"baseline_size": 3}, "exceed"),
            (self.baseline, {"baseline_size": 90}, "monitoring"),
            (self.baseline, {"fraction": 1}, "fraction"),
            (self.baseline, {"alpha": 0.001}, "too few trials"),
            (self.baseline, {"seed": -1}, "seed"),
            (np.zeros((900, 25)), {"trials": 399}, "too large"),
        ):
            with self.subTest(match=match), self.assertRaisesRegex(ValueError, match):
                detect_correlation(data, **(self.settings | overrides))

    def test_cli_matches_api_on_correlation_only_fixture(self):
        alternative = self.r0.copy()
        alternative[0, 1] = alternative[1, 0] = 0.7
        first = self.rng.multivariate_normal([0, 0, 0], self.r0, 75)
        last = self.rng.multivariate_normal([0, 0, 0], alternative, 200)
        data = np.concatenate((first, last))
        settings = self.settings | {"baseline_size": 75, "trials": 99}
        result = detect_correlation(data, **settings)
        self.assertIsNotNone(result.alarm)
        self.assertGreater(result.alarm, 75)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "series.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(("a", "b", "c"))
                writer.writerows(data)
            output = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "spc_detection.correlation",
                    str(path),
                    "--columns",
                    "a",
                    "b",
                    "c",
                    "--pair",
                    "a",
                    "b",
                    "--baseline-size",
                    "75",
                    "--direction",
                    "increase",
                    "--trials",
                    "99",
                    "--seed",
                    "7",
                ],
                text=True,
            )
        parsed = json.loads(output)
        self.assertEqual(parsed["alarm"], result.alarm)
        self.assertEqual(parsed["pair"], ["a", "b"])
        self.assertIn("not a diagnosis", parsed["status"])
