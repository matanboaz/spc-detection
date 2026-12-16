import math
import unittest
from statistics import NormalDist

from spc_detection import detect_mean_shift, detect_variance_shift


def direct_scores(xs, before, after):
    """Enumerate all candidate change points, using normal densities directly."""
    ratios = [after.pdf(x) / before.pdf(x) for x in xs]
    return [
        sum(math.prod(ratios[start:end]) for start in range(end))
        for end in range(1, len(ratios) + 1)
    ]


class DetectorsTest(unittest.TestCase):
    def assert_matches_definition(self, result, expected, threshold):
        self.assertEqual(len(result.log_scores), len(expected))
        for actual, score in zip(result.log_scores, expected):
            self.assertAlmostEqual(actual, math.log(score), places=12)
        self.assertEqual(
            result.alarm,
            next(
                (t for t, score in enumerate(expected, 1) if score >= threshold), None
            ),
        )

    def test_mean_matches_direct_likelihood_for_both_directions(self):
        xs = [1, 3, 0, 5, 4, 3, -1]
        before = NormalDist(2, 1.5)
        for shift in (-1.25, 1.25):
            with self.subTest(shift=shift):
                target = NormalDist(2 + shift, 1.5)
                result = detect_mean_shift(
                    iter(xs), mean=2, sd=1.5, shift=shift, threshold=4
                )
                self.assert_matches_definition(
                    result, direct_scores(xs, before, target), 4
                )

    def test_variance_matches_direct_likelihood_for_both_directions(self):
        xs = [2.1, 1.9, 2, 7, -3, 3]
        before = NormalDist(2, 1.5)
        for ratio in (0.5, 2):
            with self.subTest(sd_ratio=ratio):
                target = NormalDist(2, 1.5 * ratio)
                result = detect_variance_shift(
                    xs, mean=2, sd=1.5, sd_ratio=ratio, threshold=4
                )
                self.assert_matches_definition(
                    result, direct_scores(xs, before, target), 4
                )

    def test_no_alarm_is_distinct_from_an_alarm_on_the_last_input(self):
        # For two zeros, the ratio is 2 at each step: R_1=2, R_2=6.
        def run(xs, threshold):
            return detect_variance_shift(
                xs, mean=0, sd=1, sd_ratio=0.5, threshold=threshold
            )

        self.assertIsNone(run([0], 3).alarm)
        self.assertEqual(run([0, 0], 3).alarm, 2)
        self.assertEqual(run([0, 0], 2).alarm, 1)  # Equality is a crossing.
        self.assertEqual(
            len(run([0, 0], 2).log_scores), 2
        )  # Full trace after first alarm.
        self.assertAlmostEqual(run([0, 0], 3).log_scores[-1], math.log(6), places=14)
        self.assertIsNone(run([], 3).alarm)
        self.assertEqual(run([], 3).log_scores, ())

    def test_unreachable_threshold_on_flat_baseline(self):
        xs = [0] * 20
        for result in (
            detect_mean_shift(xs, mean=0, sd=1, shift=1, threshold=1e100),
            detect_variance_shift(xs, mean=0, sd=1, sd_ratio=2, threshold=1e100),
        ):
            with self.subTest(result=result):
                self.assertIsNone(result.alarm)
                self.assertEqual(len(result.log_scores), len(xs))

    def test_prefix_scores_are_independent_of_future_observations(self):
        settings = {"mean": 0, "sd": 1, "shift": 2, "threshold": 5}
        prefix = detect_mean_shift([0, 1, 2], **settings)
        full = detect_mean_shift([0, 1, 2, 100, -100], **settings)
        self.assertEqual(prefix.log_scores, full.log_scores[:3])

    def test_valid_log_score_can_exceed_the_range_of_raw_scores(self):
        result = detect_mean_shift([100] * 10, mean=0, sd=1, shift=10, threshold=1e300)
        self.assertEqual(result.alarm, 1)
        self.assertAlmostEqual(result.log_scores[-1], 9500)

    def test_large_offset_mean_preserves_the_midpoint_residual(self):
        for direction in (-1, 1):
            settings = {"mean": -direction * 1e16, "sd": 1e8, "shift": direction * 2e16}
            with self.subTest(direction=direction):
                no_alarm = detect_mean_shift([-direction], threshold=1, **settings)
                alarm = detect_mean_shift([direction], threshold=2, **settings)
                self.assertEqual(no_alarm.alarm, None)
                self.assertEqual(alarm.alarm, 1)
                self.assertEqual(no_alarm.log_scores, (-2.0,))
                self.assertEqual(alarm.log_scores, (2.0,))

    def test_mean_handles_an_overflowing_intermediate_difference(self):
        result = detect_mean_shift(
            [1e308], mean=-1e308, sd=1e308, shift=1e308, threshold=4
        )
        self.assertEqual(result.log_scores, (1.5,))
        self.assertEqual(result.alarm, 1)

    def test_variance_handles_tiny_scale_ratio_when_log_lr_is_finite(self):
        ratio = 1e-160
        baseline = detect_variance_shift(
            [2], mean=2, sd=1, sd_ratio=ratio, threshold=1e159
        )
        self.assertAlmostEqual(baseline.log_scores[0], -math.log(ratio), places=12)
        self.assertEqual(baseline.alarm, 1)
        adjacent = detect_variance_shift(
            [1], mean=0, sd=1e160, sd_ratio=ratio, threshold=1e160
        )
        self.assertAlmostEqual(
            adjacent.log_scores[0], -math.log(ratio) - 0.5, places=12
        )
        self.assertIsNone(adjacent.alarm)

    def test_variance_handles_an_overflowing_intermediate_difference(self):
        result = detect_variance_shift(
            [1e308], mean=-1e308, sd=1e308, sd_ratio=2, threshold=1
        )
        self.assertAlmostEqual(result.log_scores[0], 1.5 - math.log(2), places=12)
        self.assertEqual(result.alarm, 1)

    def test_rejects_nonfinite_values_and_invalid_settings(self):
        mean_settings = {"mean": 0, "sd": 1, "shift": 1, "threshold": 10}
        var_settings = {"mean": 0, "sd": 1, "sd_ratio": 2, "threshold": 10}
        for detector, settings, invalid in (
            (
                detect_mean_shift,
                mean_settings,
                {"mean": math.nan, "sd": 0, "shift": 0, "threshold": -1},
            ),
            (
                detect_variance_shift,
                var_settings,
                {"mean": math.inf, "sd": -1, "sd_ratio": 1, "threshold": math.inf},
            ),
        ):
            for key, value in invalid.items():
                with (
                    self.subTest(detector=detector.__name__, key=key, value=value),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    detector([], **(settings | {key: value}))
            with self.assertRaisesRegex(ValueError, "observation 2"):
                detector([0, math.nan], **settings)
        with self.assertRaisesRegex(ValueError, "sd_ratio"):
            detect_variance_shift([], **(var_settings | {"sd_ratio": 0}))
        with self.assertRaisesRegex(ValueError, "out of floating-point range"):
            detect_mean_shift([1e308], **(mean_settings | {"shift": 10}))
        with self.assertRaisesRegex(ValueError, "out of floating-point range"):
            detect_variance_shift([1], **(var_settings | {"sd_ratio": 1e-160}))


if __name__ == "__main__":
    unittest.main()
