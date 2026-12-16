import csv
import io
import subprocess
import sys
import unittest
from math import log

from spc_detection import detect_mean_shift
from spc_detection.benchmark import Counts, _alarms, _rate


class BenchmarkTest(unittest.TestCase):
    def test_alarm_sweep_matches_the_api_including_equality_and_no_alarm(self):
        data = [0, 1, 2, 3, 4]
        baseline = {"mean": 0, "sd": 1, "shift": 2}
        thresholds = (0.03, 1, 2, 20, 1e20)
        results = [detect_mean_shift(data, threshold=t, **baseline) for t in thresholds]
        self.assertEqual(
            _alarms(results[0].log_scores, tuple(map(log, thresholds))),
            [r.alarm for r in results],
        )
        self.assertEqual(_alarms((0.0, 1.0), (0.0, 0.5, 1.0, 2.0)), [1, 2, 2, None])

    def test_prechange_postchange_and_censored_trials_are_separate(self):
        changed = Counts()
        for alarm in (3, 4, 6, None):
            changed.observe(alarm, change=4)
        self.assertEqual(changed.before_change, 1)
        self.assertEqual(changed.delays, [0, 2])
        self.assertEqual(changed.false_alarms, 0)
        null = Counts()
        for alarm in (3, None):
            null.observe(alarm, change=None)
        self.assertEqual(null.false_alarms, 1)
        self.assertEqual(null.delays, [])

    def test_wilson_limits_are_bounded_even_at_zero_and_full_count(self):
        self.assertEqual(_rate(0, 0), ("", "", ""))
        self.assertEqual(_rate(0, 10), ("0.000", "0.000", "27.753"))
        self.assertEqual(_rate(5, 10), ("50.000", "23.659", "76.341"))
        self.assertEqual(_rate(10, 10), ("100.000", "72.247", "100.000"))

    def test_seeded_csv_repeats_and_keeps_event_denominators_distinct(self):
        cmd = [
            sys.executable,
            "-m",
            "spc_detection.benchmark",
            "--trials",
            "36",
            "--seed",
            "15",
        ]
        first = subprocess.check_output(cmd, text=True)
        self.assertEqual(first, subprocess.check_output(cmd, text=True))
        rows = list(csv.DictReader(io.StringIO(first)))
        self.assertEqual(len(rows), 18)
        for detector in ("mean", "variance"):
            selected = [row for row in rows if row["detector"] == detector]
            control = [row for row in selected if row["event"] == "false_alarm"]
            self.assertEqual(len(control), 3)
            counts = [int(row["events"]) for row in control]
            self.assertEqual(counts, sorted(counts, reverse=True))
            for row in selected:
                self.assertEqual(
                    int(row["eligible"]) + int(row["prechange_alarms"] or 0), 36
                )
                self.assertLessEqual(int(row["events"]), int(row["eligible"]))
                if row["scenario"] == "baseline":
                    self.assertEqual(row["event"], "false_alarm")
                    self.assertEqual(row["change"], "")
                    self.assertEqual(row["median_detection_delay"], "")
                else:
                    self.assertEqual(row["event"], "post_change_detection")
                    self.assertEqual(row["change"], "41")
