import csv
import io
import subprocess
import sys
import unittest


class DemoTest(unittest.TestCase):
    def test_summary_distinguishes_detection_false_alarm_and_no_alarm(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "spc_detection"], text=True
        )
        lines = output.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn("delay", lines[0])
        self.assertIn("delay", lines[1])
        self.assertIn("false alarm", lines[2])
        self.assertIn("no alarm", lines[3])

    def test_csv_marks_first_changed_observation_and_first_alarm(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "spc_detection", "--trace"], text=True
        )
        rows = list(csv.DictReader(io.StringIO(output)))
        self.assertEqual(len(rows), 400)
        mean = [row for row in rows if row["scenario"] == "mean shift"]
        self.assertEqual(
            [row["observation"] for row in mean if row["change"] == "1"], ["41"]
        )
        crossings = [
            row
            for row in mean
            if float(row["log_score"]) >= float(row["log_threshold"])
        ]
        self.assertTrue(crossings)
        self.assertEqual([row for row in mean if row["alarm"] == "1"], crossings[:1])
