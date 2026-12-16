import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from spc_detection import detect_mean_shift, detect_variance_shift


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "input.csv"
        self.trace = self.folder / "trace.csv"

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "spc_detection.cli", *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def detect(self, mode="mean", *flags, threshold="3"):
        alternative = ["--shift", "2"] if mode == "mean" else ["--sd-ratio", "2"]
        return self.run_cli(
            "detect",
            mode,
            str(self.source),
            "--column",
            "value",
            "--baseline-mean",
            "0",
            "--baseline-sd",
            "1",
            *alternative,
            "--threshold",
            threshold,
            *flags,
        )

    def test_help_explains_commands_and_separate_model_flags(self):
        root = self.run_cli("--help")
        self.assertEqual(root.returncode, 0)
        for command in ("detect", "demo", "benchmark"):
            self.assertIn(command, root.stdout)
        mean = self.run_cli("detect", "mean", "--help")
        variance = self.run_cli("detect", "variance", "--help")
        self.assertIn("--shift", mean.stdout)
        self.assertNotIn("--sd-ratio", mean.stdout)
        self.assertIn("--sd-ratio", variance.stdout)
        self.assertNotIn("--shift", variance.stdout)

    def test_cli_matches_both_python_detectors_and_trace(self):
        self.source.write_text("tag,value\n8,0\n5,2\n3,4\n", encoding="utf-8-sig")
        for mode, expected in (
            ("mean", detect_mean_shift([0, 2, 4], mean=0, sd=1, shift=2, threshold=3)),
            (
                "variance",
                detect_variance_shift([0, 2, 4], mean=0, sd=1, sd_ratio=2, threshold=3),
            ),
        ):
            with self.subTest(detector=mode):
                result = self.detect(mode, "--json", "--trace-out", str(self.trace))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    json.loads(result.stdout),
                    {"detector": mode, "observations": 3, "alarm": expected.alarm},
                )
                with self.trace.open(newline="", encoding="utf-8") as f:
                    trace = list(csv.DictReader(f))
                self.assertEqual([int(row["observation"]) for row in trace], [1, 2, 3])
                self.assertEqual(
                    tuple(float(row["log_score"]) for row in trace), expected.log_scores
                )
                self.assertEqual(
                    [
                        int(row["observation"])
                        for row in trace
                        if row["first_alarm"] == "1"
                    ],
                    [expected.alarm],
                )
                self.trace.unlink()

    def test_no_alarm_is_success_and_json_null(self):
        self.source.write_text("value\n0\n0\n", encoding="utf-8")
        result = self.detect()
        self.assertEqual(result.returncode, 0)
        self.assertIn("No alarm in 2 observations", result.stdout)
        structured = self.detect("mean", "--json")
        self.assertIsNone(json.loads(structured.stdout)["alarm"])

    def test_negative_mean_shift_and_variance_below_baseline(self):
        self.source.write_text("value\n-3\n", encoding="utf-8")
        common = [
            str(self.source),
            "--column",
            "value",
            "--baseline-mean",
            "0",
            "--baseline-sd",
            "1",
        ]
        result = self.run_cli(
            "detect", "mean", *common, "--shift=-2", "--threshold", "10"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Alarm at observation 1", result.stdout)
        self.source.write_text("value\n0\n0\n", encoding="utf-8")
        result = self.run_cli(
            "detect", "variance", *common, "--sd-ratio", "0.5", "--threshold", "3"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Alarm at observation 2", result.stdout)

    def test_bad_csv_and_invalid_parameters_fail_without_output(self):
        for text, error in (
            ("", "header row"),
            ("value\n", "no observations"),
            ("other\n0\n", "was not found"),
            ("value,value\n5,2\n", "ambiguous"),
            ("value\n0,1\n", "CSV line 2"),
            ("value\n0\nNaN\n", "CSV line 3"),
            ('value\n0\n""\n', "CSV line 3"),
            ('value\n"unterminated\n', "malformed CSV"),
        ):
            with self.subTest(text=text):
                self.source.write_text(text, encoding="utf-8")
                result = self.detect("mean", "--trace-out", str(self.trace))
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertFalse(self.trace.exists())
        self.source.write_text("value\n0\n", encoding="utf-8")
        invalid = self.detect(threshold="0")
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("threshold", invalid.stderr)
        self.assertEqual(self.run_cli("detect", "mean", str(self.source)).returncode, 2)

    def test_trace_cannot_overwrite_input_or_existing_file(self):
        original = "value\n0\n"
        self.source.write_text(original, encoding="utf-8")
        self.trace.write_text("keep this", encoding="utf-8")
        for target in (self.trace, self.source):
            with self.subTest(target=target):
                result = self.detect("mean", "--trace-out", str(target))
                self.assertEqual(result.returncode, 2)
                self.assertIn("File exists", result.stderr)
        self.assertEqual(self.source.read_text(encoding="utf-8"), original)
        self.assertEqual(self.trace.read_text(encoding="utf-8"), "keep this")

    def test_demo_and_benchmark_use_the_same_module_entry_points(self):
        demo = self.run_cli("demo")
        self.assertEqual(demo.returncode, 0)
        self.assertIn("mean shift", demo.stdout)
        bench = self.run_cli("benchmark", "--trials", "12", "--seed", "19")
        self.assertEqual(bench.returncode, 0)
        rows = list(csv.DictReader(bench.stdout.splitlines()))
        self.assertEqual(len(rows), 18)
        self.assertTrue(
            all((row["trials"], row["seed"]) == ("12", "19") for row in rows)
        )
        self.assertEqual(self.run_cli("benchmark", "--trials", "0").returncode, 2)
