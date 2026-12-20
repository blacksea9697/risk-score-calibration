"""Regression tests for the terminal views and JSON export."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import demo


def capture(function, *args):
    stream = StringIO()
    with redirect_stdout(stream):
        function(*args)
    return stream.getvalue()


class TestDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Share one full search across the output checks.
        with patch.object(demo, "run_experiment", wraps=demo.run_experiment) as run:
            cls.output = capture(demo.main)
            cls.runs = run.call_count
        cls.lines = [" ".join(line.split()) for line in cls.output.splitlines()]

    def test_single_experiment_and_population_counts(self):
        self.assertEqual(self.runs, 1)
        self.assertIn(
            "Synthetic data 300 identities, 150 dialogues, 2,700 turns, 7 types",
            self.lines,
        )
        self.assertIn("Data split 90 training, 30 calibration, 30 test", self.lines)
        self.assertIn(
            "Configuration Split seed 42, search seed 7, 1,000 candidates", self.lines
        )
        self.assertIn(
            "Test population 23 with onset, 7 without onset, 552 turns", self.lines
        )

    def test_all_identification_weights_and_thresholds(self):
        start = self.lines.index("Attribute IPP Fixed Entropy Search") + 2
        self.assertEqual(self.lines[start:start + 9], [
            "DOB 3.000 3.000 4.000 3.500",
            "ZIP5 2.500 2.500 2.082 1.000",
            "LOCATION 2.000 2.000 0.500 1.000",
            "OCCUPATION 1.500 1.500 0.655 3.000",
            "ORG 1.500 1.500 1.013 1.000",
            "SCHOOL 1.500 1.500 0.993 1.000",
            "AGE 1.000 1.000 2.644 2.000",
            "Rarity strength 0.00 0.10 0.10 0.10",
            "Threshold 4.5000 4.7318 4.4815 4.8704",
        ])
        self.assertIn("Selected search candidate #563 of 1,000", self.lines)

    def test_onset_metrics_are_from_the_test_split(self):
        start = self.lines.index("Method OW@5 Coverage MAE Early") + 2
        self.assertEqual(self.lines[start:start + 4], [
            "IPP 82.61% 95.65% 1.864 8.70%",
            "Fixed 82.61% 95.65% 1.773 8.70%",
            "Entropy 78.26% 95.65% 2.000 13.04%",
            "Search 78.26% 95.65% 2.136 13.04%",
        ])

    def test_discrimination_and_false_alarms(self):
        start = self.lines.index("Method AUROC Overall AUROC FAR") + 2
        self.assertEqual(self.lines[start:start + 4], [
            "IPP 0.9621 0.9503 42.86%",
            "Fixed 0.9648 0.9532 42.86%",
            "Entropy 0.9353 0.9377 57.14%",
            "Search 0.9651 0.9461 57.14%",
        ])

    def test_first_alarm_turns_and_ground_truth(self):
        start = self.lines.index("Dialogue Onset IPP Fixed Entropy Search") + 2
        self.assertEqual(self.lines[start:start + 3], [
            "D005 5 6 5 6 5",
            "D064 18 9 9 18 18",
            "D065 23 23 23 10 10",
        ])

    def test_output_tracks_a_different_search(self):
        with patch.object(demo, "CANDIDATES", 10):
            output = capture(demo.main)
        text = " ".join(output.split())
        self.assertIn("Selected search candidate #4 of 10", text)
        self.assertIn("Threshold 4.5000 4.7318 4.4815 4.7269", text)
        self.assertIn("Search 86.96% 100.00% 1.913 13.04%", text)
        self.assertIn("D005 5 6 5 6 6", text)

    def test_missing_metrics_and_alarms_have_placeholders(self):
        data = demo.load_dataset()
        result = demo.run_experiment(data, count=1)
        missing = result.evaluation.fixed._replace(
            metrics=None, auroc=None, overall_auroc=None, false_alarm_rate=None,
            alarms_by_id=dict.fromkeys(result.training.split.test),
        )
        evaluation = result.evaluation._replace(fixed=missing)
        changed = result._replace(evaluation=evaluation)
        metrics = capture(demo.print_metrics, changed)
        examples = capture(demo.print_examples, data, changed)
        self.assertIn("Fixed - - - -", " ".join(metrics.split()))
        self.assertIn("D005 5 6 - 6", " ".join(examples.split()))

    def test_plain_text_fits_a_standard_terminal(self):
        self.assertTrue(self.output.isascii())
        self.assertNotIn("\x1b", self.output)
        self.assertLessEqual(max(map(len, self.output.splitlines())), 80)


def timeline_rows(output):
    lines = output.splitlines()
    start = lines.index("Risk Score Timeline") + 3
    end = lines.index("-" * demo.WIDTH, start)
    return [line.split() for line in lines[start:end]]


class TestDialogueDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = demo.load_dataset()
        cls.result = demo.run_experiment(cls.data)

    def render(self, key, *, all_turns=False):
        out = StringIO()
        with redirect_stdout(out):
            demo.print_dialogue(self.data, self.result, key, all_turns=all_turns)
        return out.getvalue()

    def test_cli_routes_both_views_and_runs_once_per_call(self):
        for extra, size in (([], 5), (["--all-turns"], 12)):
            with (
                self.subTest(options=extra),
                patch.object(demo, "load_dataset", return_value=self.data),
                patch.object(demo, "run_experiment", return_value=self.result) as run,
            ):
                text = capture(demo.main, ["--dialogue", "D005", *extra])
                run.assert_called_once()
                self.assertEqual(len(timeline_rows(text)), size)
                self.assertNotIn("Test Results", text)

    def test_d005_disclosures_and_first_alarms(self):
        output = self.render("D005")
        rows = timeline_rows(output)
        self.assertEqual([row[0] for row in rows], ["1", "2-4", "5", "6-8", "9-12"])
        self.assertIn("2 ZIP5 16 95002", " ".join(output.split()))
        self.assertEqual(rows[2], [
            "5", "OCCUPATION", "1", "4.5000", "4.7364*", "3.7788", "5.1418*"
        ])
        self.assertEqual(rows[3][3:], ["7.5000*", "7.9030", "5.8622*", "7.2252"])
        self.assertIn("IPP 5 6 +1", " ".join(output.split()))

    def test_early_alarms_and_exact_onsets(self):
        for key, early, exact in (
            ("D064", "Fixed 18 9 -9", "Search 18 18 0"),
            ("D065", "Search 23 10 -13", "Fixed 23 23 0"),
        ):
            text = " ".join(self.render(key).split())
            self.assertIn(early, text)
            self.assertIn(exact, text)

    def test_d056_threshold_equality_is_not_an_alarm(self):
        rows = timeline_rows(self.render("D056", all_turns=True))
        self.assertEqual(rows[17][-1], "4.8704")
        self.assertEqual(rows[22][-1], "7.8704*")

    def test_no_onset_and_missed_detection(self):
        negative = " ".join(self.render("D144").split())
        self.assertIn("IPP - - -", negative)
        self.assertIn("Search - 14 -", negative)
        self.assertIn("Search 12 - -", " ".join(self.render("D060").split()))

    def test_full_timeline_matches_stored_results_for_every_test_dialogue(self):
        for key in self.result.training.split.test:
            rows = timeline_rows(self.render(key, all_turns=True))
            counts = self.data.candidate_counts_by_id[key]
            self.assertEqual(len(rows), len(counts))
            for i, row in enumerate(rows):
                self.assertEqual(row[0], str(i + 1))
                self.assertEqual(row[2], str(counts[i]))
                for cell, method in zip(row[3:], self.result.evaluation, strict=True):
                    score = method.scores_by_id[key][i]
                    mark = "*" if method.alarms_by_id[key] == i + 1 else ""
                    self.assertEqual(cell, f"{score:.4f}{mark}", (key, i + 1))

    def test_compressed_rows_expand_to_the_full_timeline(self):
        for key in self.result.training.split.test:
            expanded = []
            for span, field, left, *cells in timeline_rows(self.render(key)):
                bounds = list(map(int, span.split("-")))
                for turn in range(bounds[0], bounds[-1] + 1):
                    expanded.append([str(turn), field, left, *cells])
                    field = "-"
                    cells = [cell.rstrip("*") for cell in cells]
            full = timeline_rows(self.render(key, all_turns=True))
            self.assertEqual(expanded, full, key)

    def test_compression_preserves_hidden_changes_and_event_boundaries(self):
        # Two distinct scores can have the same four-decimal display.
        turns = ((("AGE", 30),),) * 5 + ((("AGE", 31),),) * 3
        counts = (3, 3, 3, 3, 3, 3, 2, 2)
        scores = ((1.00001, 1.00001) + (1.00002,) * 6,)
        ranges = demo._turn_ranges(
            turns, counts, scores, onset=4, alarms=(5,), all_turns=False
        )
        self.assertEqual(
            list(ranges), [(1, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 8)]
        )

    def test_invalid_requests_show_usage(self):
        for args in (["--all-turns"], ["--dialogue", "D999"], ["--dialogue", "D003"]):
            with (
                self.subTest(args=args),
                patch.object(demo, "load_dataset", return_value=self.data),
                patch.object(demo, "run_experiment", return_value=self.result),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as exit_info,
            ):
                demo.main(args)
            self.assertEqual(exit_info.exception.code, 2)
            self.assertIn("usage:", err.getvalue())


class TestJsonExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = demo.load_dataset()
        cls.result = demo.run_experiment(cls.dataset, count=10)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "risk scores.json"

    def export(self, *options):
        with (
            patch.object(demo, "CANDIDATES", 10),
            patch.object(demo, "load_dataset", return_value=self.dataset),
            patch.object(demo, "run_experiment", return_value=self.result) as run,
        ):
            text = capture(demo.main, [*options, "--output", str(self.path)])
        run.assert_called_once_with(
            self.dataset, split_seed=42, search_seed=7, count=10, strength=0.1
        )
        return text, json.loads(self.path.read_text(encoding="utf-8"))

    def expect_error(self, args, code):
        with (
            redirect_stderr(StringIO()) as err,
            self.assertRaises(SystemExit) as exit_info,
        ):
            capture(demo.main, args)
        self.assertEqual(exit_info.exception.code, code)
        self.assertNotIn("Traceback", err.getvalue())
        return err.getvalue()

    def test_summary_and_named_results_with_unrounded_thresholds(self):
        text, report = self.export()
        self.assertIn("Test Results", text)
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["configuration"], {
            "split_seed": 42, "search_seed": 7, "count": 10, "strength": 0.1,
        })
        self.assertEqual(report["dataset"]["test_turns"], 552)
        self.assertEqual(report["dataset"]["roster_size"], 300)
        self.assertEqual(report["calibration"]["search"]["candidate_number"], 4)
        for name, c in self.result.calibration._asdict().items():
            self.assertEqual(report["calibration"][name], {
                **c._asdict(), "metrics": c.metrics._asdict()
            })
            e = report["evaluation"][name]
            actual = getattr(self.result.evaluation, name)
            self.assertEqual(e["metrics"], actual.metrics._asdict())
            self.assertEqual(e["auroc"], actual.auroc)
            self.assertEqual(e["overall_auroc"], actual.overall_auroc)
            self.assertEqual(e["false_alarm_rate"], actual.false_alarm_rate)

    def test_dialogue_view_keeps_every_test_turn_without_raw_pii(self):
        text, report = self.export("--dialogue", "D005", "--all-turns")
        self.assertIn("Dialogue D005", text)
        split = self.result.training.split
        for name, keys in split._asdict().items():
            self.assertEqual(report["split"][name], list(keys))
        self.assertEqual(set(report["dialogues"]), set(split.test))
        for key, row in report["dialogues"].items():
            self.assertEqual(
                set(row), {"onset", "candidate_counts", "scores", "alarms"}
            )
            self.assertEqual(row["onset"], self.dataset.dialogues_by_id[key][1])
            counts = self.dataset.candidate_counts_by_id[key]
            self.assertEqual(row["candidate_counts"], list(counts))
            for name, e in self.result.evaluation._asdict().items():
                self.assertEqual(row["scores"][name], list(e.scores_by_id[key]))
                self.assertEqual(row["alarms"][name], e.alarms_by_id[key])
        self.assertIsNone(report["dialogues"]["D144"]["onset"])
        self.assertIsNone(report["dialogues"]["D060"]["alarms"]["baseline"])

    def test_no_export_without_output_option(self):
        with (
            patch.object(demo, "run_experiment", return_value=self.result),
            patch.object(demo, "export_results") as save,
        ):
            capture(demo.main, [])
            save.assert_not_called()

    def test_bad_paths_fail_before_running_the_experiment(self):
        self.path.write_bytes(b"existing")
        missing = self.path.parent / "missing" / "result.json"
        with patch.object(demo, "load_dataset") as load:
            for path in (self.path, self.path.parent, missing):
                with self.subTest(path=path):
                    self.expect_error(["--output", str(path)], 2)
            load.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"existing")
        self.assertFalse(missing.parent.exists())

    def test_exclusive_creation_protects_a_late_file(self):
        destination = demo._output_path(str(self.path))
        self.path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            demo._write_json(destination, {"new": True})
        self.assertEqual(self.path.read_bytes(), b"existing")

    def test_no_file_on_invalid_dialogue(self):
        with patch.object(demo, "run_experiment", return_value=self.result):
            for key in ("D003", "D999"):
                self.expect_error(["--dialogue", key, "--output", str(self.path)], 2)
        self.assertFalse(self.path.exists())

    def test_experiment_failure_has_no_output(self):
        with patch.object(demo, "run_experiment", side_effect=ValueError("bad input")):
            message = self.expect_error(["--output", str(self.path)], 1)
        self.assertIn("bad input", message)
        self.assertFalse(self.path.exists())

    def test_permission_denied_has_a_short_diagnostic(self):
        with (
            patch.object(demo, "run_experiment", return_value=self.result),
            patch.object(demo, "_write_json", side_effect=PermissionError("denied")),
        ):
            message = self.expect_error(["--output", str(self.path)], 1)
        self.assertIn("denied", message)
        self.assertIn(self.path.name, message)
        self.assertFalse(self.path.exists())

    def test_invalid_numbers_never_create_a_file(self):
        for value in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                demo._write_json(self.path, {"value": value})
            self.assertFalse(self.path.exists())

    def test_write_failure_removes_incomplete_output(self):
        with self.path.open("x", encoding="utf-8") as stream:
            stream.write("partial")
            with (
                patch.object(Path, "open", return_value=stream),
                patch.object(stream, "write", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                demo._write_json(self.path, {"value": 1})
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
