"""Regression tests for first alarms, onset metrics and pooled AUROC."""

from itertools import product
import json
import unittest
from unittest.mock import patch

from examples.generate_dataset import ONSET_PATH, SCHEDULE_PATH
from metrics import (
    OnsetMetrics,
    compute_auroc,
    compute_false_alarm_rate,
    compute_overall_auroc,
    evaluate_onset,
    first_crossing,
)
from scoring import IPP_THETA, compute_base_score


class TestFirstCrossing(unittest.TestCase):
    def test_strict_threshold_and_one_based_turns(self):
        self.assertEqual(first_crossing([5, 0, 8]), 1)
        self.assertEqual(first_crossing([0, 4.5, 5, 0]), 3)
        self.assertEqual(first_crossing([1, 2, 3], 2), 3)
        self.assertIsNone(first_crossing([4.5, 4, 4.5]))
        self.assertIsNone(first_crossing([]))

    def test_matches_ipp_decisions(self):
        cases = [("DOB", "AGE"), ("DOB", "ORG"), ("AGE",)]
        scores = [compute_base_score(labels).score for labels in cases]
        self.assertEqual(scores, [IPP_THETA, 5.0, 1.0])
        self.assertEqual(first_crossing(scores), 2)

    def test_future_turns_do_not_change_an_alarm(self):
        prefix = [0, 0, 2]
        for future in ([], [2], [6], [0, 0, 1000]):
            with self.subTest(future=future):
                self.assertEqual(first_crossing(prefix + future, 1.5), 3)

    def test_stops_reading_at_first_alarm(self):
        def live_scores():
            yield 4.5
            yield 5
            self.fail("Requested a future score after the alarm.")

        self.assertEqual(first_crossing(live_scores()), 2)

    def test_invalid_thresholds_and_scores(self):
        for value in (float("inf"), -float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    first_crossing([], value)
                with self.assertRaises(ValueError):
                    first_crossing([0, value])
                with self.assertRaises(ValueError):
                    evaluate_onset([], value)
        with self.assertRaises(TypeError):
            first_crossing([True])
        with self.assertRaises(TypeError):
            first_crossing([1], "0")


class TestEvaluateOnset(unittest.TestCase):
    def test_window_edges_and_early_trigger(self):
        # At onset 7, these are offsets -6, -5, +5 and +6.
        for turn, hit, early in [(1, 0, 1), (2, 1, 0), (12, 1, 0), (13, 0, 0)]:
            with self.subTest(turn=turn):
                scores = [0] * 13
                scores[turn - 1] = 5
                result = evaluate_onset([(scores, 7)])
                self.assertEqual(result.ow_at_5, hit)
                self.assertEqual(result.early_trigger, early)
                self.assertEqual(result.mae, abs(turn - 7))

    def test_misses_count_in_rates_but_not_mae(self):
        # Offsets -2, -6, +3, missed, 0.
        traces = [
            ([0] * 7 + [5] * 3, 10),
            ([0] * 8 + [5] * 7, 15),
            ([0] * 22 + [5], 20),
            ([0] * 12, 12),
            ([0] * 7 + [5], 8),
        ]
        result = evaluate_onset(iter(traces))
        self.assertEqual(result, OnsetMetrics(5, 3 / 5, 4 / 5, 2.75, 1 / 5))

    def test_all_missed(self):
        result = evaluate_onset([([4.5], 1), ([1, 2, 3], 2)])
        self.assertEqual(result, OnsetMetrics(2, 0.0, 0.0, None, 0.0))

    def test_ineligible_traces_are_excluded(self):
        skipped = [([], 1), ([0, 6], None)]
        self.assertIsNone(evaluate_onset(skipped))
        result = evaluate_onset(skipped + [([5], 1)])
        self.assertEqual(result, OnsetMetrics(1, 1.0, 1.0, 0.0, 0.0))

    def test_threshold_sweeps_do_not_compute_auroc(self):
        traces = [([1, 3, 5], 2)]
        with patch("metrics.compute_auroc") as auroc:
            self.assertEqual(evaluate_onset(traces, 1).mae, 0)
            self.assertEqual(evaluate_onset(traces, 3).mae, 1)
            self.assertEqual(evaluate_onset(traces, 5).coverage, 0)
            auroc.assert_not_called()

    def test_invalid_onsets(self):
        for evaluate in (evaluate_onset, compute_auroc):
            for onset in (0, -1, 3):
                with self.assertRaises(ValueError):
                    evaluate([([0, 5], onset)])
            for onset in (True, 1.5):
                with self.assertRaises(TypeError):
                    evaluate([([0, 5], onset)])


class TestAUROC(unittest.TestCase):
    def test_onset_is_positive(self):
        self.assertEqual(compute_auroc([([0, 5], 2)]), 1.0)
        self.assertEqual(compute_auroc([([5, 0], 2)]), 0.0)

    def test_ties_count_as_half(self):
        self.assertEqual(compute_auroc([([3, 3, 3], 2)]), 0.5)
        self.assertEqual(compute_auroc([([0, 1, 1, 2], 3)]), 0.875)

    def test_pool_turns_across_dialogues(self):
        traces = [([0, 1], 2), ([2, 3], 2), ([5, 0], None), ([], 1)]
        self.assertEqual(compute_auroc(iter(traces)), 0.75)
        self.assertEqual(compute_auroc([([1, 2], 2), ([0], 1)]), 0.5)

    def test_missing_class(self):
        self.assertIsNone(compute_auroc([]))
        self.assertIsNone(compute_auroc([([1, 2], 1)]))

    def test_checks_all_turns(self):
        with self.assertRaises(ValueError):
            compute_auroc([([0, 5, float("nan")], 2)])

    def test_against_pairwise_comparisons(self):
        for scores in product((0, 1, 2), repeat=4):
            for split in (1, 2, 3):
                pairs = list(product(scores[:split], scores[split:]))
                wins = sum((p > n) + 0.5 * (p == n) for n, p in pairs)
                actual = compute_auroc([(scores, split + 1)])
                self.assertEqual(actual, wins / len(pairs), (scores, split))


class TestFalseAlarmRate(unittest.TestCase):
    def test_each_no_onset_dialogue_counts_once(self):
        traces = [([0, 5, 9, 0, 5], None), ([4.5], None), ([7, 8], 2), ([], None)]
        self.assertEqual(compute_false_alarm_rate(iter(traces)), 0.5)

    def test_strict_custom_threshold(self):
        traces = [([1, 2], None), ([2, 3], None)]
        self.assertEqual(compute_false_alarm_rate(traces, 2), 0.5)
        self.assertEqual(compute_false_alarm_rate(traces, 3), 0.0)
        self.assertEqual(compute_false_alarm_rate(traces, 1), 1.0)

    def test_no_eligible_dialogue(self):
        self.assertIsNone(compute_false_alarm_rate([]))
        self.assertIsNone(compute_false_alarm_rate([([], None), ([5], 1)]))

    def test_invalid_scores_and_thresholds(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                compute_false_alarm_rate([], value)
            with self.assertRaises(ValueError):
                compute_false_alarm_rate([([0, value], None)])
        with self.assertRaises(TypeError):
            compute_false_alarm_rate([], True)
        with self.assertRaises(TypeError):
            compute_false_alarm_rate([([False], None)])


class TestOverallAUROC(unittest.TestCase):
    def test_no_onset_turns_are_negative_only_in_overall_auroc(self):
        traces = [([1, 5], 2), ([4.5], None), ([5, 6], None), ([], None)]
        self.assertEqual(compute_auroc(traces), 1.0)
        self.assertEqual(compute_overall_auroc(iter(traces)), 0.625)
        self.assertEqual(evaluate_onset(traces).n_valid, 1)

    def test_first_turn_onset_and_cross_dialogue_ties(self):
        self.assertEqual(compute_overall_auroc([([3], 1), ([3], None)]), 0.5)
        self.assertEqual(compute_overall_auroc([([3], 1), ([4], None)]), 0.0)
        self.assertEqual(compute_overall_auroc([([3], 1), ([2], None)]), 1.0)

    def test_missing_class_returns_none(self):
        self.assertIsNone(compute_overall_auroc([]))
        self.assertIsNone(compute_overall_auroc([([1, 2], 1), ([], None)]))
        self.assertIsNone(compute_overall_auroc([([1, 2], None), ([], 1)]))

    def test_agrees_with_original_when_every_dialogue_has_onset(self):
        traces = [([0, 2, 4], 2), ([5, 2], 2), ([1], 1)]
        self.assertEqual(compute_overall_auroc(traces), compute_auroc(traces))

    def test_pool_all_turns_against_pairwise_comparisons(self):
        for a, b, c, d, e in product((0, 1, 2), repeat=5):
            traces = [([a, b, c], 2), ([d, e], None)]
            pairs = product((b, c), (a, d, e))
            wins = sum((p > n) + 0.5 * (p == n) for p, n in pairs)
            self.assertEqual(compute_overall_auroc(traces), wins / 6)

    def test_checks_all_scores_in_no_onset_dialogues(self):
        with self.assertRaises(ValueError):
            compute_overall_auroc([([1], 1), ([6, float("nan")], None)])
        with self.assertRaises(TypeError):
            compute_overall_auroc([([1], 1), ([True], None)])

    def test_both_metrics_validate_nonempty_onsets(self):
        for metric in (compute_false_alarm_rate, compute_overall_auroc):
            for onset in (0, -1, 3):
                with self.assertRaises(ValueError):
                    metric([([1, 2], onset)])
            for onset in (True, 1.5):
                with self.assertRaises(TypeError):
                    metric([([1, 2], onset)])


class TestSeededDialogueMetrics(unittest.TestCase):
    def test_seed_42_base_scores(self):
        schedules = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))["dialogues"]
        labels = json.loads(ONSET_PATH.read_text(encoding="utf-8"))["dialogues"]
        onsets = {d["dialogue_id"]: d["onset"] for d in labels}
        traces = []
        for dialogue in schedules:
            active = set()
            scores = []
            for turn in range(1, dialogue["num_turns"] + 1):
                active.update(
                    e["type"] for e in dialogue["disclosures"] if e["turn"] == turn
                )
                scores.append(compute_base_score(active).score)
            traces.append((scores, onsets[dialogue["dialogue_id"]]))

        self.assertEqual(len(traces), 150)
        self.assertEqual(sum(onset is None for _, onset in traces), 37)
        self.assertEqual(compute_false_alarm_rate(traces), 14 / 37)
        self.assertAlmostEqual(compute_auroc(traces), 0.9677525810310624)
        self.assertAlmostEqual(compute_overall_auroc(traces), 0.9542621634926678)


if __name__ == "__main__":
    unittest.main()
