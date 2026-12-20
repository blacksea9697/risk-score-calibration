"""Regression checks for data partitioning and calibration."""

import hashlib
import random
import unittest
from unittest.mock import patch

from calibration import (
    DialogueSplit,
    compute_entropy_weights,
    fit_training_statistics,
    random_search,
    sample_weights,
    select_threshold,
    split_dialogues,
)
from metrics import OnsetMetrics, compute_auroc, evaluate_onset
from scoring import BASE_WEIGHTS, compute_calibrated_score


class TestEntropyWeights(unittest.TestCase):
    def test_uniform_distributions_and_missing_types(self):
        # The entropies ln(2), ln(4), ln(8) are equally spaced.
        rows = [
            [("LOC", i % 2), ("ORG", i % 4), ("SCHOOL", i), ("AGE", 32)]
            for i in range(8)
        ]
        expected = dict(BASE_WEIGHTS, LOCATION=0.5, ORG=2.25, SCHOOL=4.0)
        self.assertEqual(compute_entropy_weights(rows), expected)
        self.assertEqual(compute_entropy_weights(reversed(rows)), expected)

    def test_empirical_probabilities_and_rounding(self):
        # Entropies in nats: 0.562335 (3:1), 0.693147 (2:2), 1.386294.
        rows = [
            [("AGE", age), ("LOC", i % 2), ("SCHOOL", i)]
            for i, age in enumerate([20, 20, 20, 30])
        ]
        expected = dict(BASE_WEIGHTS, AGE=0.5, LOCATION=1.056, SCHOOL=4.0)
        self.assertEqual(compute_entropy_weights(rows), expected)

    def test_normalization_and_latest_value_per_person(self):
        rows = [
            [("LOC", "old"), ("location", " A "), ("AGE", 32), ("ORG", "X")],
            [("LOC", "a"), ("AGE_BAND", " 32 "), ("ORG", "Y")],
            [("LOC", "B"), ("AGE", 33), ("ORG", "Z")],
            [("LOC", "b"), ("AGE", "33"), ("ORG", "W")],
        ]
        expected = dict(BASE_WEIGHTS, LOCATION=0.5, AGE=0.5, ORG=4.0)
        self.assertEqual(compute_entropy_weights(iter(row) for row in rows), expected)

    def test_empty_training_data(self):
        self.assertEqual(compute_entropy_weights([]), BASE_WEIGHTS)
        self.assertEqual(compute_entropy_weights([[], []]), BASE_WEIGHTS)

    def test_constant_types(self):
        rows = [[("DOB", "A"), ("AGE", 32)]] * 3
        self.assertEqual(compute_entropy_weights(rows), BASE_WEIGHTS)

    def test_one_positive_entropy(self):
        rows = [[("LOC", city), ("AGE", 32)] for city in ("A", "B", "C")]
        self.assertEqual(compute_entropy_weights(rows), BASE_WEIGHTS)

    def test_equal_entropies_with_different_sample_sizes(self):
        # Both types have proportions 1/3 and 2/3.
        rows = [
            [("LOC", "A"), ("ORG", "X")],
            [("LOC", "B"), ("ORG", "Y")],
            [("LOC", "B"), ("ORG", "Y")],
            [("ORG", "X")], [("ORG", "Y")], [("ORG", "Y")],
        ]
        self.assertEqual(compute_entropy_weights(rows), BASE_WEIGHTS)

    def test_results_do_not_share_state(self):
        first = compute_entropy_weights([])
        self.assertIsNot(first, BASE_WEIGHTS)
        first["DOB"] = 0.0
        self.assertEqual(compute_entropy_weights([])["DOB"], 3.0)
        self.assertEqual(BASE_WEIGHTS["DOB"], 3.0)

    def test_scoring_applies_sensitivity_after_calibration(self):
        rows = [[("LOC", i % 2), ("SCHOOL", i)] for i in range(4)]
        weights = compute_entropy_weights(rows)
        # LOCATION has a sensitivity floor of 1.0, and two types add 0.5.
        result = compute_calibrated_score(rows[0], id_weights=weights)
        self.assertEqual(result, (5.5, True))

    def test_invalid_evidence(self):
        with self.assertRaises(ValueError):
            compute_entropy_weights([[("UNKNOWN", "A")]])
        with self.assertRaises(ValueError):
            compute_entropy_weights([[("LOC", " ")]])
        with self.assertRaises(TypeError):
            compute_entropy_weights([[("AGE", True)]])


class TestDialogueSplit(unittest.TestCase):
    def test_disjoint_and_complete(self):
        ids = [f"d{i}" for i in range(20)]
        split = split_dialogues(iter(ids))
        self.assertEqual(tuple(map(len, split)), (12, 4, 4))
        self.assertCountEqual(split.train + split.calibration + split.test, ids)

    def test_reproducible_without_mutating_inputs_or_global_rng(self):
        ids = [f"d{i}" for i in range(20)]
        original = ids.copy()
        state = random.getstate()
        split = split_dialogues(ids)
        self.assertEqual(split, split_dialogues(reversed(ids), seed=42))
        self.assertNotEqual(set(split.train), set(split_dialogues(ids, seed=7).train))
        self.assertEqual(ids, original)
        self.assertEqual(random.getstate(), state)

    def test_group_members_stay_together(self):
        groups = {"a1": "A", "a2": "A", "b": "B", "c1": "C", "c2": "C"}
        split = split_dialogues(groups, group_ids=groups)
        self.assertEqual(split, split_dialogues(reversed(groups), group_ids=groups))
        members = split.train + split.calibration + split.test
        self.assertCountEqual(members, list(groups))
        self.assertEqual([len({groups[k] for k in part}) for part in split], [1, 1, 1])

    def test_three_is_the_minimum_number_of_groups(self):
        split = split_dialogues(["a", "b", "c"])
        self.assertEqual(tuple(map(len, split)), (1, 1, 1))
        for ids in ([], ["a"], ["a", "b"]):
            with self.assertRaises(ValueError):
                split_dialogues(ids)
        with self.assertRaises(ValueError):
            split_dialogues(["a", "b", "c"], group_ids={"a": "A", "b": "A", "c": "C"})

    def test_rejects_duplicate_or_invalid_ids(self):
        for key in ("a", "", " b", " "):
            with self.assertRaises(ValueError):
                split_dialogues(["a", "b", "c", key])
        with self.assertRaises(TypeError):
            split_dialogues("abc")
        with self.assertRaises(TypeError):
            split_dialogues(["a", "b", "c", 1])

    def test_invalid_group_or_seed(self):
        ids = ["a", "b", "c"]
        for groups in ({"a": "A", "b": "B"}, {"a": "A", "b": "B", "c": ""}):
            with self.assertRaises(ValueError):
                split_dialogues(ids, group_ids=groups)
        for seed in (None, True, 1.5):
            with self.assertRaises(TypeError):
                split_dialogues(ids, seed=seed)


class TestTrainingStatistics(unittest.TestCase):
    def setUp(self):
        self.split = split_dialogues([f"d{i}" for i in range(10)])
        self.train = {
            key: [("LOC", i % 2), ("SCHOOL", i)]
            for i, key in enumerate(self.split.train)
        }

    def test_fits_both_estimators_from_training_streams_only(self):
        streams = {key: iter(pairs) for key, pairs in self.train.items()}
        stats = fit_training_statistics(self.split, streams)
        expected = dict(BASE_WEIGHTS, LOCATION=0.5, SCHOOL=4.0)
        self.assertEqual(stats.entropy_weights, expected)
        self.assertEqual(stats.rarity.get("LOCATION", 0), 0.5)
        self.assertAlmostEqual(stats.rarity.get("SCHOOL", 2), 5 / 6)

    def test_holdout_changes_do_not_affect_training(self):
        evidence = self.train.copy()
        original = fit_training_statistics(self.split, evidence)
        for part in (self.split.calibration, self.split.test):
            for i, key in enumerate(part):
                evidence[key] = [("AGE", i), ("LOC", "held out"), ("SCHOOL", 0)]
            fitted = fit_training_statistics(self.split, evidence)
            self.assertEqual(fitted.entropy_weights, original.entropy_weights)
            self.assertFalse(fitted.rarity.get_details("LOC", "held out").observed)
            self.assertEqual(
                fitted.rarity.get("SCHOOL", 0), original.rarity.get("SCHOOL", 0)
            )

    def test_latest_evidence_per_dialogue(self):
        rows = self.train.copy()
        key = self.split.train[0]
        rows[key] = [("location", "old")] + rows[key]
        stats = fit_training_statistics(self.split, rows)
        self.assertFalse(stats.rarity.get_details("LOC", "old").observed)
        self.assertEqual(stats.rarity.get("LOC", 0), 0.5)

    def test_rejects_manual_overlap_before_fitting(self):
        for split in (
            DialogueSplit(("a",), ("b",), ("a",)),
            DialogueSplit(("a",), ("b",), ("b",)),
            DialogueSplit((), ("b",), ("c",)),
        ):
            with self.assertRaises(ValueError):
                fit_training_statistics(split, {})

    def test_requires_every_training_record(self):
        with self.assertRaises(KeyError):
            fit_training_statistics(self.split, {})


class TestSelectThreshold(unittest.TestCase):
    def test_ow_at_5_precedes_coverage(self):
        # Raising the threshold loses one dialogue but gains two on-time alarms.
        late = ([0] + [1] * 7 + [2], 9)
        traces = [late, late, ([0, 1], 2)]
        choice = select_threshold(traces, baseline_ow_at_5=0.0)
        self.assertEqual(choice.threshold, 1)
        self.assertEqual(choice.metrics.ow_at_5, 2 / 3)
        self.assertEqual(choice.metrics.coverage, 2 / 3)

    def test_coverage_precedes_mae(self):
        # Both candidates hit one window. At 1, the missed alarm lowers MAE.
        traces = [([0] + [1] * 7 + [2], 9), ([0, 1], 2)]
        choice = select_threshold(traces, baseline_ow_at_5=0.5)
        self.assertEqual(choice.threshold, 0)
        self.assertEqual(choice.metrics, OnsetMetrics(2, 0.5, 1.0, 3.5, 0.5))

    def test_mae_breaks_tie_and_threshold_is_strict(self):
        traces = [([0, 4.5, 5], 3)]
        choice = select_threshold(traces, baseline_ow_at_5=1.0)
        self.assertEqual(choice.threshold, 4.5)
        self.assertEqual(choice.metrics.mae, 0.0)

    def test_lower_threshold_breaks_remaining_tie(self):
        # Alarm at turn 2 or 4, both one turn away from onset.
        choice = select_threshold([([0, 1, 1, 2], 3)], baseline_ow_at_5=1.0)
        self.assertEqual(choice.threshold, 0.0)
        self.assertEqual(choice.metrics.mae, 1.0)

    def test_preserves_close_score_boundaries(self):
        scores = [0, 4.500001, 4.500002, 4.500003]
        choice = select_threshold([(scores, 3)], baseline_ow_at_5=1.0)
        self.assertEqual(choice.threshold, 4.500001)
        self.assertEqual(choice.metrics.mae, 0.0)

    def test_positive_start_and_zero_score(self):
        first = select_threshold([([3, 3], 1)], baseline_ow_at_5=1.0)
        self.assertEqual(first.threshold, 0.0)
        self.assertEqual(first.metrics.coverage, 1.0)
        self.assertIsNone(select_threshold([([0], 1)], baseline_ow_at_5=1.0))
        missed = select_threshold([([0], 1)], baseline_ow_at_5=0.0)
        self.assertIsNone(missed.metrics.mae)
        self.assertEqual(missed.metrics.coverage, 0.0)

    def test_floor_is_inclusive_at_rounding_boundary(self):
        traces = [([1], 1)] * 19 + [([0], 1)] * 34
        choice = select_threshold(traces, baseline_ow_at_5=20 / 53)
        self.assertEqual(choice.metrics.ow_at_5, 19 / 53)

    def test_no_fallback_below_the_required_rate(self):
        # A 0.76 baseline requires 37 of 50 dialogues within the window.
        missed = ([0], 1)
        hit = ([1], 1)
        traces = [hit] * 36 + [missed] * 14
        self.assertIsNone(select_threshold(traces, baseline_ow_at_5=0.76))
        traces[-1] = hit
        choice = select_threshold(traces, baseline_ow_at_5=0.76)
        self.assertEqual(choice.metrics.ow_at_5, 37 / 50)

    def test_skips_ineligible_dialogues_and_handles_generators(self):
        traces = [([1, 4], 2), ([], 1), ([3], None), ([0, 4], 2)]
        choice = select_threshold(iter(traces), baseline_ow_at_5=1.0)
        self.assertEqual(choice.threshold, 1)
        self.assertEqual(choice.metrics.n_valid, 2)
        reversed_choice = select_threshold(reversed(traces), baseline_ow_at_5=1.0)
        self.assertEqual(choice, reversed_choice)
        self.assertIsNone(select_threshold(traces[1:3], baseline_ow_at_5=0.0))
        self.assertIsNone(select_threshold([], baseline_ow_at_5=0.0))

    def test_no_auroc_or_repeated_candidates(self):
        traces = [([0, 0, 2, 2, 5], 3), ([7], None)]
        with patch("metrics.compute_auroc") as auroc, patch(
            "calibration.evaluate_onset", wraps=evaluate_onset
        ) as evaluate:
            select_threshold(traces, baseline_ow_at_5=1.0)
            auroc.assert_not_called()
            checked = [call.args[1] for call in evaluate.call_args_list]
            self.assertCountEqual(checked, [0, 2, 5])

    def test_invalid_baseline(self):
        for value in (-0.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                select_threshold([], baseline_ow_at_5=value)
        for value in (True, "1", None):
            with self.assertRaises(TypeError):
                select_threshold([], baseline_ow_at_5=value)

    def test_invalid_scores_and_onsets(self):
        for value in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                select_threshold([([5, value], 1)], baseline_ow_at_5=0.5)
        with self.assertRaises(TypeError):
            select_threshold([([False, 5], 1)], baseline_ow_at_5=0.5)
        with self.assertRaises(ValueError):
            select_threshold([([5], 2)], baseline_ow_at_5=0.5)


class TestSampleWeights(unittest.TestCase):
    labels = ("DOB", "ZIP5", "LOCATION", "OCCUPATION", "ORG", "SCHOOL", "AGE")

    def test_full_seeded_sequence(self):
        candidates = sample_weights()
        self.assertEqual(len(candidates), 1_000)
        self.assertEqual(tuple(candidates[0].values()), (3, 1.5, 3.5, 0.5, 1, 1, 3))
        # Encode each half-point weight in one byte, in candidate and label order.
        encoded = bytes(int(2 * row[k]) for row in candidates for k in self.labels)
        self.assertEqual(
            hashlib.sha256(encoded).hexdigest(),
            "5db0afb0e0d540b619c03365cf0c5fb4534c0380657b17690b776330a5826b59",
        )

    def test_labels_and_levels(self):
        levels = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0}
        self.assertEqual(set(self.labels), set(BASE_WEIGHTS))
        for row in sample_weights():
            self.assertEqual(tuple(row), self.labels)
            self.assertTrue(set(row.values()) <= levels)

    def test_default_candidates_are_distinct(self):
        rows = sample_weights(count=1_000, seed=7)
        self.assertEqual(len({tuple(row.values()) for row in rows}), 1_000)

    def test_repeatable_prefix_and_local_random_state(self):
        state = random.getstate()
        prefix = sample_weights(10)
        self.assertEqual(prefix, sample_weights(100, seed=7)[:10])
        self.assertEqual(prefix, sample_weights(10))
        self.assertNotEqual(prefix, sample_weights(10, seed=42))
        self.assertEqual(random.getstate(), state)

    def test_independent_weight_mappings(self):
        first, second = sample_weights(2)
        first["DOB"] = 0.0
        self.assertNotEqual(second["DOB"], 0.0)
        self.assertEqual(sample_weights(1)[0]["DOB"], 3.0)

    def test_empty_and_invalid_counts(self):
        self.assertEqual(sample_weights(0), [])
        with self.assertRaises(ValueError):
            sample_weights(-1)
        for value in (True, 1.5, "2", None):
            with self.assertRaises(TypeError):
                sample_weights(value)

    def test_invalid_seed(self):
        for seed in (False, 7.0, "7", None):
            with self.assertRaises(TypeError):
                sample_weights(1, seed=seed)


class TestRandomSearch(unittest.TestCase):
    def setUp(self):
        self.split = DialogueSplit(("train",), ("a", "b"), ("test",))
        self.dialogues = {
            "a": self.dialogue("DOB", "DOB ZIP5", 7),
            "b": self.dialogue("DOB LOCATION", "DOB LOCATION", 2),
        }

    @staticmethod
    def dialogue(before, after, onset, positive_turns=1):
        def turn(labels):
            return [(label, "value") for label in labels.split()]

        turns = [turn(before)] * (onset - 1) + [turn(after)] * positive_turns
        return turns, onset

    def test_each_candidate_has_its_own_threshold(self):
        first = random_search(self.split, self.dialogues, count=1)
        winner = random_search(self.split, self.dialogues, count=2)
        self.assertEqual((first.threshold, first.auroc), (3.0, 25 / 28))
        self.assertEqual((winner.threshold, winner.auroc), (0.5, 27 / 28))
        self.assertEqual(winner.candidate_number, 2)
        self.assertEqual(winner.weights, sample_weights(2)[1])
        self.assertEqual(winner.baseline_ow_at_5, 1.0)
        self.assertEqual(winner.metrics, OnsetMetrics(2, 1.0, 1.0, 0.5, 0.0))

    def test_exactly_nineteen_of_twenty_baseline_hits_qualify(self):
        ids = tuple(str(i) for i in range(20))
        split = self.split._replace(calibration=ids)
        dialogues = {key: self.dialogue("", "DOB ZIP5", 2) for key in ids}
        # The draw scores the first six turns above the onset score here.
        miss = self.dialogue("LOCATION AGE", "DOB ORG", 7)
        dialogues["0"] = miss
        winner = random_search(split, dialogues, count=1)
        self.assertEqual(winner.baseline_ow_at_5, 1.0)
        self.assertEqual(winner.metrics.ow_at_5, 0.95)
        dialogues["1"] = miss
        self.assertIsNone(random_search(split, dialogues, count=1))

    def floor_example(self):
        split = self.split._replace(calibration=("a", "b", "c"))
        dialogues = {
            "a": self.dialogue("ORG AGE", "ZIP5 LOCATION", 7),
            "b": self.dialogue("", "DOB OCCUPATION", 2),
            "c": self.dialogue("LOCATION", "ZIP5", 7),
        }
        return split, dialogues

    def test_higher_auroc_cannot_bypass_floor(self):
        split, dialogues = self.floor_example()
        # Draw 1 has AUROC 8/13 but hits only one of three windows.
        self.assertIsNone(random_search(split, dialogues, count=1))
        winner = random_search(split, dialogues, count=2)
        self.assertEqual(winner.candidate_number, 2)
        self.assertEqual(winner.baseline_ow_at_5, 2 / 3)
        self.assertEqual(winner.metrics.ow_at_5, 2 / 3)
        self.assertEqual((winner.threshold, winner.auroc), (1.0, 7 / 13))

    def test_default_search_reaches_first_perfect_draw(self):
        split, dialogues = self.floor_example()
        winner = random_search(split, dialogues)
        self.assertEqual(winner.candidate_number, 43)
        self.assertEqual(winner.weights, sample_weights(43)[-1])
        self.assertEqual((winner.threshold, winner.auroc), (3.5, 1.0))
        self.assertEqual(winner.metrics, OnsetMetrics(3, 1.0, 1.0, 0.0, 0.0))

    def test_auroc_ranks_qualifying_candidates(self):
        split = self.split._replace(calibration=("a", "b", "c"))
        dialogues = {
            "a": self.dialogue("DOB", "ZIP5 SCHOOL", 7),
            "b": self.dialogue("", "SCHOOL AGE", 2),
            "c": self.dialogue("SCHOOL", "DOB ZIP5", 2, 4),
        }
        # Draw 2 hits all windows but has lower AUROC (44/48).
        winner = random_search(split, dialogues, count=2)
        self.assertEqual(winner.candidate_number, 1)
        self.assertEqual(winner.metrics.ow_at_5, 2 / 3)
        self.assertEqual(winner.auroc, 45 / 48)

    def test_equal_auroc_keeps_first_draw_even_with_higher_threshold(self):
        split = self.split._replace(calibration=("a",))
        winner = random_search(split, self.dialogues, count=2)
        self.assertEqual((winner.auroc, winner.threshold), (1.0, 3.0))
        self.assertEqual(winner.candidate_number, 1)

    def test_only_calibration_ids_are_read_and_streams_are_replayed(self):
        expected = random_search(self.split, self.dialogues, count=10, seed=42)
        streams = {
            key: (map(iter, turns), onset)
            for key, (turns, onset) in self.dialogues.items()
        }
        actual = random_search(self.split, streams, count=10, seed=42)
        self.assertEqual(actual, expected)
        draws = sample_weights(10, seed=42)
        self.assertEqual(actual.weights, draws[actual.candidate_number - 1])

    def test_one_auroc_call_per_eligible_draw(self):
        with patch("calibration.compute_auroc", wraps=compute_auroc) as auroc:
            random_search(self.split, self.dialogues, count=2)
            self.assertEqual(auroc.call_count, 2)
            # Both draws miss at least one required window.
            failed = {
                "a": self.dialogue("ZIP5 AGE", "DOB SCHOOL", 7),
                "b": self.dialogue("", "DOB OCCUPATION", 2),
            }
            self.assertIsNone(random_search(self.split, failed, count=2))
            self.assertEqual(auroc.call_count, 2)

    def test_undefined_auroc_is_skipped_but_zero_is_valid(self):
        dialogues = {"a": self.dialogue("", "DOB", 1), "b": ([], None)}
        self.assertIsNone(random_search(self.split, dialogues, count=2))
        dialogues["a"] = self.dialogue("DOB", "", 2)
        self.assertEqual(random_search(self.split, dialogues, count=2).auroc, 0.0)

    def test_empty_and_unannotated_dialogues(self):
        dialogues = {"a": ([], 1), "b": ([[]], None)}
        self.assertIsNone(random_search(self.split, dialogues, count=2))
        self.assertIsNone(random_search(self.split, self.dialogues, count=0))

    def test_invalid_partition_and_missing_calibration_id(self):
        for other in ("train", "test", "a"):
            split = self.split._replace(calibration=("a", other))
            with self.assertRaises(ValueError):
                random_search(split, self.dialogues, count=1)
        with self.assertRaises(KeyError):
            random_search(self.split, {"a": self.dialogues["a"]}, count=1)

    def test_invalid_onset_and_sampling_arguments(self):
        self.dialogues["a"] = ([[]], 2)
        with self.assertRaises(ValueError):
            random_search(self.split, self.dialogues, count=1)
        with self.assertRaises(ValueError):
            random_search(self.split, self.dialogues, count=-1)
        with self.assertRaises(TypeError):
            random_search(self.split, self.dialogues, count=1, seed=True)


class TestRandomSearchWithRarity(unittest.TestCase):
    def setUp(self):
        self.split = DialogueSplit(("t1", "t2"), ("c",), ("test",))
        training = {
            "t1": [("DOB", "d"), ("LOC", "A")],
            "t2": [("DOB", "x"), ("LOC", "B")],
        }
        self.rarity = fit_training_statistics(self.split, training).rarity
        # Fixed IPP stays at 4.5 for six turns and first crosses at turn 7.
        early = [("DOB", "d"), ("AGE", 32)]
        self.turns = [early] * 6 + [
            [("DOB", "d"), ("LOC", "A")],
            [("DOB", "d"), ("ROLE", "teacher")],
        ]
        self.dialogues = {"c": (self.turns, 7)}

    def test_default_strength_changes_eligibility_and_winner(self):
        plain = random_search(self.split, self.dialogues, count=2)
        self.assertEqual(
            (plain.candidate_number, plain.threshold, plain.auroc), (1, 6.5, 0.5)
        )
        best = random_search(self.split, self.dialogues, count=2, rarity=self.rarity)
        # Draw 2 scores 2.025 before onset, then 2.075 and 2.025.
        # One positive beats every negative and the other ties them all.
        self.assertEqual(best.candidate_number, 2)
        self.assertEqual(best.weights, sample_weights(2)[1])
        self.assertAlmostEqual(best.threshold, 2.025)
        self.assertEqual(best.auroc, 0.75)
        self.assertEqual(best.metrics, OnsetMetrics(1, 1.0, 1.0, 0.0, 0.0))
        self.assertEqual(best.baseline_ow_at_5, 1.0)

    def test_custom_strength_replays_with_winning_weights(self):
        best = random_search(
            self.split, self.dialogues, count=2, rarity=self.rarity, strength=0.2
        )
        self.assertAlmostEqual(best.threshold, 2.05)
        scores = [
            compute_calibrated_score(
                turn, id_weights=best.weights, rarity=self.rarity, strength=0.2
            ).score
            for turn in self.turns
        ]
        self.assertEqual(best.metrics, evaluate_onset([(scores, 7)], best.threshold))
        self.assertEqual(best.auroc, compute_auroc([(scores, 7)]))

    def test_zero_strength_and_missing_estimator_preserve_search(self):
        expected = random_search(self.split, self.dialogues, count=10)
        zero = random_search(
            self.split, self.dialogues, count=10, rarity=self.rarity, strength=0
        )
        self.assertEqual(zero, expected)
        self.assertEqual(
            random_search(self.split, self.dialogues, count=10, strength=0.5),
            expected,
        )

    def test_unseen_values_preserve_search(self):
        unseen = fit_training_statistics(
            self.split, {"t1": [("DOB", "y")], "t2": [("DOB", "z")]}
        ).rarity
        self.assertEqual(
            random_search(self.split, self.dialogues, count=10, rarity=unseen),
            random_search(self.split, self.dialogues, count=10),
        )

    def test_equal_adjusted_auroc_keeps_first_draw(self):
        dialogues = {"c": (self.turns[:7], 7)}
        best = random_search(self.split, dialogues, count=2, rarity=self.rarity)
        self.assertEqual(best.candidate_number, 1)
        self.assertAlmostEqual(best.threshold, 6.65)
        self.assertEqual(best.auroc, 1.0)

    def test_no_adjusted_candidate_meets_baseline_floor(self):
        dialogues = {"c": (self.turns[:6] + self.turns[7:], 7)}
        self.assertIsNone(
            random_search(self.split, dialogues, count=2, rarity=self.rarity)
        )

    def test_invalid_strength_even_without_candidates(self):
        for value in (True, "0.1", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                random_search(self.split, {}, count=0, strength=value)
        for value in (-0.1, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                random_search(self.split, {}, count=0, strength=value)


if __name__ == "__main__":
    unittest.main()
