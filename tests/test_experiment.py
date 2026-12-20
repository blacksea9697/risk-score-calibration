"""Regression tests for synthetic data, training, calibration and evaluation."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from examples.generate_dataset import ONSET_PATH, ROSTER_PATH, SCHEDULE_PATH
from experiment import (
    calibrate_conditions,
    evaluate_conditions,
    expand_dialogue,
    load_dataset,
    prepare_dataset,
    prepare_training,
    run_experiment,
)
from metrics import OnsetMetrics
from scoring import BASE_WEIGHTS, compute_base_score


class TestExpandDialogue(unittest.TestCase):
    def test_repeated_and_simultaneous_events_in_chronological_order(self):
        dialogue = {
            "num_turns": 4,
            "disclosures": [
                {"turn": 4, "type": "AGE", "value": 31},
                {"turn": 2, "type": "AGE", "value": 30},
                {"turn": 2, "type": "SCHOOL", "value": "A"},
                {"turn": 3, "type": "SCHOOL", "value": "A"},
            ],
        }
        turns = expand_dialogue(dialogue)
        first = (("AGE", 30), ("SCHOOL", "A"))
        self.assertEqual(turns, ((), first, first, (("AGE", 31), ("SCHOOL", "A"))))
        self.assertEqual(expand_dialogue({"num_turns": 2, "disclosures": []}), ((), ()))

    def test_future_values_and_extra_metadata_cannot_change_earlier_turns(self):
        d = {
            "num_turns": 4,
            "disclosures": [
                {"turn": 1, "type": "AGE", "value": 25},
                {"turn": 4, "type": "ORG", "value": "A"},
            ],
        }
        original = expand_dialogue(d)
        d["disclosures"][1]["value"] = "B"
        d.update(onset=1, candidate_counts=[1] * 4, person_id="P999")
        changed = expand_dialogue(d)
        self.assertEqual(original[:3], changed[:3])
        self.assertNotEqual(original[3], changed[3])
        d["disclosures"].pop()
        self.assertEqual(original[:3], expand_dialogue(d)[:3])

    def test_invalid_lengths_and_one_based_turns(self):
        for length in (False, 0, -1, 1.5):
            with self.subTest(length=length), self.assertRaises(ValueError):
                expand_dialogue({"num_turns": length, "disclosures": []})
        for t in (True, 0, 3, 1.5):
            event = {"turn": t, "type": "AGE", "value": 30}
            with self.subTest(turn=t), self.assertRaises(ValueError):
                expand_dialogue({"num_turns": 2, "disclosures": [event]})

    def test_only_known_attributes_and_typed_values(self):
        for key, value in (
            ("person_id", "P001"), ("AGE", True), ("AGE", "30"),
            ("ZIP5", 12345), ("ORG", " "), ("DOB", None),
        ):
            event = {"turn": 1, "type": key, "value": value}
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                expand_dialogue({"num_turns": 1, "disclosures": [event]})


class TestExperimentDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))["roster"]
        schedule_data = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
        cls.schedules = schedule_data["dialogues"]
        cls.labels = json.loads(ONSET_PATH.read_text(encoding="utf-8"))["dialogues"]
        cls.dataset = load_dataset()

    def test_seeded_dataset_and_separate_evidence_streams(self):
        data = self.dataset
        self.assertEqual(len(data.group_ids), 150)
        self.assertEqual(len(set(data.group_ids.values())), 150)
        self.assertEqual(sum(map(len, data.evidence_by_id.values())), 520)
        self.assertEqual(sum(len(t) for t, _ in data.dialogues_by_id.values()), 2700)
        self.assertEqual(sum(o is None for _, o in data.dialogues_by_id.values()), 37)
        for d in self.schedules:
            key = d["dialogue_id"]
            self.assertEqual(data.group_ids[key], d["person_id"])
            self.assertEqual(
                data.evidence_by_id[key],
                tuple((e["type"], e["value"]) for e in d["disclosures"]),
            )

    def test_every_turn_against_independent_prefix_filter(self):
        for d in self.schedules:
            key = d["dialogue_id"]
            turns, _ = self.dataset.dialogues_by_id[key]
            self.assertEqual(len(turns), d["num_turns"])
            for t, observed in enumerate(turns, 1):
                expected = {
                    e["type"]: e["value"] for e in d["disclosures"] if e["turn"] <= t
                }
                self.assertEqual(observed, tuple(expected.items()), (key, t))

    def test_quiet_prefix_and_no_onset(self):
        turns, onset = self.dataset.dialogues_by_id["D001"]
        self.assertIsNone(onset)
        self.assertEqual(turns[:13], ((),) * 13)
        self.assertEqual(len(turns[13]), 1)
        self.assertEqual(len(turns[21]), 2)
        self.assertEqual(self.dataset.candidate_counts_by_id["D001"][-1], 4)

    def test_birth_date_appears_exactly_on_turn_eight(self):
        turns, onset = self.dataset.dialogues_by_id["D003"]
        self.assertEqual(onset, 8)
        self.assertEqual(set(dict(turns[6])), {"ZIP5", "SCHOOL"})
        self.assertEqual(dict(turns[7])["DOB"], "2000-02-22")
        self.assertNotIn("OCCUPATION", dict(turns[8]))
        self.assertIn("OCCUPATION", dict(turns[9]))
        self.assertEqual(self.dataset.candidate_counts_by_id["D003"][6:8], (3, 1))

    def test_join_by_id_and_sort_events_without_mutating_inputs(self):
        schedules = deepcopy(self.schedules)
        schedules[2]["disclosures"].reverse()
        before = deepcopy(schedules)
        loaded = prepare_dataset(self.roster[::-1], schedules, self.labels[::-1])
        self.assertEqual(loaded, self.dataset)
        self.assertEqual(schedules, before)

    def test_duplicate_ids_rejected_before_indexing(self):
        for i in range(3):
            args = [self.roster, self.schedules, self.labels]
            args[i] = args[i] + [args[i][0]]
            with self.subTest(table=i), self.assertRaises(ValueError):
                prepare_dataset(*args)

    def test_missing_or_mismatched_dialogue_ids(self):
        wrong = dict(self.labels[0], dialogue_id="missing")
        for labels in (self.labels[1:], [wrong] + self.labels[1:]):
            with self.assertRaises(ValueError):
                prepare_dataset(self.roster, self.schedules, labels)

    def test_unknown_or_mismatched_speaker(self):
        schedule, label = self.schedules[0], self.labels[0]
        with self.assertRaises(ValueError):
            prepare_dataset(self.roster, [schedule], [dict(label, person_id="P001")])
        with self.assertRaises(ValueError):
            prepare_dataset(
                self.roster,
                [dict(schedule, person_id="unknown")],
                [dict(label, person_id="unknown")],
            )

    def test_corrupt_roster_or_disclosure(self):
        person = deepcopy(self.roster[0])
        del person["attributes"]["SCHOOL"]
        with self.assertRaises(ValueError):
            prepare_dataset([person] + self.roster[1:], self.schedules, self.labels)
        schedule = deepcopy(self.schedules[0])
        schedule["disclosures"][0]["value"] = "unknown"
        with self.assertRaises(ValueError):
            prepare_dataset(self.roster, [schedule], self.labels[:1])

    def test_rejects_truncated_stale_and_boolean_candidate_counts(self):
        label = self.labels[2]
        original = label["candidate_counts"]
        for counts in (original[:-1], [16] + original[1:], original[:-1] + [True]):
            with self.assertRaises(ValueError):
                stale = dict(label, candidate_counts=counts)
                prepare_dataset(self.roster, [self.schedules[2]], [stale])

    def test_missing_onset_is_distinct_from_explicit_no_onset(self):
        label = self.labels[0].copy()
        del label["onset"]
        with self.assertRaises(ValueError):
            prepare_dataset(self.roster, self.schedules[:1], [label])
        for onset in (None, 7, 13, True, 8.0):
            with self.subTest(onset=onset), self.assertRaises(ValueError):
                stale = dict(self.labels[2], onset=onset)
                prepare_dataset(self.roster, [self.schedules[2]], [stale])

    def test_inconsistent_metadata(self):
        docs = {
            path.name: json.loads(path.read_text(encoding="utf-8"))
            for path in (ROSTER_PATH, SCHEDULE_PATH, ONSET_PATH)
        }
        for key, value in (("seed", 43), ("roster_size", 299), ("synthetic", False)):
            changed = deepcopy(docs)
            changed[ONSET_PATH.name]["metadata"][key] = value

            def read(path, encoding):
                return json.dumps(changed[path.name])

            with patch.object(Path, "read_text", read), self.assertRaises(ValueError):
                load_dataset("example-copy")


class TestPrepareTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()
        cls.split, cls.stats = prepare_training(cls.data)
        cls.pairs = {pair for row in cls.data.evidence_by_id.values() for pair in row}

    def test_seed_42_partitions_and_training_disclosures(self):
        train, calibration, test = self.split
        self.assertEqual(tuple(map(len, self.split)), (90, 30, 30))
        self.assertCountEqual(train + calibration + test, self.data.group_ids.keys())
        self.assertEqual(sum(len(self.data.evidence_by_id[k]) for k in train), 314)
        onsets = [self.data.dialogues_by_id[k][1] for k in train]
        self.assertEqual(onsets.count(None), 18)

    def test_multiple_dialogues_per_speaker_and_custom_seed(self):
        groups = {k: f"P{i // 2}" for i, k in enumerate(self.data.group_ids)}
        data = self.data._replace(group_ids=groups)
        split = prepare_training(data, seed=7).split
        self.assertNotEqual(split, prepare_training(data, seed=42).split)
        speakers = [{groups[k] for k in part} for part in split]
        self.assertEqual([len(part) for part in speakers], [45, 15, 15])
        self.assertEqual(set.union(*speakers), set(groups.values()))

    def test_training_entropy_weights(self):
        self.assertEqual(self.stats.entropy_weights, {
            "DOB": 4.0, "ZIP5": 2.082, "LOCATION": 0.5, "OCCUPATION": 0.655,
            "ORG": 1.013, "SCHOOL": 0.993, "AGE": 2.644,
        })

    def test_rarity_for_every_disclosed_value_against_training_counts(self):
        counts = defaultdict(Counter)
        for key in self.split.train:
            for field, value in dict(self.data.evidence_by_id[key]).items():
                counts[field][value] += 1

        for field, value in self.pairs:
            freq = counts[field]
            actual = self.stats.rarity.get_details(field, value)
            if value in freq:
                expected = (freq[value] + 1) / (freq.total() + len(freq))
                self.assertAlmostEqual(actual.probability, expected, msg=(field, value))
            else:
                self.assertFalse(actual.observed, (field, value))

    def test_training_needs_no_held_out_evidence_or_targets(self):
        evidence = {k: self.data.evidence_by_id[k] for k in self.split.train}
        data = self.data._replace(
            evidence_by_id=evidence, dialogues_by_id={}, candidate_counts_by_id={}
        )
        split, stats = prepare_training(data)
        self.assertEqual(split, self.split)
        self.assertEqual(stats.entropy_weights, self.stats.entropy_weights)
        for pair in self.pairs:
            self.assertEqual(
                stats.rarity.get_details(*pair), self.stats.rarity.get_details(*pair)
            )

    def test_no_onset_training_dialogues_contribute_to_both_estimators(self):
        evidence = self.data.evidence_by_id.copy()
        for key in self.split.train:
            if self.data.dialogues_by_id[key][1] is None:
                evidence[key] = evidence[key] + (("AGE", 99),)
        changed = self.data._replace(evidence_by_id=evidence)
        stats = prepare_training(changed).statistics
        self.assertFalse(self.stats.rarity.get_details("AGE", 99).observed)
        self.assertTrue(stats.rarity.get_details("AGE", 99).observed)
        self.assertNotEqual(
            stats.entropy_weights["AGE"], self.stats.entropy_weights["AGE"]
        )


class TestCalibrateConditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()
        cls.training = prepare_training(cls.data)
        cls.results = calibrate_conditions(cls.data, cls.training)
        cls.calibration = {
            k: cls.data.dialogues_by_id[k] for k in cls.training.split.calibration
        }

    def test_baseline_and_three_rarity_variants(self):
        baseline, fixed, entropy, search = self.results
        self.assertEqual(baseline.weights, BASE_WEIGHTS)
        self.assertEqual(baseline.strength, 0.0)
        self.assertEqual(baseline.threshold, 4.5)
        self.assertEqual(fixed.weights, BASE_WEIGHTS)
        self.assertEqual(entropy.weights, self.training.statistics.entropy_weights)
        for condition in (fixed, entropy, search):
            self.assertEqual(condition.strength, 0.10)

    def test_full_precision_thresholds_and_calibration_metrics(self):
        self.assertEqual(len(self.calibration), 30)
        self.assertEqual(sum(o is None for _, o in self.calibration.values()), 12)
        expected = (
            (4.5, 16 / 18, 0.9679834342147181),
            (4.731818181818182, 16 / 18, 0.9671471806307741),
            (4.481531282051282, 16 / 18, 0.9859827970691303),
            (4.870434227330779, 11 / 18, 0.9928719337368589),
        )
        for condition, (threshold, mae, auroc) in zip(self.results, expected):
            self.assertEqual(condition.threshold, threshold)
            self.assertEqual(condition.metrics, OnsetMetrics(18, 1.0, 1.0, mae, 0.0))
            self.assertAlmostEqual(condition.auroc, auroc)

    def test_seeded_winner_and_weights(self):
        winner = self.results.search
        self.assertEqual(winner.candidate_number, 563)
        self.assertEqual(winner.weights, {
            "DOB": 3.5, "ZIP5": 1.0, "LOCATION": 1.0, "OCCUPATION": 3.0,
            "ORG": 1.0, "SCHOOL": 1.0, "AGE": 2.0,
        })

    def test_only_calibration_records_are_needed_after_training(self):
        limited = self.data._replace(
            group_ids={}, evidence_by_id={}, dialogues_by_id=self.calibration,
            candidate_counts_by_id={},
        )
        expected = calibrate_conditions(self.data, self.training, count=10)
        self.assertEqual(
            calibrate_conditions(limited, self.training, count=10), expected
        )

    def test_no_onset_turns_do_not_influence_selection(self):
        changed = self.calibration.copy()
        high_risk = (("DOB", "a"), ("ZIP5", "b"))
        for key, (_, onset) in self.calibration.items():
            if onset is None:
                changed[key] = ((high_risk,) * 10, None)
        data = self.data._replace(dialogues_by_id=changed)
        self.assertEqual(
            calibrate_conditions(data, self.training, count=1),
            calibrate_conditions(self.data, self.training, count=1),
        )

    def test_sampling_seed_and_strength_are_forwarded(self):
        result = calibrate_conditions(
            self.data, self.training, count=10, seed=8, strength=0.2
        )
        self.assertEqual(result.baseline, self.results.baseline)
        self.assertEqual(result.search.candidate_number, 8)
        self.assertAlmostEqual(result.fixed.threshold, 4.963636363636364)
        self.assertAlmostEqual(result.entropy.threshold, 4.826062564102564)
        self.assertAlmostEqual(result.search.threshold, 7.619047619047619)

    def test_zero_strength_reproduces_ipp_on_this_split(self):
        result = calibrate_conditions(self.data, self.training, count=1, strength=0)
        self.assertEqual(result.fixed, result.baseline)

    def test_missing_dialogue_or_overlapping_split(self):
        incomplete = self.calibration.copy()
        incomplete.popitem()
        with self.assertRaises(KeyError):
            data = self.data._replace(dialogues_by_id=incomplete)
            calibrate_conditions(data, self.training, count=1)
        split = self.training.split
        overlap = split._replace(calibration=split.calibration + split.test[:1])
        invalid = self.training._replace(split=overlap)
        with self.assertRaises(ValueError):
            calibrate_conditions(self.data, invalid, count=1)

    def test_no_calibration_onset(self):
        rows = {k: (turns, None) for k, (turns, _) in self.calibration.items()}
        data = self.data._replace(dialogues_by_id=rows)
        with self.assertRaisesRegex(ValueError, "onset"):
            calibrate_conditions(data, self.training, count=1)

    def test_ineligible_threshold_and_empty_search_do_not_fall_back_to_ipp(self):
        stats = self.training.statistics._replace(
            entropy_weights=dict.fromkeys(BASE_WEIGHTS, 0.0)
        )
        with self.assertRaisesRegex(ValueError, "entropy"):
            calibrate_conditions(self.data, self.training._replace(statistics=stats))
        with self.assertRaisesRegex(ValueError, "Random search"):
            calibrate_conditions(self.data, self.training, count=0)


class TestEvaluateConditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()
        cls.training, cls.conditions, cls.results = run_experiment(cls.data)
        cls.test_rows = {
            key: cls.data.dialogues_by_id[key] for key in cls.training.split.test
        }

    def test_held_out_ids_and_ipp_scores_at_every_turn(self):
        self.assertEqual(len(self.test_rows), 30)
        self.assertEqual(sum(len(t) for t, _ in self.test_rows.values()), 552)
        for result in self.results:
            self.assertEqual(result.scores_by_id.keys(), self.test_rows.keys())
            self.assertEqual(result.alarms_by_id.keys(), self.test_rows.keys())
        for key, (turns, _) in self.test_rows.items():
            expected = tuple(compute_base_score(dict(t)).score for t in turns)
            self.assertEqual(self.results.baseline.scores_by_id[key], expected)

    def test_timing_metrics_use_onsets_and_mae_uses_detected_dialogues(self):
        expected = ((19, 41, 2), (19, 39, 2), (18, 44, 3), (18, 47, 3))
        for result, (hits, error, early) in zip(self.results, expected):
            self.assertEqual(
                result.metrics,
                OnsetMetrics(23, hits / 23, 22 / 23, error / 22, early / 23),
            )
            self.assertIsNone(result.alarms_by_id["D060"])

    def test_both_auroc_populations_and_false_alarms(self):
        expected = (
            (0.9620768229166666, 0.9503399884259259, 3),
            (0.9648220486111111, 0.9532262731481481, 3),
            (0.9352647569444444, 0.937745949074074, 4),
            (0.9650607638888888, 0.9460792824074075, 4),
        )
        for result, (auroc, overall, alarms) in zip(self.results, expected):
            self.assertAlmostEqual(result.auroc, auroc)
            self.assertAlmostEqual(result.overall_auroc, overall)
            self.assertEqual(result.false_alarm_rate, alarms / 7)
        self.assertEqual(
            [r.alarms_by_id["D144"] for r in self.results], [None, None, None, 14]
        )

    def test_replay_needs_only_test_rows_and_no_refitting(self):
        limited = self.data._replace(
            group_ids={}, evidence_by_id={}, dialogues_by_id=self.test_rows,
            candidate_counts_by_id={},
        )
        before = deepcopy(self.conditions)
        with (
            patch("experiment.fit_training_statistics", side_effect=AssertionError),
            patch("experiment.select_threshold", side_effect=AssertionError),
            patch("experiment.random_search", side_effect=AssertionError),
        ):
            actual = evaluate_conditions(limited, self.training, self.conditions)
        self.assertEqual(self.conditions, before)
        self.assertEqual(actual, self.results)

    def test_search_threshold_equality_and_rounding(self):
        selected = self.conditions.search
        self.assertEqual(selected.candidate_number, 563)
        score = self.results.search.scores_by_id["D056"][17]
        self.assertEqual(score, selected.threshold)
        self.assertEqual(self.results.search.alarms_by_id["D056"], 23)
        rounded = selected._replace(threshold=round(selected.threshold, 6))
        changed = self.conditions._replace(search=rounded)
        result = evaluate_conditions(self.data, self.training, changed)
        self.assertEqual(result.search.alarms_by_id["D056"], 18)
        self.assertEqual(result.search.scores_by_id, self.results.search.scores_by_id)
        self.assertEqual(result.search.auroc, self.results.search.auroc)
        self.assertEqual(result[:3], self.results[:3])

    def test_evaluation_uses_supplied_weights_and_strength(self):
        copied = self.conditions.search._replace(
            weights=BASE_WEIGHTS.copy(), strength=0.0, threshold=4.5
        )
        changed = self.conditions._replace(search=copied)
        result = evaluate_conditions(self.data, self.training, changed)
        self.assertEqual(result.search, self.results.baseline)

    def test_labels_cannot_change_scores_or_alarms(self):
        rows = {key: (turns, None) for key, (turns, _) in self.test_rows.items()}
        data = self.data._replace(dialogues_by_id=rows)
        results = evaluate_conditions(data, self.training, self.conditions)
        for result, original in zip(results, self.results):
            self.assertEqual(result.scores_by_id, original.scores_by_id)
            self.assertEqual(result.alarms_by_id, original.alarms_by_id)
            self.assertIsNone(result.metrics)
            self.assertIsNone(result.auroc)
            self.assertIsNone(result.overall_auroc)
            self.assertIsNotNone(result.false_alarm_rate)

    def test_no_negative_dialogues(self):
        rows = {key: (turns, 2) for key, (turns, _) in self.test_rows.items()}
        data = self.data._replace(dialogues_by_id=rows)
        for result in evaluate_conditions(data, self.training, self.conditions):
            self.assertIsNone(result.false_alarm_rate)
            self.assertEqual(result.auroc, result.overall_auroc)
            self.assertEqual(result.metrics.n_valid, 30)

    def test_missing_test_dialogue_and_overlapping_partitions(self):
        incomplete = self.test_rows.copy()
        incomplete.popitem()
        data = self.data._replace(dialogues_by_id=incomplete)
        with self.assertRaises(KeyError):
            evaluate_conditions(data, self.training, self.conditions)
        split = self.training.split
        overlap = split._replace(test=split.test + split.calibration[:1])
        with self.assertRaises(ValueError):
            training = self.training._replace(split=overlap)
            evaluate_conditions(self.data, training, self.conditions)

    def test_run_experiment_forwards_search_options(self):
        run = run_experiment(count=10, search_seed=8, strength=0.2)
        self.assertEqual(run.calibration.search.candidate_number, 8)
        self.assertEqual(run.calibration.fixed.strength, 0.2)
        expected = evaluate_conditions(self.data, self.training, run.calibration)
        self.assertEqual(run.evaluation, expected)


if __name__ == "__main__":
    unittest.main()
