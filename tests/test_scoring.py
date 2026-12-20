"""Regression tests for IPP scores, evidence updates and decision thresholds."""

from itertools import combinations
import unittest

from rarity import RarityEstimator
from scoring import (
    BASE_WEIGHTS,
    IPP_THETA,
    compute_base_score,
    compute_calibrated_score,
    normalize_evidence,
)


class TestBaseScore(unittest.TestCase):
    def test_all_128_type_sets(self):
        # Independent half-point representation of the IPP equation.
        units = {
            "DOB": 6, "ZIP5": 5, "LOCATION": 4, "OCCUPATION": 3,
            "ORG": 3, "SCHOOL": 3, "AGE": 2,
        }
        self.assertEqual(set(BASE_WEIGHTS), set(units))
        self.assertEqual(IPP_THETA, 4.5)
        checked = 0
        for size in range(8):
            bonus = (0, 0, 1, 3, 3, 3, 3, 3)[size]
            for labels in combinations(units, size):
                with self.subTest(labels=labels):
                    total = sum(units[label] for label in labels) + bonus
                    expected = (total / 2, total > 9)
                    pairs = [(label, "sample") for label in labels]
                    self.assertEqual(compute_base_score(labels), expected)
                    self.assertEqual(compute_calibrated_score(pairs), expected)
                checked += 1
        self.assertEqual(checked, 128)

    def test_diversity_bonuses(self):
        labels = ["LOCATION", "OCCUPATION", "AGE"]
        scores = [compute_base_score(labels[:n]).score for n in range(4)]
        self.assertEqual(scores, [0.0, 2.0, 4.0, 6.0])

    def test_strict_threshold(self):
        self.assertEqual(compute_base_score(["DOB", "AGE"]), (4.5, False))
        self.assertEqual(compute_base_score(["DOB", "ORG"]), (5.0, True))

    def test_aliases_and_repetitions(self):
        for alias, canonical in [
            ("loc", "LOCATION"), ("role", "OCCUPATION"),
            ("organization", "ORG"), ("age_band", "AGE"),
        ]:
            with self.subTest(alias=alias):
                labels = [f" {alias} ", canonical, alias.upper()]
                self.assertEqual(
                    compute_base_score(labels), compute_base_score([canonical])
                )

    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            compute_base_score(["LOCATION", "OCCUPATON"])
        with self.assertRaises(TypeError):
            compute_base_score("AGE")


class TestCalibratedScore(unittest.TestCase):
    def test_latest_value_per_type(self):
        pairs = [("loc", "Alpha"), (" LOCATION ", " Beta "), ("age_band", 32)]
        self.assertEqual(normalize_evidence(pairs), {"LOCATION": "beta", "AGE": "32"})
        self.assertEqual(compute_calibrated_score(iter(pairs)), (3.5, False))

    def test_sensitivity_floor_and_custom_weights(self):
        pairs = [("ROLE", "librarian"), ("SCHOOL", "Example")]
        weights = {"OCCUPATION": 0.5, "SCHOOL": 4.0}
        result = compute_calibrated_score(pairs, id_weights=weights)
        self.assertEqual(result, (5.5, True))

    def test_sensitivity_by_type(self):
        floors = {
            "DOB": 0.0, "ZIP5": 1.5, "LOCATION": 1.0, "OCCUPATION": 1.0,
            "ORG": 0.5, "SCHOOL": 0.0, "AGE": 0.0,
        }
        for label, floor in floors.items():
            with self.subTest(label=label):
                result = compute_calibrated_score(
                    [(label, "sample")], id_weights={label: 0.0}
                )
                self.assertEqual(result.score, floor)

    def test_zero_contribution_does_not_add_diversity(self):
        pairs = [("AGE", 32), ("ORG", "Example")]
        weights = {"AGE": 0.0, "ORG": 0.0}
        result = compute_calibrated_score(pairs, id_weights=weights)
        self.assertEqual(result, (0.5, False))

    def test_threshold_changes_only_the_decision(self):
        pairs = [("ZIP5", "00123"), ("ROLE", "librarian")]
        self.assertEqual(compute_calibrated_score(pairs), (4.5, False))
        self.assertEqual(compute_calibrated_score(pairs, threshold=4.4), (4.5, True))

    def test_invalid_evidence(self):
        for pairs in ["", ["AB"], [("AGE",)], [("AGE", None)], [("AGE", True)]]:
            with self.subTest(pairs=pairs), self.assertRaises(TypeError):
                compute_calibrated_score(pairs)
        for pairs in [[("AGE", " ")], [("UNKNOWN", "sample")]]:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                compute_calibrated_score(pairs)

    def test_invalid_weights(self):
        for weights in [{}, {"AGE": -1}, {"AGE": float("nan")}, {"AGE": float("inf")}]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                compute_calibrated_score([("AGE", 32)], id_weights=weights)

    def test_invalid_threshold(self):
        for threshold in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                compute_base_score(["AGE"], threshold=threshold)


class TestRarityAdjustedScore(unittest.TestCase):
    def setUp(self):
        # With add-one smoothing, counts of 7 and 1 give probabilities .8 and .2.
        self.estimator = RarityEstimator([
            [
                ("LOCATION", "Garam" if i != 0 else "Nuri"),
                ("OCCUPATION", "librarian" if i != 1 else "teacher"),
                ("AGE", 32 if i < 4 else 47),
            ]
            for i in range(8)
        ])

    def test_three_turn_scores_leave_bonuses_unscaled(self):
        pairs = [("LOC", "Garam"), ("ROLE", "librarian"), ("AGE", 32)]
        # 2*1.02 + 1.5*1.02 + 1*1.05 + 1.5 = 6.12
        for n, expected in enumerate((0.0, 2.04, 4.07, 6.12)):
            with self.subTest(turn=n):
                result = compute_calibrated_score(pairs[:n], rarity=self.estimator)
                self.assertAlmostEqual(result.score, expected)
                self.assertEqual(result.is_danger, n == 3)

    def test_value_rarity_and_strict_threshold(self):
        cases = [("librarian", 4.07, False), ("teacher", 4.16, True)]
        for role, score, danger in cases:
            with self.subTest(role=role):
                result = compute_calibrated_score(
                    [("LOC", "Garam"), ("ROLE", role)],
                    rarity=self.estimator,
                    threshold=4.07,
                )
                self.assertAlmostEqual(result.score, score)
                self.assertEqual(result.is_danger, danger)

    def test_sensitivity_floor_precedes_multiplier(self):
        result = compute_calibrated_score(
            [("ROLE", "teacher")],
            id_weights={"OCCUPATION": 0.5},
            rarity=self.estimator,
        )
        self.assertAlmostEqual(result.score, 1.0 * 1.08)

    def test_only_latest_normalized_value_contributes(self):
        pairs = [("LOC", "Garam"), (" location ", " NURI "), ("loc", "nuri")]
        result = compute_calibrated_score(iter(pairs), rarity=self.estimator)
        self.assertAlmostEqual(result.score, 2.16)

    def test_unseen_value_preserves_weight_next_to_known_value(self):
        pairs = [("LOC", "unknown"), ("ROLE", "teacher")]
        result = compute_calibrated_score(pairs, rarity=self.estimator)
        self.assertAlmostEqual(result.score, 2.0 + 1.62 + 0.5)

    def test_custom_strength_can_cross_the_ipp_threshold(self):
        pairs = [("DOB", "sample"), ("AGE", 32)]
        self.assertEqual(compute_calibrated_score(pairs), (4.5, False))
        result = compute_calibrated_score(pairs, rarity=self.estimator, strength=0.2)
        self.assertAlmostEqual(result.score, 4.6)
        self.assertTrue(result.is_danger)

    def test_zero_weight_adds_no_diversity_bonus(self):
        result = compute_calibrated_score(
            [("AGE", 32), ("LOCATION", "Nuri")],
            id_weights={"AGE": 0.0, "LOCATION": 2.0},
            rarity=self.estimator,
        )
        self.assertAlmostEqual(result.score, 2.16)

    def test_zero_strength_and_unseen_values_preserve_all_type_sets(self):
        model = RarityEstimator([
            [(key, "A") for key in BASE_WEIGHTS],
            [(key, "B") for key in BASE_WEIGHTS],
        ])
        for size in range(len(BASE_WEIGHTS) + 1):
            for labels in combinations(BASE_WEIGHTS, size):
                with self.subTest(labels=labels):
                    base = compute_base_score(labels)
                    known = [(key, "A") for key in labels]
                    unseen = [(key, "C") for key in labels]
                    self.assertEqual(
                        compute_calibrated_score(known, rarity=model, strength=0), base
                    )
                    self.assertEqual(
                        compute_calibrated_score(unseen, rarity=model), base
                    )

    def test_invalid_strength_even_without_evidence(self):
        for value in (True, "0.1", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                compute_calibrated_score([], rarity=self.estimator, strength=value)
        for value in (-0.01, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compute_calibrated_score([], rarity=self.estimator, strength=value)

    def test_nonfinite_adjusted_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            compute_calibrated_score(
                [("LOCATION", "Nuri")],
                id_weights={"LOCATION": 1.7e308},
                rarity=self.estimator,
            )


if __name__ == "__main__":
    unittest.main()
