"""Regression checks for frequency estimates and rarity adjustments."""

from math import fsum
import unittest

from rarity import RarityEstimator


class TestRarityEstimator(unittest.TestCase):
    def setUp(self):
        self.records = [[("LOCATION", city)] for city in ("A", "A", "A", "B", "C")]
        self.estimator = RarityEstimator(self.records)

    def test_laplace_smoothing(self):
        # Five observations, three distinct values, one extra count per value.
        for city, expected in [("A", 4 / 8), ("B", 2 / 8), ("C", 2 / 8)]:
            with self.subTest(city=city):
                info = self.estimator.get_details("LOCATION", city)
                self.assertTrue(info.observed)
                self.assertEqual(info.probability, expected)
                self.assertEqual(info.rarity, 1.0 - expected)

    def test_smoothing_coefficient_and_probability_mass(self):
        for alpha in (0, 0.5, 1, 2):
            with self.subTest(alpha=alpha):
                model = RarityEstimator(self.records, smoothing=alpha)
                probabilities = [
                    model.get_details("LOC", v).probability for v in ("A", "B", "C")
                ]
                self.assertAlmostEqual(fsum(probabilities), 1.0)
                self.assertAlmostEqual(probabilities[0], (3 + alpha) / (5 + 3 * alpha))
                self.assertAlmostEqual(probabilities[1], (1 + alpha) / (5 + 3 * alpha))

    def test_latest_value_per_record(self):
        records = [
            [("LOC", "Old"), ("location", " A "), ("LOC", "a")],
            [("LOCATION", "A")],
            [("loc", "B")],
        ]
        model = RarityEstimator(iter(records))
        self.assertFalse(model.get_details("LOCATION", "Old").observed)
        self.assertAlmostEqual(model.get(" loc ", "a"), 0.4)
        self.assertAlmostEqual(model.get("LOCATION", " B "), 0.6)

    def test_frequency_tables_are_per_type(self):
        model = RarityEstimator([
            [("LOC", "A"), ("ORG", "A")],
            [("LOC", "B"), ("ORGANIZATION", "A")],
        ])
        self.assertEqual(model.get("LOCATION", "a"), 0.5)
        self.assertEqual(model.get("ORG", "A"), 0.0)

    def test_integer_age_and_postal_code(self):
        model = RarityEstimator([[("AGE_BAND", 32), ("ZIP5", "00123")]])
        self.assertTrue(model.get_details("AGE", " 32 ").observed)
        self.assertTrue(model.get_details("ZIP5", "00123").observed)
        self.assertFalse(model.get_details("ZIP5", 123).observed)

    def test_unseen_value_and_unseen_supported_type(self):
        for label, value in [("LOC", "new"), ("SCHOOL", "Example")]:
            with self.subTest(label=label):
                info = self.estimator.get_details(label, value)
                self.assertFalse(info.observed)
                self.assertIsNone(info.probability)
                self.assertEqual(self.estimator.get(label, value), 0.0)
                self.assertEqual(self.estimator.weight_multiplier(label, value), 1.0)

    def test_observed_singleton_is_distinct_from_unseen(self):
        model = RarityEstimator([[("SCHOOL", "A")]])
        seen = model.get_details("SCHOOL", "A")
        unseen = model.get_details("SCHOOL", "B")
        self.assertTrue(seen.observed)
        self.assertFalse(unseen.observed)
        self.assertEqual(seen.probability, 1.0)
        self.assertEqual(seen.rarity, unseen.rarity)

    def test_empty_training_data(self):
        model = RarityEstimator([], smoothing=0)
        self.assertFalse(model.get_details("AGE", 32).observed)
        self.assertEqual(model.weight_multiplier("AGE", 32), 1.0)

    def test_lookup_keeps_training_distribution_fixed(self):
        self.records[0][0] = ("LOC", "D")
        for _ in range(3):
            self.assertFalse(self.estimator.get_details("LOC", "D").observed)
            self.assertEqual(self.estimator.get("LOC", "A"), 0.5)
            self.assertEqual(self.estimator.get("LOC", "C"), 0.75)

    def test_weight_multiplier(self):
        self.assertAlmostEqual(self.estimator.weight_multiplier("LOC", "B"), 1.075)
        self.assertAlmostEqual(
            self.estimator.weight_multiplier("LOC", "A", strength=0.2), 1.1
        )
        self.assertEqual(self.estimator.weight_multiplier("LOC", "B", strength=0), 1.0)

    def test_unsupported_type(self):
        with self.assertRaises(ValueError):
            RarityEstimator([[("UNKNOWN", "A")]])
        with self.assertRaises(ValueError):
            self.estimator.get("UNKNOWN", "A")

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            self.estimator.get("LOCATION", "  ")
        with self.assertRaises(TypeError):
            RarityEstimator([[("AGE", True)]])

    def test_invalid_parameters(self):
        for number in (-1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(number=number):
                with self.assertRaises(ValueError):
                    RarityEstimator(self.records, smoothing=number)
                with self.assertRaises(ValueError):
                    self.estimator.weight_multiplier("LOC", "A", strength=number)
        for value in (False, "1", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                RarityEstimator(self.records, smoothing=value)


if __name__ == "__main__":
    unittest.main()
