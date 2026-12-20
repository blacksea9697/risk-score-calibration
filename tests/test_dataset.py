"""Regression checks for the seeded synthetic reference population."""

from collections import Counter
from datetime import date
from itertools import combinations
import json
import random
import unittest

from examples.generate_dataset import (
    ATTRIBUTES,
    CITIES,
    JOBS,
    ONSET_PATH,
    ROSTER_PATH,
    SCHEDULE_PATH,
    SCHOOLS,
    compute_onset_labels,
    generate_dialogue_schedules,
    generate_roster,
    roster_report,
    uniqueness_counts,
)
from scoring import BASE_WEIGHTS, normalize_evidence


class TestSyntheticRoster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))
        cls.metadata = data["metadata"]
        cls.roster = data["roster"]
        cls.profiles = [person["attributes"] for person in cls.roster]
        cls.counts = uniqueness_counts(cls.roster)

    def test_saved_roster_matches_seed(self):
        self.assertIs(self.metadata["synthetic"], True)
        self.assertEqual(self.metadata["seed"], 42)
        self.assertEqual(self.metadata["reference_date"], "2026-12-31")
        state = random.getstate()
        self.assertEqual(generate_roster(), self.roster)
        self.assertNotEqual(generate_roster(seed=43), self.roster)
        self.assertEqual(random.getstate(), state)

    def test_seed_validation(self):
        for seed in (True, "42", 42.5, None):
            with self.subTest(seed=seed), self.assertRaises(TypeError):
                generate_roster(seed)

    def test_ids_and_supported_attributes(self):
        ids = [person["person_id"] for person in self.roster]
        self.assertEqual(ids, [f"P{i:03d}" for i in range(1, 301)])
        self.assertEqual(set(ATTRIBUTES), set(BASE_WEIGHTS))
        for row in self.profiles:
            self.assertEqual(set(row), set(BASE_WEIGHTS))
            self.assertEqual(set(normalize_evidence(row.items())), set(BASE_WEIGHTS))

    def test_age_matches_birth_date(self):
        reference = date.fromisoformat(self.metadata["reference_date"])
        for row in self.profiles:
            birth = date.fromisoformat(row["DOB"])
            self.assertIs(type(row["AGE"]), int)
            self.assertEqual(row["AGE"], reference.year - birth.year)
        self.assertEqual({r["AGE"] for r in self.profiles}, set(range(25, 55)))

    def test_postal_codes_match_cities(self):
        for row in self.profiles:
            self.assertRegex(row["ZIP5"], r"^9[1-8]00[1-3]$")
            self.assertEqual(row["LOCATION"], CITIES[int(row["ZIP5"][1]) - 1])

    def test_job_quotas_employers_and_schools(self):
        jobs = Counter(p["OCCUPATION"] for p in self.profiles)
        self.assertEqual(jobs, {job: quota for job, (quota, _) in JOBS.items()})
        for row in self.profiles:
            self.assertIn(row["ORG"], JOBS[row["OCCUPATION"]][1])
            self.assertIn(row["SCHOOL"], SCHOOLS)

    def test_frequency_totals_and_distinct_values(self):
        report = roster_report(self.roster)
        sizes = {
            "DOB": 120, "ZIP5": 24, "LOCATION": 8, "OCCUPATION": 12,
            "ORG": 15, "SCHOOL": 10, "AGE": 30,
        }
        self.assertEqual(report["people"], 300)
        self.assertEqual(len(report["unique_people"]), 127)
        for key, size in sizes.items():
            histogram = report["frequencies"][key]
            self.assertEqual(histogram.total(), 300)
            self.assertEqual(len(histogram), size)

    def test_example_pair_shares_school_but_not_age(self):
        first, second = self.profiles[:2]
        self.assertEqual((first["AGE"], second["AGE"]), (32, 47))
        matches = [
            row for row in self.profiles
            if row["LOCATION"] == "가람시" and row["OCCUPATION"] == "사서"
        ]
        self.assertEqual(matches, [first, second])
        for row in matches:
            self.assertEqual(row["SCHOOL"], "별빛대학교")
            self.assertEqual(row["ORG"], "가람중앙도서관")

    def test_uniqueness_counts_people_not_distinct_groups(self):
        # Two copies of one profile and a third person with another age.
        subset = [self.roster[0], self.roster[0], self.roster[1]]
        counts = uniqueness_counts(subset)
        self.assertEqual(counts[("AGE",)], 1)
        self.assertEqual(counts[("SCHOOL",)], 0)
        self.assertEqual(counts[ATTRIBUTES], 1)

    def test_all_combinations_and_monotonicity(self):
        self.assertEqual(len(self.counts), 127)
        self.assertEqual(self.counts[("DOB",)], 27)
        self.assertEqual(self.counts[("LOCATION", "OCCUPATION")], 16)
        self.assertEqual(self.counts[ATTRIBUTES], 300)
        for fields, count in self.counts.items():
            self.assertTrue(0 <= count <= 300)
            if len(fields) > 1:
                for subset in combinations(fields, len(fields) - 1):
                    self.assertLessEqual(self.counts[subset], count)

    def test_redundant_attributes_do_not_increase_uniqueness(self):
        for fields, count in self.counts.items():
            for known, implied in [("DOB", "AGE"), ("ZIP5", "LOCATION")]:
                if known in fields and implied in fields:
                    reduced = tuple(key for key in fields if key != implied)
                    self.assertEqual(self.counts[reduced], count)


class TestDialogueSchedules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))["roster"]
        cls.profiles = {p["person_id"]: p["attributes"] for p in cls.roster}
        data = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
        cls.metadata = data["metadata"]
        cls.dialogues = data["dialogues"]

    def test_saved_schedules_match_seed_42(self):
        self.assertEqual(self.metadata, {"synthetic": True, "seed": 42})
        self.assertEqual(generate_dialogue_schedules(self.roster), self.dialogues)

    def test_sampling_is_local_and_independent_of_roster_order(self):
        state = random.getstate()
        self.assertEqual(generate_dialogue_schedules(self.roster[::-1]), self.dialogues)
        self.assertNotEqual(generate_dialogue_schedules(self.roster, 43), self.dialogues)
        self.assertEqual(random.getstate(), state)

    def test_unique_dialogue_ids_and_speakers(self):
        ids = [d["dialogue_id"] for d in self.dialogues]
        self.assertEqual(ids, [f"D{i:03d}" for i in range(1, 151)])
        self.assertEqual(len({d["person_id"] for d in self.dialogues}), 150)
        keys = {"dialogue_id", "person_id", "num_turns", "disclosures"}
        for d in self.dialogues:
            self.assertEqual(set(d), keys)
            self.assertIn(d["person_id"], self.profiles)

    def test_length_and_disclosure_quotas(self):
        lengths = Counter(d["num_turns"] for d in self.dialogues)
        counts = Counter(len(d["disclosures"]) for d in self.dialogues)
        self.assertEqual(lengths, {12: 50, 18: 50, 24: 50})
        self.assertEqual(counts, {2: 30, 3: 40, 4: 60, 5: 20})

    def test_turns_are_one_based_ordered_and_distinct(self):
        for d in self.dialogues:
            turns = [event["turn"] for event in d["disclosures"]]
            self.assertEqual(turns, sorted(set(turns)))
            for turn in turns:
                self.assertIs(type(turn), int)
                self.assertTrue(1 <= turn <= d["num_turns"])

    def test_distinct_attributes_and_original_values(self):
        for d in self.dialogues:
            profile = self.profiles[d["person_id"]]
            events = d["disclosures"]
            self.assertEqual(len({e["type"] for e in events}), len(events))
            for event in events:
                self.assertEqual(set(event), {"turn", "type", "value"})
                expected = profile[event["type"]]
                self.assertIs(type(event["value"]), type(expected))
                self.assertEqual(event["value"], expected)

    def test_seed_42_preserves_sampled_order(self):
        first = self.dialogues[0]
        self.assertEqual((first["person_id"], first["num_turns"]), ("P058", 24))
        self.assertEqual(
            [(e["turn"], e["type"]) for e in first["disclosures"]],
            [(14, "SCHOOL"), (22, "LOCATION")],
        )
        self.assertEqual(
            [(e["turn"], e["type"]) for e in self.dialogues[-1]["disclosures"]],
            [(2, "DOB"), (3, "LOCATION"), (4, "ORG"), (9, "SCHOOL"), (10, "ZIP5")],
        )

    def test_personal_values_do_not_steer_sampling(self):
        uniform = [
            {"person_id": p["person_id"], "attributes": self.roster[0]["attributes"]}
            for p in self.roster
        ]
        for actual, expected in zip(
            generate_dialogue_schedules(uniform), self.dialogues, strict=True
        ):
            self.assertEqual(actual["person_id"], expected["person_id"])
            self.assertEqual(actual["num_turns"], expected["num_turns"])
            self.assertEqual(
                [(e["turn"], e["type"]) for e in actual["disclosures"]],
                [(e["turn"], e["type"]) for e in expected["disclosures"]],
            )

    def test_rejects_duplicate_ids_or_too_few_speakers(self):
        for roster in (self.roster + [self.roster[0]], self.roster[:149]):
            with self.assertRaises(ValueError):
                generate_dialogue_schedules(roster)

    def test_rejects_invalid_schedule_seeds(self):
        for seed in (True, "42", 42.5, None):
            with self.subTest(seed=seed), self.assertRaises(TypeError):
                generate_dialogue_schedules(self.roster, seed)


class TestOnsetLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))["roster"]
        schedules = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
        cls.dialogues = schedules["dialogues"]
        cls.labels = compute_onset_labels(cls.roster, cls.dialogues)

    def example(self, length, *events):
        """Construct disclosures for the first example speaker."""
        speaker = self.roster[0]
        return {
            "dialogue_id": "example",
            "person_id": speaker["person_id"],
            "num_turns": length,
            "disclosures": [
                {"turn": t, "type": f, "value": speaker["attributes"][f]}
                for t, f in events
            ],
        }

    def test_saved_labels_and_seed_42_totals(self):
        saved = json.loads(ONSET_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved["dialogues"], self.labels)
        self.assertEqual(len(self.labels), 150)
        self.assertEqual(sum(len(d["candidate_counts"]) for d in self.labels), 2700)
        self.assertEqual(sum(d["onset"] is not None for d in self.labels), 113)
        self.assertEqual(sum(d["onset"] is None for d in self.labels), 37)

    def test_every_prefix_matches_a_direct_roster_scan(self):
        # Independent reference: scan all people using only data seen by turn t.
        profiles = [p["attributes"] for p in self.roster]
        for d, label in zip(self.dialogues, self.labels, strict=True):
            self.assertEqual(label["dialogue_id"], d["dialogue_id"])
            self.assertEqual(label["person_id"], d["person_id"])
            expected = []
            for t in range(1, d["num_turns"] + 1):
                seen = [
                    (e["type"], e["value"])
                    for e in d["disclosures"] if e["turn"] <= t
                ]
                expected.append(sum(
                    all(p[field] == value for field, value in seen) for p in profiles
                ))
            self.assertEqual(label["candidate_counts"], expected)
            onset = expected.index(1) + 1 if 1 in expected else None
            self.assertEqual(label["onset"], onset)

    def test_quiet_turns_and_no_onset(self):
        first = self.labels[0]
        self.assertEqual(first["candidate_counts"], [300] * 13 + [27] * 8 + [4] * 3)
        self.assertIsNone(first["onset"])
        empty, = compute_onset_labels(self.roster, [self.example(3)])
        self.assertEqual(empty["candidate_counts"], [300] * 3)
        self.assertIsNone(empty["onset"])

    def test_first_unique_turn_is_retained(self):
        third = self.labels[2]
        self.assertEqual(third["candidate_counts"], [15] * 3 + [3] * 4 + [1] * 5)
        self.assertEqual(third["onset"], 8)

    def test_disclosure_order_changes_only_later_counts(self):
        start = [(2, "LOCATION"), (5, "OCCUPATION")]
        a = self.example(18, *start, (8, "SCHOOL"), (15, "AGE"))
        b = self.example(18, *start, (8, "AGE"), (15, "SCHOOL"))
        b["dialogue_id"] = "swapped"
        first, second = compute_onset_labels(self.roster, [a, b])
        self.assertEqual(first["candidate_counts"][:7], second["candidate_counts"][:7])
        self.assertEqual((first["onset"], second["onset"]), (15, 8))

    def test_simultaneous_first_turn_disclosures(self):
        d = self.example(3, (1, "LOCATION"), (1, "OCCUPATION"), (1, "AGE"))
        label, = compute_onset_labels(self.roster, [d])
        self.assertEqual(label["candidate_counts"], [1, 1, 1])
        self.assertEqual(label["onset"], 1)

    def test_repeated_and_implied_values_then_last_turn_onset(self):
        d = self.example(5, (1, "DOB"), (2, "DOB"), (3, "AGE"), (5, "ZIP5"))
        label, = compute_onset_labels(self.roster, [d])
        self.assertEqual(label["candidate_counts"], [4, 4, 4, 4, 1])
        self.assertEqual(label["onset"], 5)

    def test_rejects_invalid_turns_and_lengths(self):
        for t in (0, 4, True, 1.5):
            with self.subTest(turn=t), self.assertRaises(ValueError):
                compute_onset_labels(self.roster, [self.example(3, (t, "AGE"))])
        for length in (0, -1, True, 1.5):
            with self.subTest(length=length), self.assertRaises(ValueError):
                compute_onset_labels(self.roster, [self.example(length)])

    def test_rejects_missing_speaker_and_duplicate_ids(self):
        d = self.example(2)
        with self.assertRaises(ValueError):
            compute_onset_labels(self.roster[1:], [d])
        with self.assertRaises(ValueError):
            compute_onset_labels(self.roster + [self.roster[0]], [d])
        with self.assertRaises(ValueError):
            compute_onset_labels(self.roster, [d, d])

    def test_rejects_wrong_singleton_or_empty_candidate_set(self):
        d = self.example(3, (1, "LOCATION"), (2, "OCCUPATION"), (3, "AGE"))
        # Age 47 selects P002 instead of P001. Age 99 selects no one.
        for age in (47, 99):
            d["disclosures"][-1]["value"] = age
            with self.subTest(age=age), self.assertRaises(ValueError):
                compute_onset_labels(self.roster, [d])

    def test_checks_disclosures_after_onset(self):
        d = self.example(3, (1, "DOB"), (2, "ZIP5"), (3, "AGE"))
        d["disclosures"][-1]["value"] = 47
        with self.assertRaises(ValueError):
            compute_onset_labels(self.roster, [d])


if __name__ == "__main__":
    unittest.main()
