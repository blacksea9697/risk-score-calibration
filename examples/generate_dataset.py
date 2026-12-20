"""Generate a fictional roster, disclosure schedules and onset labels.

Run without flags to rebuild synthetic_roster.json. Use --report to inspect
the saved roster or --schedules to write disclosure_schedules.json from it.
Use --onsets to label the saved schedules against the saved roster.
All distributions are synthetic.
"""

import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import combinations
import json
from pathlib import Path
from random import Random


ROSTER_PATH = Path(__file__).with_name("synthetic_roster.json")
SCHEDULE_PATH = Path(__file__).with_name("disclosure_schedules.json")
ONSET_PATH = Path(__file__).with_name("onset_labels.json")
REFERENCE_DATE = date(2026, 12, 31)
SEED = 42
SIZE = 300
ATTRIBUTES = ("DOB", "ZIP5", "LOCATION", "OCCUPATION", "ORG", "SCHOOL", "AGE")

CITIES = ("가람시", "누리시", "다온시", "해솔시", "마루시", "소담시", "나래시", "한울시")
CITY_BY_ZIP = {
    f"9{index}{zone:03d}": city
    for index, city in enumerate(CITIES, start=1)
    for zone in range(1, 4)
}
SCHOOLS = (
    "별빛대학교", "솔빛대학교", "한결대학교", "구름대학교", "새봄대학교",
    "온샘대학교", "달빛대학교", "나래대학교", "물결대학교", "푸른숲대학교",
)

# Each occupation has an exact quota and a set of compatible employers.
JOBS = {
    "사무직": (60, ("마루시스템즈", "소담데이터", "해솔의료원", "누리정보도서관")),
    "개발자": (50, ("해솔소프트", "마루시스템즈", "소담데이터")),
    "교사": (40, ("가람초등학교", "누리중학교", "다온고등학교")),
    "행정직": (35, ("가람초등학교", "한울병원", "다온과학연구소", "가람중앙도서관")),
    "연구원": (30, ("다온과학연구소", "새봄기술연구원", "소담데이터")),
    "영업직": (25, ("마루시스템즈", "해솔소프트", "소담데이터")),
    "디자이너": (20, ("해솔소프트", "마루시스템즈")),
    "간호사": (15, ("해솔의료원", "한울병원")),
    "회계사": (10, ("미르회계법인", "마루시스템즈")),
    "사서": (7, ("가람중앙도서관", "누리정보도서관")),
    "통역사": (5, ("한결언어센터", "새봄기술연구원")),
    "천문연구원": (3, ("별뜰천문대",)),
}


def _birthdays(rng: Random) -> list[date]:
    """Sample four calendar dates per age, then reuse dates across people."""
    pool = []
    for age in range(25, 55):
        year = REFERENCE_DATE.year - age
        start = date(year, 1, 1)
        days = (date(year + 1, 1, 1) - start).days
        pool.extend(start + timedelta(days=i) for i in rng.sample(range(days), 4))

    # Reserve two example speakers, keeping every sampled date represented.
    first = [
        next(d for d in pool if REFERENCE_DATE.year - d.year == age)
        for age in (32, 47)
    ]
    rest = [d for d in pool if d not in first] + rng.choices(pool, k=SIZE - len(pool))
    rng.shuffle(rest)
    return first + rest


def generate_roster(seed: int = SEED) -> list[dict]:
    """Create one record per fictional person using only a local random stream."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("The seed must be an integer.")
    rng = Random(seed)
    births = _birthdays(rng)

    # P001 and P002 share city, occupation and school. Age distinguishes them.
    librarian = "사서"
    jobs = []
    for role, (quota, employers) in JOBS.items():
        remaining = quota - (2 if role == librarian else 0)
        jobs.extend((role, employers[i % len(employers)]) for i in range(remaining))
    rng.shuffle(jobs)
    jobs = [(librarian, "가람중앙도서관")] * 2 + jobs

    zips = tuple(CITY_BY_ZIP)
    other_cities = [z for z in zips if CITY_BY_ZIP[z] != CITIES[0]]
    roster = []
    for i, ((role, employer), dob) in enumerate(zip(jobs, births, strict=True), 1):
        if i <= 2:
            postal, school = f"9100{i}", SCHOOLS[0]
        else:
            postal = rng.choice(other_cities if role == librarian else zips)
            school = rng.choice(SCHOOLS)
        age = REFERENCE_DATE.year - dob.year - (
            (REFERENCE_DATE.month, REFERENCE_DATE.day) < (dob.month, dob.day)
        )
        roster.append({
            "person_id": f"P{i:03d}",
            "attributes": {
                "DOB": dob.isoformat(),
                "ZIP5": postal,
                "LOCATION": CITY_BY_ZIP[postal],
                "OCCUPATION": role,
                "ORG": employer,
                "SCHOOL": school,
                "AGE": age,
            },
        })
    return roster


def generate_dialogue_schedules(roster: list[dict], seed: int = SEED) -> list[dict]:
    """Sample 150 speakers and schedule one new attribute per disclosure turn.

    Turns are one-based. Unlisted turns introduce no information. Sampling
    uses only speaker IDs and attribute types, never values or risk scores.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("The seed must be an integer.")
    profiles = {person["person_id"]: person["attributes"] for person in roster}
    if len(profiles) != len(roster):
        raise ValueError("Each person ID must be unique.")

    lengths = [12] * 50 + [18] * 50 + [24] * 50
    counts = [2] * 30 + [3] * 40 + [4] * 60 + [5] * 20
    if len(profiles) < len(lengths):
        raise ValueError("At least 150 distinct speakers are required.")

    # A fresh stream keeps schedules independent of roster generation and row order.
    rng = Random(seed)
    speakers = rng.sample(sorted(profiles), len(lengths))
    rng.shuffle(lengths)
    rng.shuffle(counts)

    dialogues = []
    assignments = zip(speakers, lengths, counts, strict=True)
    for i, (person_id, length, count) in enumerate(assignments, 1):
        fields = rng.sample(ATTRIBUTES, count)
        # Sort only the turns so the attributes retain their sampled order.
        turns = sorted(rng.sample(range(1, length + 1), count))
        profile = profiles[person_id]
        dialogues.append({
            "dialogue_id": f"D{i:03d}",
            "person_id": person_id,
            "num_turns": length,
            "disclosures": [
                {"turn": turn, "type": field, "value": profile[field]}
                for turn, field in zip(turns, fields, strict=True)
            ],
        })
    return dialogues


def _candidate_counts(
    dialogue: dict,
    person_ids: set[str],
    matches: dict[tuple[str, str | int], set[str]],
) -> list[int]:
    """Count the remaining candidates after all disclosures on each turn."""
    speaker = dialogue["person_id"]
    length = dialogue["num_turns"]
    if speaker not in person_ids:
        raise ValueError("The speaker must be in the reference roster.")
    if type(length) is not int or length < 1:
        raise ValueError("A dialogue must have a positive integer length.")

    by_turn = [[] for _ in range(length)]
    for event in dialogue["disclosures"]:
        turn = event["turn"]
        if type(turn) is not int or not 1 <= turn <= length:
            raise ValueError("Disclosure turns must be within the dialogue.")
        by_turn[turn - 1].append((event["type"], event["value"]))

    candidates = person_ids.copy()
    counts = []
    for turn, observations in enumerate(by_turn, 1):
        for observation in observations:
            candidates.intersection_update(matches.get(observation, ()))
        if speaker not in candidates:
            raise ValueError(f"Disclosures exclude {speaker} at turn {turn}.")
        counts.append(len(candidates))
    return counts


def compute_onset_labels(roster: list[dict], dialogues: list[dict]) -> list[dict]:
    """Label the first turn that uniquely identifies the speaker in the roster.

    Each count includes the current turn. Onsets are one-based, or None when
    multiple candidates remain. Only disclosed values narrow the candidate set.
    """
    person_ids = {p["person_id"] for p in roster}
    if len(person_ids) != len(roster):
        raise ValueError("Each person ID must be unique.")
    if len({d["dialogue_id"] for d in dialogues}) != len(dialogues):
        raise ValueError("Each dialogue ID must be unique.")

    # Index all roster members, including people who have no dialogue.
    matches = defaultdict(set)
    for person in roster:
        for field in ATTRIBUTES:
            matches[field, person["attributes"][field]].add(person["person_id"])

    labels = []
    for dialogue in dialogues:
        counts = _candidate_counts(dialogue, person_ids, matches)
        onset = next((t for t, n in enumerate(counts, 1) if n == 1), None)
        labels.append({
            "dialogue_id": dialogue["dialogue_id"],
            "person_id": dialogue["person_id"],
            "candidate_counts": counts,
            "onset": onset,
        })
    return labels


def uniqueness_counts(roster: list[dict]) -> dict[tuple[str, ...], int]:
    """Count people whose values occur exactly once for each nonempty subset."""
    profiles = [person["attributes"] for person in roster]
    counts = {}
    for size in range(1, len(ATTRIBUTES) + 1):
        for fields in combinations(ATTRIBUTES, size):
            groups = Counter(tuple(row[key] for key in fields) for row in profiles)
            counts[fields] = sum(n == 1 for n in groups.values())
    return counts


def roster_report(roster: list[dict]) -> dict:
    """Include all value frequencies and singleton counts, excluding person IDs."""
    return {
        "people": len(roster),
        "frequencies": {
            key: Counter(person["attributes"][key] for person in roster)
            for key in ATTRIBUTES
        },
        "unique_people": {
            "+".join(fields): n for fields, n in uniqueness_counts(roster).items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--report", action="store_true", help="Inspect the saved roster"
    )
    actions.add_argument(
        "--schedules", action="store_true", help="Build schedules from the saved roster"
    )
    actions.add_argument(
        "--onsets", action="store_true", help="Label the saved disclosure schedules"
    )
    args = parser.parse_args()
    if args.report or args.schedules or args.onsets:
        roster = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))["roster"]
        if args.report:
            print(json.dumps(roster_report(roster), ensure_ascii=False, indent=2))
            return

        if args.onsets:
            schedules = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
            path = ONSET_PATH
            data = {
                "metadata": {**schedules["metadata"], "roster_size": len(roster)},
                "dialogues": compute_onset_labels(roster, schedules["dialogues"]),
            }
        else:
            path = SCHEDULE_PATH
            data = {
                "metadata": {"synthetic": True, "seed": SEED},
                "dialogues": generate_dialogue_schedules(roster),
            }
    else:
        path = ROSTER_PATH
        data = {
            "metadata": {
                "synthetic": True,
                "seed": SEED,
                "reference_date": REFERENCE_DATE.isoformat(),
            },
            "roster": generate_roster(),
        }
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
