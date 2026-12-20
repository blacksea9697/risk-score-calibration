"""Fit, calibrate and evaluate risk scores on separate sets of synthetic dialogues."""

import json
from pathlib import Path
from typing import NamedTuple

from calibration import (
    DialogueSplit,
    TrainingStatistics,
    _check_partitions,
    fit_training_statistics,
    random_search,
    select_threshold,
    split_dialogues,
)
from examples.generate_dataset import (
    ATTRIBUTES,
    ONSET_PATH,
    ROSTER_PATH,
    SCHEDULE_PATH,
    compute_onset_labels,
)
from metrics import (
    OnsetMetrics,
    compute_auroc,
    compute_false_alarm_rate,
    compute_overall_auroc,
    evaluate_onset,
    first_crossing,
)
from scoring import (
    BASE_WEIGHTS,
    IPP_THETA,
    compute_base_score,
    compute_calibrated_score,
)


Pair = tuple[str, str | int]
Turn = tuple[Pair, ...]


class PreparedDataset(NamedTuple):
    """Dialogue-indexed inputs, with reference counts kept outside the features."""

    group_ids: dict[str, str]
    evidence_by_id: dict[str, tuple[Pair, ...]]
    dialogues_by_id: dict[str, tuple[tuple[Turn, ...], int | None]]
    candidate_counts_by_id: dict[str, tuple[int, ...]]


def _index(rows: list[dict], key: str, name: str) -> dict[str, dict]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty {name} list.")
    indexed = {}
    for row in rows:
        code = row.get(key) if isinstance(row, dict) else None
        if not isinstance(code, str) or not code or code != code.strip():
            raise ValueError(f"Invalid {key} in {name}.")
        if code in indexed:
            raise ValueError(f"Duplicate {key} in {name}: {code}")
        indexed[code] = row
    return indexed


def _check_attribute(field: str, value: str | int) -> None:
    if field not in ATTRIBUTES:
        raise ValueError(f"Unknown attribute: {field}")
    if field == "AGE":
        if type(value) is not int:
            raise ValueError("AGE must be an integer.")
    elif not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text.")


def expand_dialogue(dialogue: dict) -> tuple[Turn, ...]:
    """Build immutable snapshots using only disclosures through each turn.

    Turn numbers start at one. Within a turn the latest value of a type wins.
    A turn with no new information retains the preceding state.
    """
    length = dialogue.get("num_turns")
    events = dialogue.get("disclosures")
    if type(length) is not int or length < 1 or not isinstance(events, list):
        raise ValueError("Expected a positive turn count and a disclosure list.")

    by_turn = [[] for _ in range(length)]
    for event in events:
        turn = event.get("turn") if isinstance(event, dict) else None
        if type(turn) is not int or not 1 <= turn <= length:
            raise ValueError("Disclosure turn is outside the dialogue.")
        field, value = event.get("type"), event.get("value")
        _check_attribute(field, value)
        by_turn[turn - 1].append((field, value))

    active = {}
    turns = []
    for observations in by_turn:
        active.update(observations)
        # Copy the pairs now. A live dictionary view would expose later turns.
        turns.append(tuple(active.items()))
    return tuple(turns)


def prepare_dataset(
    roster: list[dict], schedules: list[dict], labels: list[dict]
) -> PreparedDataset:
    """Join by dialogue ID and verify saved labels against the full roster."""
    people = _index(roster, "person_id", "roster")
    dialogues = _index(schedules, "dialogue_id", "schedules")
    answers = _index(labels, "dialogue_id", "labels")
    if dialogues.keys() != answers.keys():
        raise ValueError("Schedule and label dialogue IDs must match.")

    for person_id, person in people.items():
        profile = person.get("attributes")
        if not isinstance(profile, dict) or set(profile) != set(ATTRIBUTES):
            raise ValueError(f"Invalid roster attributes for {person_id}.")
        for field, value in profile.items():
            _check_attribute(field, value)

    groups, evidence, inputs, counts = {}, {}, {}, {}
    for key, dialogue in dialogues.items():
        label = answers[key]
        speaker = dialogue.get("person_id")
        if (
            not isinstance(speaker, str)
            or speaker not in people
            or speaker != label.get("person_id")
        ):
            raise ValueError(f"Unknown or mismatched speaker for {key}.")
        saved = label.get("candidate_counts")
        if not isinstance(saved, list) or len(saved) != dialogue.get("num_turns"):
            raise ValueError(f"Expected one candidate count per turn for {key}.")
        if any(type(n) is not int or not 1 <= n <= len(people) for n in saved):
            raise ValueError(f"Invalid candidate count for {key}.")
        if "onset" not in label:
            raise ValueError(f"Missing onset for {key}.")
        onset = label["onset"]
        if onset is not None and (
            type(onset) is not int or not 1 <= onset <= len(saved)
        ):
            raise ValueError(f"Invalid onset for {key}.")

        # Keep original events for fitting, and cumulative turns for scoring.
        turns = expand_dialogue(dialogue)
        ordered = sorted(dialogue["disclosures"], key=lambda e: e["turn"])
        groups[key] = speaker
        evidence[key] = tuple((e["type"], e["value"]) for e in ordered)
        inputs[key] = (turns, onset)
        counts[key] = tuple(saved)

    # This also checks that every disclosed value matches its speaker.
    for expected in compute_onset_labels(roster, schedules):
        key = expected["dialogue_id"]
        if tuple(expected["candidate_counts"]) != counts[key]:
            raise ValueError(f"Candidate counts disagree with the roster for {key}.")
        if expected["onset"] != inputs[key][1]:
            raise ValueError(f"Onset disagrees with the roster for {key}.")
    return PreparedDataset(groups, evidence, inputs, counts)


def _read(path: Path, key: str) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    metadata = data.get("metadata") if isinstance(data, dict) else None
    if not isinstance(metadata, dict) or metadata.get("synthetic") is not True:
        raise ValueError(f"Expected synthetic metadata in {path.name}.")
    if type(metadata.get("seed")) is not int or not isinstance(data.get(key), list):
        raise ValueError(f"Invalid seed or missing {key} in {path.name}.")
    return metadata, data[key]


def load_dataset(data_dir: str | Path = ROSTER_PATH.parent) -> PreparedDataset:
    """Read the three JSON files from the examples directory or a supplied path."""
    folder = Path(data_dir)
    _, roster = _read(folder / ROSTER_PATH.name, "roster")
    schedule_meta, schedules = _read(folder / SCHEDULE_PATH.name, "dialogues")
    label_meta, labels = _read(folder / ONSET_PATH.name, "dialogues")
    if schedule_meta["seed"] != label_meta["seed"]:
        raise ValueError("Schedule and label seeds must match.")
    size = label_meta.get("roster_size")
    if type(size) is not int or size != len(roster):
        raise ValueError("Label metadata does not match the roster size.")
    return prepare_dataset(roster, schedules, labels)


class PreparedTraining(NamedTuple):
    """Person-disjoint partitions and statistics fitted on training dialogues."""

    split: DialogueSplit
    statistics: TrainingStatistics


def prepare_training(dataset: PreparedDataset, *, seed: int = 42) -> PreparedTraining:
    """Split by speaker and fit on raw disclosures, including no-onset dialogues."""
    groups = dataset.group_ids
    split = split_dialogues(groups.keys(), group_ids=groups, seed=seed)
    training_evidence = {key: dataset.evidence_by_id[key] for key in split.train}
    return PreparedTraining(split, fit_training_statistics(split, training_evidence))


class CalibratedCondition(NamedTuple):
    """Identification weights, raw threshold and calibration-only metrics."""

    weights: dict[str, float]
    strength: float
    threshold: float
    metrics: OnsetMetrics
    auroc: float | None
    candidate_number: int | None = None


class CalibrationResults(NamedTuple):
    baseline: CalibratedCondition
    fixed: CalibratedCondition
    entropy: CalibratedCondition
    search: CalibratedCondition


def calibrate_conditions(
    dataset: PreparedDataset,
    training: PreparedTraining,
    *,
    count: int = 1_000,
    seed: int = 7,
    strength: float = 0.10,
) -> CalibrationResults:
    """Calibrate three variants against fixed IPP using the calibration split.

    The seed controls weight sampling only. All three variants reuse the
    training rarity estimator. Only dialogues with an onset contribute to
    threshold selection and AUROC. Keep raw thresholds for strict comparisons.
    """
    split, stats = training
    _check_partitions(split)
    dialogues = {key: dataset.dialogues_by_id[key] for key in split.calibration}
    baseline_traces = [
        ([compute_base_score(dict(turn)).score for turn in turns], onset)
        for turns, onset in dialogues.values()
    ]
    reference = evaluate_onset(baseline_traces, IPP_THETA)
    if reference is None:
        raise ValueError("Calibration requires at least one dialogue with an onset.")
    baseline = CalibratedCondition(
        BASE_WEIGHTS.copy(), 0.0, IPP_THETA, reference, compute_auroc(baseline_traces)
    )

    def tune_threshold(name: str, weights: dict[str, float]) -> CalibratedCondition:
        traces = []
        for turns, onset in dialogues.values():
            scores = [
                compute_calibrated_score(
                    turn, id_weights=weights, rarity=stats.rarity, strength=strength
                ).score
                for turn in turns
            ]
            traces.append((scores, onset))
        choice = select_threshold(traces, baseline_ow_at_5=reference.ow_at_5)
        if choice is None:
            raise ValueError(f"No eligible threshold for {name}.")
        return CalibratedCondition(
            weights.copy(),
            strength,
            choice.threshold,
            choice.metrics,
            compute_auroc(traces),
        )

    fixed = tune_threshold("fixed weights", BASE_WEIGHTS)
    entropy = tune_threshold("entropy weights", stats.entropy_weights)
    winner = random_search(
        split, dialogues, count=count, seed=seed, rarity=stats.rarity, strength=strength
    )
    if winner is None:
        raise ValueError("Random search found no eligible candidate with an AUROC.")
    search = CalibratedCondition(
        winner.weights,
        strength,
        winner.threshold,
        winner.metrics,
        winner.auroc,
        winner.candidate_number,
    )
    return CalibrationResults(baseline, fixed, entropy, search)


class EvaluatedCondition(NamedTuple):
    """Held-out metrics and the turn scores and first alarms behind them."""

    metrics: OnsetMetrics | None
    auroc: float | None
    overall_auroc: float | None
    false_alarm_rate: float | None
    scores_by_id: dict[str, tuple[float, ...]]
    alarms_by_id: dict[str, int | None]


class EvaluationResults(NamedTuple):
    baseline: EvaluatedCondition
    fixed: EvaluatedCondition
    entropy: EvaluatedCondition
    search: EvaluatedCondition


def evaluate_conditions(
    dataset: PreparedDataset,
    training: PreparedTraining,
    conditions: CalibrationResults,
) -> EvaluationResults:
    """Score the test split with the weights and raw thresholds set in calibration.

    Timing and AUROC use dialogues with an onset. Overall AUROC includes
    every test turn. The false alarm rate uses only no-onset dialogues.
    """
    split, stats = training
    _check_partitions(split)
    dialogues = {key: dataset.dialogues_by_id[key] for key in split.test}

    def evaluate(condition: CalibratedCondition) -> EvaluatedCondition:
        threshold = condition.threshold
        scores_by_id = {}
        alarms_by_id = {}
        traces = []
        for key, (turns, onset) in dialogues.items():
            # The IPP baseline carries the original weights and zero strength.
            scores = tuple(
                compute_calibrated_score(
                    turn,
                    id_weights=condition.weights,
                    threshold=threshold,
                    rarity=stats.rarity,
                    strength=condition.strength,
                ).score
                for turn in turns
            )
            scores_by_id[key] = scores
            alarms_by_id[key] = first_crossing(scores, threshold)
            traces.append((scores, onset))

        return EvaluatedCondition(
            metrics=evaluate_onset(traces, threshold),
            auroc=compute_auroc(traces),
            overall_auroc=compute_overall_auroc(traces),
            false_alarm_rate=compute_false_alarm_rate(traces, threshold),
            scores_by_id=scores_by_id,
            alarms_by_id=alarms_by_id,
        )

    return EvaluationResults(
        baseline=evaluate(conditions.baseline),
        fixed=evaluate(conditions.fixed),
        entropy=evaluate(conditions.entropy),
        search=evaluate(conditions.search),
    )


class ExperimentResults(NamedTuple):
    training: PreparedTraining
    calibration: CalibrationResults
    evaluation: EvaluationResults


def run_experiment(
    dataset: PreparedDataset | None = None,
    *,
    split_seed: int = 42,
    count: int = 1_000,
    search_seed: int = 7,
    strength: float = 0.10,
) -> ExperimentResults:
    """Fit, calibrate and evaluate once, using the bundled data by default."""
    if dataset is None:
        dataset = load_dataset()
    training = prepare_training(dataset, seed=split_seed)
    conditions = calibrate_conditions(
        dataset, training, count=count, seed=search_seed, strength=strength
    )
    evaluation = evaluate_conditions(dataset, training, conditions)
    return ExperimentResults(training, conditions, evaluation)
