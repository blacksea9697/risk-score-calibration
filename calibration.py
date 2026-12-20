"""Split dialogues, fit training statistics and calibrate weights and thresholds."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from math import fsum, inf, isclose, log, nextafter
from random import Random
from typing import NamedTuple

from metrics import (
    OnsetMetrics,
    _check_number,
    _valid_traces,
    compute_auroc,
    evaluate_onset,
)
from rarity import RarityEstimator
from scoring import (
    BASE_WEIGHTS,
    compute_base_score,
    compute_calibrated_score,
    normalize_evidence,
)


def _entropy(frequencies: Counter[str]) -> float:
    """Shannon entropy in nats, using empirical frequencies without smoothing."""
    total = sum(frequencies.values())
    probabilities = (count / total for count in frequencies.values())
    return -fsum(p * log(p) for p in probabilities)


def compute_entropy_weights(
    training_records: Iterable[Iterable[tuple[str, str | int]]],
) -> dict[str, float]:
    """Scale positive per-type entropies to identification weights in [0.5, 4.0].

    Each record contributes one person's latest value per type. Missing and
    constant types retain their IPP weights. If the positive entropies have
    no spread, all types retain their IPP weights.

    >>> rows = [[("LOC", i % 2), ("SCHOOL", i)] for i in range(4)]
    >>> weights = compute_entropy_weights(rows)
    >>> weights["LOCATION"], weights["SCHOOL"], weights["DOB"]
    (0.5, 4.0, 3.0)
    """
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in training_records:
        for label, value in normalize_evidence(record).items():
            counts[label][value] += 1

    # A distribution has positive entropy exactly when it has multiple values.
    entropies = {
        label: _entropy(frequencies)
        for label, frequencies in counts.items()
        if len(frequencies) > 1
    }
    weights = BASE_WEIGHTS.copy()
    if len(entropies) < 2:
        return weights

    low, high = min(entropies.values()), max(entropies.values())
    # Avoid stretching a floating-point rounding difference across the range.
    if isclose(low, high, rel_tol=1e-15):
        return weights

    for label, entropy in entropies.items():
        fraction = (entropy - low) / (high - low)
        weights[label] = round(0.5 + 3.5 * fraction, 3)
    return weights


class DialogueSplit(NamedTuple):
    """Disjoint dialogue IDs for fitting, parameter selection and final evaluation."""

    train: tuple[str, ...]
    calibration: tuple[str, ...]
    test: tuple[str, ...]


class TrainingStatistics(NamedTuple):
    rarity: RarityEstimator
    entropy_weights: dict[str, float]


def _check_id(value: str) -> None:
    if not isinstance(value, str):
        raise TypeError("Dialogue and group IDs must be strings.")
    if not value or value != value.strip():
        raise ValueError("IDs must be nonempty and free of surrounding whitespace.")


def split_dialogues(
    dialogue_ids: Iterable[str],
    *,
    group_ids: Mapping[str, str] | None = None,
    seed: int = 42,
) -> DialogueSplit:
    """Partition whole dialogues by ID, independently of evidence and onset labels.

    Supply a group ID per dialogue when several dialogues share a person.
    Reserve one fifth of the groups (rounded, at least one) for calibration
    and another fifth for testing. The remaining groups form the training set.

    >>> split = split_dialogues(["a", "b", "c", "d", "e"])
    >>> len(split.train), len(split.calibration), len(split.test)
    (3, 1, 1)
    """
    if isinstance(dialogue_ids, (str, bytes)):
        raise TypeError("Pass a collection of dialogue IDs.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("The seed must be an integer.")

    groups: dict[str, list[str]] = defaultdict(list)
    seen = set()
    for key in dialogue_ids:
        _check_id(key)
        if key in seen:
            raise ValueError("Duplicate dialogue ID.")
        seen.add(key)
        group = key
        if group_ids is not None:
            if key not in group_ids:
                raise ValueError("Every dialogue needs a group ID.")
            group = group_ids[key]
            _check_id(group)
        groups[group].append(key)

    if len(groups) < 3:
        raise ValueError("Three independent groups are required.")
    # Sorting before shuffling makes the assignment independent of input order.
    order = sorted(groups)
    Random(seed).shuffle(order)
    size = max(1, round(len(order) / 5))

    def members(keys: list[str]) -> tuple[str, ...]:
        return tuple(key for group in keys for key in sorted(groups[group]))

    return DialogueSplit(
        train=members(order[2 * size:]),
        calibration=members(order[:size]),
        test=members(order[size:2 * size]),
    )


def _check_partitions(split: DialogueSplit) -> None:
    ids = split.train + split.calibration + split.test
    if not all(split) or len(set(ids)) != len(ids):
        raise ValueError("Partitions must be nonempty and have distinct IDs.")


def fit_training_statistics(
    split: DialogueSplit,
    evidence_by_id: Mapping[str, Iterable[tuple[str, str | int]]],
) -> TrainingStatistics:
    """Fit both estimators using only observed evidence in the training set.

    Supply each dialogue's (type, value) pairs in observation order.
    Calibration and test records need not be present in the mapping.
    """
    _check_partitions(split)

    # Snapshot each training stream once so both estimators see the same pairs.
    records = []
    for key in split.train:
        if key not in evidence_by_id:
            raise KeyError("Missing training dialogue.")
        records.append(tuple(evidence_by_id[key]))
    return TrainingStatistics(
        rarity=RarityEstimator(records),
        entropy_weights=compute_entropy_weights(records),
    )


class ThresholdSelection(NamedTuple):
    threshold: float
    metrics: OnsetMetrics


def select_threshold(
    calibration_traces: Iterable[tuple[Sequence[float], int | None]],
    *,
    baseline_ow_at_5: float,
) -> ThresholdSelection | None:
    """Select a raw IPP threshold for one fixed set of weights.

    Supply the baseline OW@5 measured on the same calibration dialogues.
    Require at least 95% of that rate. Prefer higher OW@5, higher coverage,
    smaller MAE, then a lower threshold. Return None if no candidate qualifies.

    >>> traces = [([0, 4.5, 5], 3)]
    >>> choice = select_threshold(traces, baseline_ow_at_5=1.0)
    >>> choice.threshold, choice.metrics.mae
    (4.5, 0.0)
    """
    _check_number(baseline_ow_at_5, "baseline_ow_at_5")
    if not 0 <= baseline_ow_at_5 <= 1:
        raise ValueError("Baseline OW@5 must be between 0 and 1.")

    # With score > threshold, decisions change at observed scores. Zero
    # covers the first interval even when every observed score is positive.
    thresholds = {0.0}
    traces = []
    for scores, onset in _valid_traces(calibration_traces):
        values = tuple(scores)
        for score in values:
            _check_number(score, "score")
            if score < 0:
                raise ValueError("Raw IPP scores must be nonnegative.")
            thresholds.add(score)
        traces.append((values, onset))

    if not traces:
        return None

    # Allow one rounding step at equality, e.g. 19/53 vs 0.95 * (20/53).
    minimum = nextafter(0.95 * baseline_ow_at_5, -inf)
    best = best_rank = None
    for threshold in sorted(thresholds):
        result = evaluate_onset(traces, threshold)
        if result is None or result.ow_at_5 < minimum:
            continue
        mae = result.mae if result.mae is not None else inf
        rank = (result.ow_at_5, result.coverage, -mae, -threshold)
        if best_rank is None or rank > best_rank:
            best = ThresholdSelection(threshold, result)
            best_rank = rank
    return best


def sample_weights(count: int = 1_000, *, seed: int = 7) -> list[dict[str, float]]:
    """Draw identification weights independently with replacement.

    Each weight is in [0.5, 4.0] in steps of 0.5. The seed determines the
    sequence, so increasing count preserves the earlier candidates.

    >>> tuple(sample_weights(1)[0].values())
    (3.0, 1.5, 3.5, 0.5, 1.0, 1.0, 3.0)
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("The candidate count must be an integer.")
    if count < 0:
        raise ValueError("The candidate count must be nonnegative.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("The seed must be an integer.")

    # Draw order fixes which attribute receives each value from the seeded stream.
    labels = ("DOB", "ZIP5", "LOCATION", "OCCUPATION", "ORG", "SCHOOL", "AGE")
    levels = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    rng = Random(seed)
    return [
        {label: rng.choice(levels) for label in labels}
        for _ in range(count)
    ]


class WeightSelection(NamedTuple):
    """The winning draw (numbered from one) and its calibration results."""

    candidate_number: int
    weights: dict[str, float]
    threshold: float
    metrics: OnsetMetrics
    auroc: float
    baseline_ow_at_5: float


_Turn = Iterable[tuple[str, str | int]]


def random_search(
    split: DialogueSplit,
    dialogues_by_id: Mapping[str, tuple[Iterable[_Turn], int | None]],
    *,
    count: int = 1_000,
    seed: int = 7,
    rarity: RarityEstimator | None = None,
    strength: float = 0.10,
) -> WeightSelection | None:
    """Maximize calibration AUROC subject to the baseline OW@5 constraint.

    Each dialogue supplies (turns, onset). A turn holds all active (type, value)
    pairs for one person at that turn. Onsets are one-based, used only for
    evaluation. Only the calibration IDs need to be present.

    Supply a rarity estimator fitted on training data only. The IPP baseline
    stays fixed. Both threshold selection and AUROC use the same adjusted
    scores. Omit rarity or set strength to zero to disable the adjustment.
    Reuse the same estimator and strength when scoring the winning weights.

    For each draw, select_threshold chooses its own raw score boundary and
    enforces 95% of baseline OW@5. Equal AUROCs keep the earlier draw.
    Return None if no draw qualifies with a defined AUROC.

    >>> split = DialogueSplit(("a",), ("b",), ("c",))
    >>> turns = [[("DOB", "d")], [("DOB", "d"), ("ORG", "o")]]
    >>> best = random_search(split, {"b": (turns, 2)}, count=2)
    >>> best.candidate_number, best.threshold, best.auroc
    (1, 3.0, 1.0)
    """
    _check_partitions(split)
    _check_number(strength, "strength")
    if strength < 0:
        raise ValueError("strength must be nonnegative.")

    candidates = sample_weights(count, seed=seed)
    if not candidates:
        return None

    # Freeze one-shot inputs once so every draw sees the same observations.
    dialogues = []
    for key in split.calibration:
        if key not in dialogues_by_id:
            raise KeyError("Missing calibration dialogue.")
        turns, onset = dialogues_by_id[key]
        if onset is not None:
            dialogues.append(([normalize_evidence(turn) for turn in turns], onset))

    baseline = evaluate_onset(
        ([compute_base_score(active).score for active in turns], onset)
        for turns, onset in dialogues
    )
    if baseline is None:
        return None

    best = None
    for number, weights in enumerate(candidates, start=1):
        traces = []
        for turns, onset in dialogues:
            scores = [
                compute_calibrated_score(
                    active.items(),
                    id_weights=weights,
                    rarity=rarity,
                    strength=strength,
                ).score
                for active in turns
            ]
            traces.append((scores, onset))

        choice = select_threshold(traces, baseline_ow_at_5=baseline.ow_at_5)
        if choice is None:
            continue

        # AUROC depends on raw scores, so compute it once per eligible draw.
        auroc = compute_auroc(traces)
        if auroc is not None and (best is None or auroc > best.auroc):
            best = WeightSelection(
                candidate_number=number,
                weights=weights,
                threshold=choice.threshold,
                metrics=choice.metrics,
                auroc=auroc,
                baseline_ow_at_5=baseline.ow_at_5,
            )
    return best
