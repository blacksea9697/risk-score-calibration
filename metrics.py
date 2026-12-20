"""First alarms and turn-level discrimination from raw dialogue scores.

Batch input consists of (scores, onset) pairs. Both predicted and annotated
turns start at 1. Empty traces are skipped. For false alarm rate and overall
AUROC, None means no onset during the dialogue. Exclude unlabeled dialogues
before calling these two metrics.
"""

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from math import isfinite
from typing import NamedTuple

from scoring import IPP_THETA


class OnsetMetrics(NamedTuple):
    n_valid: int
    ow_at_5: float
    coverage: float
    mae: float | None
    early_trigger: float


def _check_number(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite.")


def first_crossing(scores: Iterable[float], threshold: float = IPP_THETA) -> int | None:
    """Return the first turn strictly above threshold, or None if never crossed.

    >>> first_crossing([0, 4.5, 5, 2])
    3
    """
    _check_number(threshold, "threshold")
    for turn, score in enumerate(scores, start=1):
        _check_number(score, "score")
        if score > threshold:
            return turn
    return None


def _checked_traces(
    traces: Iterable[tuple[Sequence[float], int | None]],
) -> Iterator[tuple[Sequence[float], int | None]]:
    """Skip empty dialogues and validate each annotated onset."""
    for scores, onset in traces:
        if len(scores) == 0:
            continue
        if onset is not None:
            if isinstance(onset, bool) or not isinstance(onset, int):
                raise TypeError("The onset turn must be an integer.")
            if not 1 <= onset <= len(scores):
                raise ValueError("The onset turn must lie within the trace.")
        yield scores, onset


def _valid_traces(
    traces: Iterable[tuple[Sequence[float], int | None]],
) -> Iterator[tuple[Sequence[float], int]]:
    """Keep only dialogues with a known onset for timing and calibration."""
    for scores, onset in _checked_traces(traces):
        if onset is not None:
            yield scores, onset


def evaluate_onset(
    traces: Iterable[tuple[Sequence[float], int | None]],
    threshold: float = IPP_THETA,
) -> OnsetMetrics | None:
    """Evaluate first alarms. Return None if there are no eligible dialogues.

    OW@5 counts alarms within five turns of onset, including both boundaries.
    Early triggers precede onset by more than five turns. Both rates and
    coverage use all eligible dialogues. MAE uses detected dialogues only.

    >>> evaluate_onset([([0, 5], 2), ([1, 2], 1)])
    OnsetMetrics(n_valid=2, ow_at_5=0.5, coverage=0.5, mae=0.0, early_trigger=0.0)
    """
    _check_number(threshold, "threshold")
    valid = detected = within = early = total_error = 0
    for scores, onset in _valid_traces(traces):
        valid += 1
        alarm = first_crossing(scores, threshold)
        if alarm is None:
            continue
        offset = alarm - onset
        detected += 1
        total_error += abs(offset)
        within += abs(offset) <= 5
        early += offset < -5

    if not valid:
        return None
    return OnsetMetrics(
        n_valid=valid,
        ow_at_5=within / valid,
        coverage=detected / valid,
        mae=total_error / detected if detected else None,
        early_trigger=early / valid,
    )


def compute_false_alarm_rate(
    traces: Iterable[tuple[Sequence[float], int | None]],
    threshold: float = IPP_THETA,
) -> float | None:
    """Fraction of no-onset dialogues with at least one score above threshold.

    Count each nonempty dialogue with onset=None once, regardless of length
    or repeated alarms. Return None if there are no such dialogues.

    >>> compute_false_alarm_rate([([4.5], None), ([5, 6], None), ([1, 5], 2)])
    0.5
    """
    _check_number(threshold, "threshold")
    negatives = false_alarms = 0
    for scores, onset in _checked_traces(traces):
        if onset is not None:
            continue
        negatives += 1
        if first_crossing(scores, threshold) is not None:
            false_alarms += 1
    return false_alarms / negatives if negatives else None


def compute_auroc(
    traces: Iterable[tuple[Sequence[float], int | None]],
) -> float | None:
    """Pool only dialogues with an onset. The onset turn is the first positive.

    Compute once per set of scores, independently of the alarm threshold.
    Return None if either class is missing.

    >>> compute_auroc([([0, 1, 1, 2], 3)])
    0.875
    """
    return _pooled_auroc(_valid_traces(traces))


def compute_overall_auroc(
    traces: Iterable[tuple[Sequence[float], int | None]],
) -> float | None:
    """Pool all turns, including every turn of no-onset dialogues as negative.

    In dialogues with an onset, turns from the onset onward are positive.
    Each turn has equal weight. Return None if either class is missing.

    >>> compute_overall_auroc([([1, 5], 2), ([4.5], None), ([5, 6], None)])
    0.625
    """
    return _pooled_auroc(_checked_traces(traces))


def _pooled_auroc(
    traces: Iterable[tuple[Sequence[float], int | None]],
) -> float | None:
    """Compare the pooled score histograms for the requested population."""
    before: Counter[float] = Counter()
    after: Counter[float] = Counter()
    for scores, onset in traces:
        for turn, score in enumerate(scores, start=1):
            _check_number(score, "score")
            counts = before if onset is None or turn < onset else after
            counts[score] += 1

    if not before or not after:
        return None

    # A positive beats every lower negative and ties earn half a win.
    # Count in half units to keep the sum exact until the final division.
    lower = twice_wins = 0
    for score in sorted(before.keys() | after.keys()):
        twice_wins += after[score] * (2 * lower + before[score])
        lower += before[score]
    return twice_wins / (2 * before.total() * after.total())
