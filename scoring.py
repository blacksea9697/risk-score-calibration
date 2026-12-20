"""IPP risk scores for the active attributes of one person at one turn.

IPP and RULE_A follow Applied Sciences 16, 3680, section 4.5.2.
"""

from collections.abc import Iterable, Mapping
from math import fsum, isfinite
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from rarity import RarityEstimator


IPP_THETA = 4.5

BASE_WEIGHTS = {
    "DOB": 3.0,
    "ZIP5": 2.5,
    "LOCATION": 2.0,
    "OCCUPATION": 1.5,
    "ORG": 1.5,
    "SCHOOL": 1.5,
    "AGE": 1.0,
}

SENSITIVITY_WEIGHTS = {
    "DOB": 0.0,
    "ZIP5": 1.5,
    "LOCATION": 1.0,
    "OCCUPATION": 1.0,
    "ORG": 0.5,
    "SCHOOL": 0.0,
    "AGE": 0.0,
}

ALIASES = {
    "LOC": "LOCATION",
    "ROLE": "OCCUPATION",
    "ORGANIZATION": "ORG",
    "AGE_BAND": "AGE",
}


class ScoreResult(NamedTuple):
    score: float
    is_danger: bool


def normalize_type(label: str) -> str:
    """Return the canonical quasi-identifier type."""
    if not isinstance(label, str):
        raise TypeError("An attribute label must be a string.")
    key = label.strip().upper()
    key = ALIASES.get(key, key)
    if key not in BASE_WEIGHTS:
        raise ValueError(f"Unknown attribute type: {key!r}")
    return key


def normalize_evidence(
    pairs: Iterable[tuple[str, str | int]],
) -> dict[str, str]:
    """Keep the latest value for each type in chronological input order."""
    if isinstance(pairs, (str, bytes)):
        raise TypeError("Pass a collection of (type, value) pairs.")
    active = {}
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError("Each attribute must be a (type, value) pair.")
        label, value = pair
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise TypeError("An attribute value must be text or an integer.")
        text = str(value).strip().casefold()
        if not text:
            raise ValueError("An attribute value cannot be empty.")
        active[normalize_type(label)] = text
    return active


def _score(weights: Iterable[float], threshold: float) -> ScoreResult:
    if isinstance(threshold, bool) or not isfinite(threshold):
        raise ValueError("The threshold must be finite.")

    # IPP equation (4) adds both bonuses from the third distinct type onward.
    contributions = tuple(weights)
    count = len(contributions)
    bonus = (0.5 if count >= 2 else 0.0) + (1.0 if count >= 3 else 0.0)
    score = fsum(contributions) + bonus
    return ScoreResult(score, score > threshold)


def compute_base_score(
    labels: Iterable[str], *, threshold: float = IPP_THETA
) -> ScoreResult:
    """Apply the fixed IPP weights and the strict RULE_A threshold."""
    if isinstance(labels, str):
        raise TypeError("Pass a collection of labels, e.g. ['AGE'].")
    types = {normalize_type(label) for label in labels}
    return _score((BASE_WEIGHTS[t] for t in types), threshold)


def compute_calibrated_score(
    pairs: Iterable[tuple[str, str | int]],
    *,
    id_weights: Mapping[str, float] | None = None,
    threshold: float = IPP_THETA,
    rarity: "RarityEstimator | None" = None,
    strength: float = 0.10,
) -> ScoreResult:
    """Use the larger of identification and sensitivity weights per type.

    Supply one weight per active canonical type. The default uses BASE_WEIGHTS.
    A fitted rarity estimator scales each positive weight after the sensitivity
    floor, before the diversity bonus. Unseen values keep their original weight.
    Omit rarity or set strength to zero to disable the adjustment.
    """
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise TypeError("strength must be numeric.")
    if not isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative.")

    active = normalize_evidence(pairs)
    weights = BASE_WEIGHTS if id_weights is None else id_weights
    contributions = []
    for label, value in active.items():
        if label not in weights:
            raise ValueError(f"Missing identification weight for {label}")
        weight = weights[label]
        if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid identification weight for {label}")
        effective = max(weight, SENSITIVITY_WEIGHTS[label])
        if effective == 0:
            continue
        if rarity is not None and strength > 0:
            effective *= rarity.weight_multiplier(label, value, strength=strength)
            if not isfinite(effective):
                raise ValueError(f"Adjusted weight for {label} must be finite.")
        contributions.append(effective)
    return _score(contributions, threshold)
