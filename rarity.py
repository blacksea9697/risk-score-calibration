"""Estimate value rarity from per-type frequencies in training records."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from math import isfinite
from typing import NamedTuple

from scoring import normalize_evidence


class RarityResult(NamedTuple):
    """The fitted probability is defined only for observed values."""

    probability: float | None

    @property
    def observed(self) -> bool:
        return self.probability is not None

    @property
    def rarity(self) -> float:
        return 0.0 if self.probability is None else 1.0 - self.probability


def _nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return float(value)


class RarityEstimator:
    """Fit once from training records, each containing one person's evidence.

    Each record contributes its latest value per type. A lookup leaves the
    training distribution unchanged.

    >>> estimator = RarityEstimator([[("LOC", "A")], [("LOC", "B")]])
    >>> estimator.get("LOCATION", "A")
    0.5
    >>> estimator.get_details("LOCATION", "C").observed
    False
    """

    def __init__(
        self,
        training_records: Iterable[Iterable[tuple[str, str | int]]],
        *,
        smoothing: float = 1.0,
    ) -> None:
        alpha = _nonnegative(smoothing, "smoothing")
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for record in training_records:
            for label, value in normalize_evidence(record).items():
                counts[label][value] += 1

        # Additive smoothing over the V distinct observed values of each type.
        # P(value | type) = (count + alpha) / (N + alpha * V).
        self._probabilities: dict[str, dict[str, float]] = {}
        for label, frequencies in counts.items():
            denominator = sum(frequencies.values()) + alpha * len(frequencies)
            if not isfinite(denominator):
                raise ValueError("The smoothing coefficient is too large.")
            self._probabilities[label] = {
                value: (count + alpha) / denominator
                for value, count in frequencies.items()
            }

    def get_details(self, attr_type: str, value: str | int) -> RarityResult:
        """Distinguish an unseen value from an observed value of rarity zero."""
        label, key = normalize_evidence([(attr_type, value)]).popitem()
        return RarityResult(self._probabilities.get(label, {}).get(key))

    def get(self, attr_type: str, value: str | int) -> float:
        """Return the rarity score, with zero adjustment for unseen values."""
        return self.get_details(attr_type, value).rarity

    def weight_multiplier(
        self, attr_type: str, value: str | int, *, strength: float = 0.10
    ) -> float:
        """Multiply the effective type weight by 1 + strength * rarity."""
        return 1.0 + _nonnegative(strength, "strength") * self.get(attr_type, value)
