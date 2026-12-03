"""Exact finite-world posterior checks and oracle coding costs."""

from collections import defaultdict
from fractions import Fraction
from math import fsum, log2
from typing import Callable, Hashable, Iterable, Mapping, TypeVar

State = TypeVar("State")
Outcome = TypeVar("Outcome", bound=Hashable)


def posterior(
    states: Iterable[State],
    outcome: Callable[[State], Outcome],
    *,
    consistent: Callable[[State], bool] = lambda state: True,
    weight: Callable[[State], int | Fraction] = lambda state: 1,
) -> dict[Outcome, Fraction]:
    """Sum exact prior weights of compatible states and normalize them."""
    totals: dict[Outcome, Fraction] = defaultdict(Fraction)
    for state in states:
        if consistent(state):
            raw = weight(state)
            if not isinstance(raw, (int, Fraction)) or raw < 0:
                raise ValueError(
                    "oracle weights must be nonnegative integers or fractions"
                )
            if raw:
                totals[outcome(state)] += raw
    normalizer = sum(totals.values())
    if not normalizer:
        raise ValueError("no prior mass is compatible with the evidence")
    return {key: mass / normalizer for key, mass in totals.items()}


def entropy_bits(probabilities: Mapping[Outcome, Fraction]) -> float:
    """Compute the ideal expected loss of a validated posterior distribution."""
    if any(p < 0 for p in probabilities.values()) or sum(probabilities.values()) != 1:
        raise ValueError("expected a normalized probability distribution")
    return fsum(
        -float(p) * (log2(p.numerator) - log2(p.denominator))
        for p in probabilities.values()
        if p
    )
