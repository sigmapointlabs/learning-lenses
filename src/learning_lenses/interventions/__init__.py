"""Signed contrasts for matched interventions."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class FactorialEffects:
    both: float
    a_without_b: float
    a_with_b: float
    b_without_a: float
    b_with_a: float
    interaction: float


def factorial(
    loss00: float, loss10: float, loss01: float, loss11: float
) -> FactorialEffects:
    """Evaluate a two-factor design in loss units. Positive means bits saved."""
    if not all(isfinite(v) for v in (loss00, loss10, loss01, loss11)):
        raise ValueError("factorial arithmetic needs finite losses")
    return FactorialEffects(
        both=loss00 - loss11,
        a_without_b=loss00 - loss10,
        a_with_b=loss01 - loss11,
        b_without_a=loss00 - loss01,
        b_with_a=loss10 - loss11,
        interaction=loss10 + loss01 - loss00 - loss11,
    )


def reversal(
    before_old: float, after_old: float, before_new: float, after_new: float
) -> tuple[float, float]:
    """Measure loss of support for the old truth and gain for the new truth.

    Supply log₂ probabilities of the same events before and after the rewire.
    They may be raw probabilities or conditional on a prespecified set.
    """
    if not all(isfinite(v) for v in (before_old, after_old, before_new, after_new)):
        raise ValueError("reversal shifts need finite log probabilities")
    return before_old - after_old, after_new - before_new
