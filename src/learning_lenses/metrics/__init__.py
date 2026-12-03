"""Description lengths and event probabilities from raw log likelihoods."""

from dataclasses import dataclass
from math import fsum, inf, isfinite, log, log2
from typing import Iterable, Mapping


def nats_to_bits(log_probability: float) -> float:
    """Convert a natural-log model score to log base two."""
    return log_probability / log(2)


def _logsum2(values: Iterable[float]) -> float:
    terms = tuple(values)
    if not terms:
        return -inf
    maximum = max(terms)
    if maximum == -inf:
        return -inf
    return maximum + log2(fsum(2 ** (value - maximum) for value in terms))


def _check_logs(scores: Mapping[str, float]) -> None:
    if not scores:
        raise ValueError("at least one outcome is required")
    if any(
        value != -inf and (not isfinite(value) or value > 0)
        for value in scores.values()
    ):
        raise ValueError("expected log probabilities in bits")
    if _logsum2(scores.values()) > 1e-6:
        raise ValueError("combined mass exceeds one. Check for overlapping outcomes")


def event_log2(
    scores: Mapping[str, float],
    event: Iterable[str],
    *,
    given: Iterable[str] | None = None,
) -> float | None:
    """Return log₂ mass of a union of disjoint outcomes, optionally conditional.

    The whole model output space is the default denominator. A zero-mass
    conditioning event has an undefined conditional probability.
    """
    _check_logs(scores)
    selected = set(event)
    base = set(scores if given is None else given)
    if not selected <= base <= scores.keys():
        raise ValueError(
            "event must be a subset of the conditioning and scored outcomes"
        )
    # Small positive log masses can arise from finite likelihood precision.
    numerator = min(0.0, _logsum2(scores[key] for key in sorted(selected)))
    if given is None:
        return numerator
    denominator = min(0.0, _logsum2(scores[key] for key in sorted(base)))
    return None if denominator == -inf else numerator - denominator


@dataclass(frozen=True)
class CodingLoss:
    total: float
    admissibility: float
    relevance: float | None
    discrimination: float | None


def coding_loss(
    scores: Mapping[str, float], truth: str, relevant: Iterable[str] | None = None
) -> CodingLoss:
    """Decompose −log₂ p(truth) over the scored vocabulary and relevant subset.

    The outcomes supplied in scores must be mutually exclusive events with
    probabilities normalized over the model's full output space.
    """
    subset = tuple(scores if relevant is None else relevant)
    if truth not in subset:
        raise ValueError("the relevant outcomes must include the truth")
    valid = event_log2(scores, scores)
    relevance = event_log2(scores, subset, given=scores)
    discrimination = event_log2(scores, [truth], given=subset)
    return CodingLoss(
        total=-scores[truth],
        admissibility=-valid,
        relevance=None if relevance is None else -relevance,
        discrimination=None if discrimination is None else -discrimination,
    )
