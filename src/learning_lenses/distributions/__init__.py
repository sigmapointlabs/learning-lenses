"""Observation, intervention and rendering identities for an evaluation panel."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping


@dataclass(frozen=True)
class Trial:
    """One conditional prediction in one representation of a logical item.

    Continuation keys identify outcomes across representations. Values are the
    exact strings to score, including boundary whitespace. Relevant outcomes
    default to the entire listed vocabulary.
    """

    world: str
    item: str
    condition: str
    representation: str
    context: str
    continuations: Mapping[str, str]
    truth: str
    relevant: tuple[str, ...] | None = None

    def __post_init__(self):
        candidates = dict(self.continuations)
        if (
            not candidates
            or any(not isinstance(s, str) or not s for s in candidates.values())
            or len(set(candidates.values())) != len(candidates)
        ):
            raise ValueError("continuations must be distinct nonempty strings")
        relevant = tuple(candidates if self.relevant is None else self.relevant)
        if (
            len(set(relevant)) != len(relevant)
            or not set(relevant) <= candidates.keys()
            or self.truth not in relevant
        ):
            raise ValueError("the relevant set must be a subset containing the truth")
        object.__setattr__(self, "continuations", MappingProxyType(candidates))
        object.__setattr__(self, "relevant", relevant)

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.world, self.item, self.condition, self.representation)


def pair_representations(
    trials: Iterable[Trial], first: str, second: str
) -> list[tuple[Trial, Trial]]:
    """Match two renderings of the same logical items and interventions."""
    if first == second:
        raise ValueError("use two different representations")
    forms: dict[str, dict[tuple[str, str, str], Trial]] = {first: {}, second: {}}
    for trial in trials:
        if trial.representation in forms:
            group = forms[trial.representation]
            key = trial.key[:3]
            if key in group:
                raise ValueError(f"duplicate trial {trial.key}")
            group[key] = trial
    if not forms[first] or forms[first].keys() != forms[second].keys():
        raise ValueError("representations must contain the same items and conditions")
    pairs = [(a, forms[second][key]) for key, a in forms[first].items()]
    for a, b in pairs:
        if (
            a.truth != b.truth
            or a.continuations.keys() != b.continuations.keys()
            or set(a.relevant) != set(b.relevant)
        ):
            raise ValueError(
                f"the renderings disagree on the outcome space for {a.key[:3]}"
            )
    return pairs
