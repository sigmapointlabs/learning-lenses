"""World-level contrasts and paired bootstrap used in the trajectory studies."""

from dataclasses import dataclass
from math import isfinite
from statistics import mean
from typing import Hashable, Mapping

import numpy as np


def world_means(items: Mapping[tuple[str, str], float]) -> dict[str, float]:
    """Weight each item equally within its world."""
    if not items or not all(isfinite(v) for v in items.values()):
        raise ValueError("expected finite scores for at least one item")
    worlds: dict[str, list[float]] = {}
    for (world, _), value in items.items():
        worlds.setdefault(world, []).append(value)
    return {world: mean(values) for world, values in worlds.items()}


def paired_world_effects(
    treatment: Mapping[tuple[str, str], float], control: Mapping[tuple[str, str], float]
) -> dict[str, float]:
    """Compute treatment minus control on matched items before averaging."""
    if treatment.keys() != control.keys():
        raise ValueError("treatment and control must have the same world/item keys")
    return world_means({key: value - control[key] for key, value in treatment.items()})


@dataclass(frozen=True)
class Estimate:
    mean: float
    interval: tuple[float, float]
    positive_worlds: int
    worlds: int


def bootstrap_worlds(
    contrasts: Mapping[Hashable, Mapping[str, float]],
    *,
    seed: int | tuple[int, ...],
    resamples: int = 4000,
    confidence: float = 0.95,
    simultaneous: bool = False,
) -> dict[Hashable, Estimate]:
    """Resample whole worlds jointly for an explicitly supplied contrast family."""
    if not contrasts or resamples < 1 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap specification")
    names = sorted(next(iter(contrasts.values())))
    if len(names) < 2 or any(set(row) != set(names) for row in contrasts.values()):
        raise ValueError("all contrasts must share at least two independent worlds")
    values = np.array([[row[name] for name in names] for row in contrasts.values()])
    if not np.isfinite(values).all():
        raise ValueError("bootstrap requires finite world-level contrasts")
    indices = np.random.default_rng(seed).integers(
        len(names), size=(resamples, len(names))
    )
    means = values.mean(axis=1)
    replicates = values[:, indices].mean(axis=2)
    if simultaneous:
        radius = np.quantile(
            np.abs(replicates - means[:, None]).max(axis=0), confidence
        )
        low, high = means - radius, means + radius
    else:
        tail = (1 - confidence) / 2
        low, high = np.quantile(replicates, [tail, 1 - tail], axis=1)
    return {
        key: Estimate(
            float(avg), (float(lo), float(hi)), int((row > 0).sum()), len(names)
        )
        for key, avg, lo, hi, row in zip(
            contrasts, means, low, high, values, strict=True
        )
    }


def trajectory_differences(
    first: Mapping[Hashable, Mapping[str, float]],
    second: Mapping[Hashable, Mapping[str, float]],
) -> dict[tuple[Hashable, Hashable], dict[str, float]]:
    """Compare the change in two measures across each ordered checkpoint pair.

    Supply both series in training order. The result is the change in the
    second measure minus the change in the first measure.
    """
    steps = list(first)
    if len(steps) < 2 or steps != list(second):
        raise ValueError("the trajectories must share ordered checkpoints")
    worlds = first[steps[0]].keys()
    if not worlds or any(
        row.keys() != worlds for series in (first, second) for row in series.values()
    ):
        raise ValueError("the trajectories must use the same worlds")
    return {
        (a, b): {
            world: (second[b][world] - second[a][world])
            - (first[b][world] - first[a][world])
            for world in worlds
        }
        for a, b in zip(steps, steps[1:])
    }
