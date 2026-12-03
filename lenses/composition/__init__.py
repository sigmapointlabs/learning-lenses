"""Paired natural-language and symbolic QA2-style worlds from S4."""

from fractions import Fraction
from itertools import permutations, product
from string import ascii_letters

import numpy as np

from learning_lenses.distributions import Trial
from learning_lenses.oracles import posterior

ARMS = ("00", "10", "01", "11", "flip_a", "flip_b", "direct", "direct_control")
PERMS = tuple(permutations(range(4)))
POINTS = {
    "objects": [
        "book",
        "key",
        "apple",
        "bag",
        "cup",
        "ball",
        "hat",
        "box",
        "ring",
        "bottle",
        "lamp",
        "coin",
    ],
    "people": [
        "John",
        "Mary",
        "Daniel",
        "Sandra",
        "James",
        "Anna",
        "Peter",
        "Alice",
        "David",
        "Emma",
        "Mike",
        "Julia",
    ],
    "locations": ["garden", "kitchen", "office", "bedroom"],
    "times": ["Today", "Yesterday"],
}


def make_rows(a, b, parents, donors, c, m):
    # Each row is (time, relation, source index, destination index).
    # Object index banks are [0..3] and [4..7], and likewise for people.
    # Today has target people as the possible holders. Yesterday uses the foil people.
    rows = []
    for time in range(2):
        obj_bank = time if c else 1 - time
        obj_map = a if (time, obj_bank) == (0, 0) else parents[time, obj_bank]
        pbank = 4 * time
        for j in range(4):
            rows.append((time, 0, 4 * obj_bank + list(obj_map).index(j), pbank + j))
        pgroup = time if m else 1 - time
        loc_map = b if (time, pgroup) == (0, 0) else donors[time, pgroup]
        for j in range(4):
            rows.append((time, 1, 4 * pgroup + list(loc_map).index(j), j))
    return rows


def decode(rows, x):
    a = {src: dst for t, r, src, dst in rows if t == 0 and r == 0 and src < 4}
    b = {src: dst for t, r, src, dst in rows if t == 0 and r == 1 and src < 4}
    assert len(a) in (0, 4) and len(b) in (0, 4)
    a = [a[i] for i in range(4)] if a else None
    b = [b[i] for i in range(4)] if b else None
    return posterior(
        product(PERMS if a is None else [tuple(a)], PERMS if b is None else [tuple(b)]),
        lambda pair: str(pair[1][pair[0][x]]),
    )


def render(row, names, kind):
    t, r, x, y = row
    time = names["times"][t]
    objects, people, locations = (names[k] for k in ("objects", "people", "locations"))
    stem = (objects if r != 1 else people)[x]
    tail = (people if r == 0 else locations)[y] if y >= 0 else ""
    if kind == "symbolic":
        line = f" {time} {stem} {'H' if r == 0 else 'L'} ->"
    elif r == 0:
        line = f" {time}, the {stem} {'is' if t == 0 else 'was'} held by"
    elif r == 1:
        line = f" {time}, {stem} {'is' if t == 0 else 'was'} in the"
    else:
        line = f" {time}, the {stem} {'is' if t == 0 else 'was'} in the"
    return line + (f" {tail}." if tail else "")


def panel(*, worlds=12, seed=20261201, aliases=None):
    """Yield each matched QA2 trial with its finite-world oracle.

    The two direct lookup arms are matched literal controls. Their factual
    truth is still scored when the exact association is withheld. The
    finite-world oracle applies to the factorial and rewire arms.
    """
    pool = (
        list(aliases)
        if aliases is not None
        else [x for x in ascii_letters if x not in "HLIlOo"]
    )
    if len(set(pool)) < 22 or len(pool) != len(set(pool)):
        raise ValueError("supply at least 22 distinct aliases")
    if any(not label.isalpha() or label in ("H", "L") for label in pool):
        raise ValueError(
            "aliases must be alphabetic strings distinct from the relation labels"
        )
    for w in range(worlds):
        gen = np.random.default_rng((seed, 243, w))
        natural = {
            key: (gen.permutation(values).tolist()[:8] if key != "times" else values)
            for key, values in POINTS.items()
        }
        seq = gen.choice(pool, 22, replace=False).tolist()
        symbolic = dict(
            objects=seq[:8], people=seq[8:16], locations=seq[16:20], times=seq[20:]
        )
        a, b = (gen.permutation(4).tolist() for _ in range(2))

        def donor_tables():
            return {
                (t, k): gen.permutation(4).tolist() for t in range(2) for k in range(2)
            }

        parents, locations = donor_tables(), donor_tables()
        for i in range(8):
            x = i % 4
            u = a[x]
            old = b[u]
            xa = int(gen.choice([j for j in range(4) if j != x]))
            ub = int(gen.choice([j for j in range(4) if j != u]))
            shifted_a = a.copy()
            shifted_a[x], shifted_a[xa] = shifted_a[xa], shifted_a[x]
            shifted_b = b.copy()
            shifted_b[u], shifted_b[ub] = shifted_b[ub], shifted_b[u]
            order = gen.permutation(16).tolist()
            y1 = int(gen.choice([j for j in range(4) if j != old]))
            control_order = gen.permutation(2).tolist()
            rows_by_arm = {
                k: make_rows(a, b, parents, locations, int(k[0]), int(k[1]))
                for k in ARMS[:4]
            }
            rows_by_arm["flip_a"] = make_rows(shifted_a, b, parents, locations, 1, 1)
            rows_by_arm["flip_b"] = make_rows(a, shifted_b, parents, locations, 1, 1)
            rows_by_arm["direct"] = [(0, 2, x, old), (1, 2, x + 4, y1)]
            rows_by_arm["direct_control"] = [(0, 2, x + 4, old), (1, 2, x, y1)]
            truths = {k: old for k in ARMS} | {
                "flip_a": b[shifted_a[x]],
                "flip_b": shifted_b[u],
            }
            for arm, rows in rows_by_arm.items():
                truth = str(truths[arm])
                probabilities = None
                if not arm.startswith("direct"):
                    probabilities = decode(rows, x)
                    expected = (
                        Fraction(1, 4) if arm in ("00", "10", "01") else Fraction(1)
                    )
                    if probabilities.get(truth) != expected or set(
                        probabilities.values()
                    ) != {expected}:
                        raise ValueError(
                            "the possession/location control leaks information"
                        )
                indices = control_order if arm.startswith("direct") else order
                for name, labels in (("natural", natural), ("symbolic", symbolic)):
                    lines = [render(rows[j], labels, name) for j in indices]
                    context = "\n".join(lines + [render((0, 2, x, -1), labels, name)])
                    values = {
                        str(j): " " + s for j, s in enumerate(labels["locations"])
                    }
                    yield (
                        Trial(str(w), str(i), arm, name, context, values, truth),
                        probabilities,
                    )
