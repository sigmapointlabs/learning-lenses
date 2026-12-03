"""Independent class and mapping evidence from S3a."""

from fractions import Fraction
from itertools import product

import numpy as np

from learning_lenses.distributions import Trial
from learning_lenses.oracles import posterior

ARMS = ("00", "10", "01", "11", "class_flip", "map_flip")


def layout(labels, gen):
    names = gen.permutation(labels)[:42].tolist()
    return dict(
        classes=[names[:8], names[8:16]],
        keys=[names[16:24], names[24:32]],
        board=names[32:34],
        bridge=names[34:36],
        ref=names[36:38],
        selectors=[names[38:40], names[40:42]],
        # Each of the four tables has its own independent permutation.
        # Tables on the other board cannot locate the query on this board.
        key_at_rank=[
            [gen.permutation(names[16 + 8 * g : 24 + 8 * g]).tolist() for g in range(2)]
            for b in range(2)
        ],
        class_bit=gen.integers(0, 2, (2, 2)).tolist(),
        bridge_rank=gen.integers(0, 8, (2, 2)).tolist(),
    )


def prompt(w, key, op, c, m, cls, rank, order):
    output = w["classes"]
    ops = w["selectors"]
    rows = []
    for b, board in enumerate(w["board"]):
        group = b if m else 1 - b
        table = w["key_at_rank"][b][group].copy()
        if b == 0 and group == 0:
            pos = table.index(key)
            table[pos], table[rank] = table[rank], table[pos]
        for j, src in enumerate(table):
            for h in range(2):
                rows.append((src, board, w["ref"][h], output[h][j], board))
        slot = b if c else 1 - b
        bit = w["class_bit"][b][slot]
        if b == 0 and slot == 0:
            bit = cls ^ op
        for i, src in enumerate(w["bridge"]):
            j = w["bridge_rank"][b][i]
            for h in range(2):
                rows.append((src, board, w["ref"][h], output[h][j], board))
                rows.append((src, board, ops[slot][bit ^ h], output[h][j], board))
    query = (key, w["board"][0], ops[0][op])
    arranged = [rows[i] for i in order]
    assert query not in [r[:3] for r in arranged]
    return arranged, query


def as_text(rows, query):
    return "\n".join(
        [f" {x} {b} {o} -> {y} {b2}" for x, b, o, y, b2 in rows]
        + [" " + " ".join(query) + " ->"]
    )


def panel(aliases, *, worlds=12, seed=20261201):
    """Yield trials and exact oracle posteriors for the two evidence factors."""
    for w in range(worlds):
        gen = np.random.default_rng((seed, 91, w))
        graph = layout(aliases, gen)
        values = sum(graph["classes"], [])
        continuations = {str(i): " " + s for i, s in enumerate(values)}
        for op in range(2):
            for i, key in enumerate(graph["keys"][0]):
                h = graph["class_bit"][0][0] ^ op
                j = graph["key_at_rank"][0][0].index(key)
                foil = int(gen.choice([r for r in range(8) if r != j]))
                order = gen.permutation(48).tolist()
                for arm in ARMS:
                    c, m = map(int, arm) if arm in ARMS[:4] else (1, 1)
                    cls = h ^ int(arm == "class_flip")
                    rank = foil if arm == "map_flip" else j
                    rows, query = prompt(graph, key, op, c, m, cls, rank, order)
                    weights = posterior(
                        product(range(2), range(8)),
                        lambda state: str(state[0] * 8 + state[1]),
                        consistent=lambda state: (
                            prompt(graph, key, op, c, m, *state, order)[0] == rows
                        ),
                    )
                    expected = Fraction(1, (1 if c else 2) * (1 if m else 8))
                    truth = str(cls * 8 + rank)
                    if weights.get(truth) != expected or set(weights.values()) != {
                        expected
                    }:
                        raise ValueError(
                            "class or mapping evidence leaks latent information"
                        )
                    trial = Trial(
                        str(w),
                        str(op * 8 + i),
                        arm,
                        "symbolic",
                        as_text(rows, query),
                        continuations,
                        truth,
                        tuple(str(cls * 8 + r) for r in range(8)),
                    )
                    yield trial, weights
