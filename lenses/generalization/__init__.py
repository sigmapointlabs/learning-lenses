"""Held-out coordinate combinations from S2a.2."""

from collections import Counter

import numpy as np

from lenses import retention as rec

LEVELS = (0, 1, 2, 4)
ARMS = ("structured", "control", "counterfactual")


def ident(active, fixed, op):
    return (active * 8 + fixed) if op == 0 else (fixed * 8 + active)


def coordinate(state, axis):
    return divmod(state, 8)[axis]


def checked_contexts(prompts, encode, op, target):
    ids = [encode("\n".join(lines)) for lines in prompts]
    assert (
        all(len(lines) == 13 for lines in prompts)
        and len(set(len(x) for x in ids)) == 1
    )
    tokens = [lines[-1] for lines in prompts]
    assert len(set(tokens)) == 1
    for lines in prompts:
        assert all(
            line.rsplit(" ->", 1)[0] != lines[-1].rsplit(" ->", 1)[0]
            for line in lines[:-1]
        )
    reference = prompts[0]
    allowed = set()
    for r in range(12):
        parts = reference[r].split()
        prior = "\n".join(reference[:r]) + ("\n" if r else "")
        if op == 1:
            prior += " " + parts[0]
        position = len(encode(prior))
        assert encode(" " + parts[op]) == [ids[0][position]]
        allowed.add(position)
        for other in prompts[1:]:
            pp = other[r].split()
            assert all(a == b for k, (a, b) in enumerate(zip(parts, pp)) if k != op)
    for lines, encoded in zip(prompts, ids):
        assert Counter(encoded) == Counter(ids[0])
        assert {i for i, (a, b) in enumerate(zip(encoded, ids[0])) if a != b} <= allowed
        text = "\n".join(lines)
        assert all(
            encode(text + raw) == encoded + encode(raw) and len(encode(raw)) == 2
            for raw in target
        )
    return [
        dict(arm=arm, ids=encoded, text="\n".join(lines))
        for arm, lines, encoded in zip(ARMS, prompts, ids)
    ]


def build_item(world, i, start, op, names, gen, encode):
    a, z = coordinate(start, op), coordinate(start, 1 - op)
    true = {x: (x + 1) % 8 for x in range(8)}
    y, f = true[a], (a - 1) % 8
    aliases = {y: f, f: y}

    def pi(x):
        return aliases.get(x, x)

    changed = {x: pi(true[pi(x)]) for x in range(8)}
    assert changed[a] == f
    cycle = [0]
    for _ in range(7):
        cycle.append(changed[cycle[-1]])
    assert len(set(cycle)) == 8 and changed[cycle[-1]] == 0
    stable = [x for x in true if true[x] == changed[x] and x != a]
    distractors = gen.permutation([true[x] for x in stable]).tolist()
    assert (
        len(distractors) == 4
        and len(set(distractors)) == 4
        and y not in distractors
        and f not in distractors
    )
    fixed = gen.choice([x for x in range(8) if x != z], 4, replace=False).tolist()
    order = gen.permutation(4).tolist()
    inverse = {v: k for k, v in true.items()}
    inverse_changed = {v: k for k, v in changed.items()}
    all_blocks = []
    for h, c in zip(distractors, fixed):
        outs = [y, f, h]
        real = [inverse[k] for k in outs]
        alt = [inverse_changed[k] for k in outs]
        null = [real[2], real[1], real[0]]
        assert real[0] == alt[1] == null[2] == a
        assert sorted(real) == sorted(alt) == sorted(null)
        background = gen.choice(stable, 3, replace=False).tolist()
        choose = gen.permutation(3).tolist()

        def render(keys, outputs):
            return [
                rec.line(ident(keys[j], c, op), op, ident(outputs[j], c, op), names)
                for j in choose
            ]

        all_blocks.append(
            [
                render(real, outs),
                render(null, outs),
                render(alt, outs),
                render(background, [true[x] for x in background]),
            ]
        )
    target = [rec.pair(ident(k, z, op), names) for k in (y, f)]
    target_ids = [encode(t) for t in target]
    assert (
        target_ids[0][1 - op] == target_ids[1][1 - op]
        and target_ids[0][op] != target_ids[1][op]
    )
    out = []
    for m in LEVELS:
        active = set(order[:m])
        prompts = [
            [
                line
                for j, b in enumerate(all_blocks)
                for line in b[k if j in active else 3]
            ]
            + [rec.prefix(start, op, names)]
            for k in range(3)
        ]
        if m == 0:
            assert prompts.count(prompts[0]) == 3
        out.append(dict(m=m, contexts=checked_contexts(prompts, encode, op, target)))
    assert len(set(len(c["ids"]) for m in out for c in m["contexts"])) == 1
    return dict(
        world=world,
        item=i,
        op=op,
        source=start,
        true_output=ident(y, z, op),
        changed_output=ident(f, z, op),
        support_coordinates=fixed,
        activation_order=order,
        distractors=distractors,
        target_text=target,
        target_ids=target_ids,
        doses=out,
    )


def panel(encode, aliases, *, worlds=12, seed=20261201):
    """Freeze nested evidence doses with matched and rewired controls."""
    for w in range(worlds):
        gen = np.random.default_rng((seed, 61, w))
        names = {"letters": gen.choice(aliases, 18, replace=False).tolist()}
        i = 0
        for op in (0, 1):
            for start in gen.choice(64, 8, replace=False).tolist():
                data = build_item(w, i, start, op, names, gen, encode)
                for dose in data["doses"]:
                    for context in dose["contexts"]:
                        yield rec.slot_trial(
                            w,
                            i,
                            f"{dose['m']}:{context['arm']}",
                            context["text"],
                            names["letters"],
                            op,
                            data["target_text"],
                            int(context["arm"] == "counterfactual"),
                        )
                i += 1
