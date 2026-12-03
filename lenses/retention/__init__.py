"""Literal recurrence from S2a.1, in bits per transformed coordinate."""

import numpy as np

from learning_lenses.distributions import Trial

FILLERS = 8
N = 8
STATES = N * N
CONDITIONS = ("base0", "true0", "base8", "true8", "foil0", "foil_base0")


def base_table():
    return np.array(
        [
            [((s // N + 1) % N) * N + s % N for s in range(STATES)],
            [(s // N) * N + (s % N + 1) % N for s in range(STATES)],
        ]
    )


def fmt_symbols(n):
    return n["letters"][:8], n["letters"][8:16], n["letters"][16:]


def pair(state, names):
    x, y, _ = fmt_symbols(names)
    i, j = divmod(state, 8)
    return f" {x[i]} {y[j]}"


def prefix(state, op, names):
    return f"{pair(state, names)} {fmt_symbols(names)[2][op]} ->"


def line(state, op, target, names):
    return prefix(state, op, names) + pair(target, names)


def change_slot(state, op):
    return divmod(state, 8)[op]


def build_world(w, atoms, encode, *, seed=20261201):
    gen = np.random.default_rng((seed, 51, w))
    names = {"letters": gen.choice(atoms, 18, replace=False).tolist()}
    map_ = base_table()
    inverse = np.argsort(map_, axis=1)
    items = []
    for op in (0, 1):
        for start in gen.choice(64, 8, replace=False).tolist():
            good = int(map_[op, start])
            changed = [
                s
                for s in range(64)
                if s not in (start, good)
                and change_slot(s, 1 - op) == change_slot(good, 1 - op)
            ]
            foil = int(gen.choice(changed))
            neutral_good = int(inverse[1 - op, good])
            neutral_foil = int(inverse[1 - op, foil])
            unavailable = {start, good, foil, neutral_good, neutral_foil}
            eligible = [
                (s, a, int(map_[a, s]))
                for a in (0, 1)
                for s in range(64)
                if s not in unavailable
                and int(map_[a, s]) not in unavailable
                and not (a == op and change_slot(start, op) == change_slot(s, op))
            ]
            filler_keys = [
                eligible[int(i)]
                for i in gen.choice(len(eligible), FILLERS, replace=False)
            ]
            fill = [line(s, a, t, names) for s, a, t in filler_keys]
            b = line(neutral_good, 1 - op, good, names)
            f = line(neutral_foil, 1 - op, foil, names)
            true = line(start, op, good, names)
            cf = line(start, op, foil, names)
            prompts = [
                fill + [b],
                fill + [true],
                [b] + fill,
                [true] + fill,
                fill + [cf],
                fill + [f],
            ]
            target = [pair(s, names) for s in (good, foil)]
            assert len(set(target)) == 2 and max(map(len, target)) == 4
            tails = [encode(t) for t in target]
            assert all(len(t) == 2 for t in tails)
            conditions = []
            for condition, complete in zip(CONDITIONS, prompts):
                text = "\n".join(complete + [prefix(start, op, names)])
                ids = encode(text)
                for raw, token_ids in zip(target, tails):
                    assert encode(text + raw) == ids + token_ids
                conditions.append(dict(name=condition, text=text, ids=ids))
            assert len({len(c["ids"]) for c in conditions}) == 1
            assert [len(p) for p in prompts] == [FILLERS + 1] * len(CONDITIONS)
            assert prompts[0][-1].endswith(target[0]) and prompts[2][0].endswith(
                target[0]
            )
            assert prompts[5][-1].endswith(target[1])
            assert (
                int(map_[1 - op, neutral_good]) == good
                and int(map_[1 - op, neutral_foil]) == foil
            )
            assert all((s, a) != (start, op) for s, a, _ in filler_keys)
            items.append(
                dict(
                    world=w,
                    item=len(items),
                    op=op,
                    source=start,
                    truth=good,
                    foil=foil,
                    target_text=target,
                    target_ids=tails,
                    contexts=conditions,
                )
            )
    assert len(items) == 16
    return dict(world=w, names=names, items=items)


def slot_trial(world, item, condition, context, names, active_slot, targets, chosen):
    """Read the active slot, teacher-forcing the correct first slot when needed."""
    continuations = {symbol: " " + symbol for symbol in names[:16]}
    expected_tokens = targets[chosen].split()
    if active_slot == 1:
        context += " " + expected_tokens[0]
    relevant = tuple(names[active_slot * 8 : (active_slot + 1) * 8])
    return Trial(
        str(world),
        str(item),
        condition,
        "symbolic",
        context,
        continuations,
        expected_tokens[active_slot],
        relevant,
    )


def panel(encode, aliases, *, worlds=12, seed=20261201):
    """Freeze the calibrated matched recurrence and changed-outcome arms."""
    for w in range(worlds):
        data = build_world(w, aliases, encode, seed=seed)
        for item in data["items"]:
            for context in item["contexts"]:
                arm = context["name"]
                yield slot_trial(
                    w,
                    item["item"],
                    arm,
                    context["text"],
                    data["names"]["letters"],
                    item["op"],
                    item["target_text"],
                    int(arm.startswith("foil")),
                )
