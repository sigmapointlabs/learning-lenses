"""Replay the matched OLMo location comparison from the archived item scores."""

import csv
from pathlib import Path

import numpy as np


def main():
    path = Path(__file__).parent / "data" / "s4_olmo_locations.csv"
    with path.open() as source:
        rows = list(csv.DictReader(source))
    places = [key.removeprefix("log2p_") for key in rows[0] if key.startswith("log2p_")]
    keys = [(world, item) for world in range(12) for item in range(8)]
    cells = {(int(r["step"]), int(r["world"]), int(r["item"])): r for r in rows}
    assert len(cells) == len(rows) == 2 * len(keys)
    statuses, losses = [], []
    for step in (4000, 16000):
        panel = [cells[step, w, i] for w, i in keys]
        truth = [places.index(r["correct_location"]) for r in panel]
        scores = np.array([[float(r["log2p_" + p]) for p in places] for r in panel])
        greedy = [r["greedy_text"] for r in panel]
        valid = np.isin(greedy, [" " + p for p in places])
        right = np.array([token == " " + places[t] for token, t in zip(greedy, truth)])
        restricted = scores.argmax(axis=1) == truth
        status = np.where(right, 2, np.where(valid, 1, 0))
        statuses.append(status)
        raw = -scores[np.arange(len(keys)), truth]
        validity = -np.logaddexp2.reduce(scores, axis=1)
        losses.append(np.column_stack((raw, validity, raw - validity)))
        print(f"{step}: greedy {right.sum()}/96, valid {valid.sum()}/96, "
              f"correct among valid {right.sum()}/{valid.sum()}, restricted {restricted.sum()}/96")
    assert all(cells[4000, w, i]["correct_location"] == cells[16000, w, i]["correct_location"]
               for w, i in keys)
    transitions = np.zeros((3, 3), dtype=int)
    np.add.at(transitions, tuple(statuses), 1)
    print("4k rows, 16k columns (outside, valid wrong, correct):\n", transitions)
    per_world = (losses[0] - losses[1]).reshape(12, 8, 3).mean(axis=1)
    draw = np.random.default_rng((20261201, 244)).integers(12, size=(4000, 12))
    bounds = np.quantile(per_world[draw].mean(axis=1), [.025, .975], axis=0)
    for name, saved, (lo, hi) in zip(("total", "validity", "discrimination"),
                                     per_world.mean(axis=0), bounds.T):
        print(f"{name}: {saved:.3f} bits saved [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
