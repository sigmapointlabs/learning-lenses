"""Replay the registered S2 and reversal contrasts from an archived trajectory summary."""

import argparse
import json
from dataclasses import asdict
from math import isclose
from pathlib import Path

from learning_lenses.statistics import bootstrap_worlds, trajectory_differences


def replay(archive):
    checkpoints = archive["checkpoints"]

    def series(extract):
        # Zero-padded world IDs preserve the sampling order from the archive.
        return {
            row["step"]: {
                f"{i:02}": value
                for i, value in enumerate(extract(row)["gain"]["world"])
            }
            for row in checkpoints
        }

    groups = {
        "legacy": (
            series(lambda row: row["retention"]),
            series(lambda row: row["generalization"]["4"]),
            201,
        ),
        "reversal": (
            series(lambda row: row["class_reversal"]),
            series(lambda row: row["member_reversal"]),
            202,
        ),
    }
    for name, (first, second, seed) in groups.items():
        contrasts = trajectory_differences(first, second)
        estimates = bootstrap_worlds(
            contrasts, seed=(20261201, seed), simultaneous=True
        )
        for interval, saved in zip(
            estimates, archive[name + "_intervals"], strict=True
        ):
            result = estimates[interval]
            assert interval == (saved["start"], saved["end"])
            for actual, expected in zip(
                (result.mean, *result.interval),
                (saved["contrast"], *saved["band"]),
                strict=True,
            ):
                assert isclose(actual, expected, abs_tol=1e-12, rel_tol=0), (
                    name,
                    interval,
                )
        yield (
            name,
            [
                dict(start=a, end=b, **asdict(value))
                for (a, b), value in estimates.items()
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(replay(json.loads(args.archive.read_text()))), indent=2))
