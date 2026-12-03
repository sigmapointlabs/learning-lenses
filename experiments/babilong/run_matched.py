"""Run the extracted QA2-style worlds with an lm-eval likelihood backend."""

import argparse
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from learning_lenses.distributions import pair_representations
from learning_lenses.harness import score_panel
from learning_lenses.interventions import factorial, reversal
from learning_lenses.oracles import entropy_bits
from learning_lenses.statistics import bootstrap_worlds, world_means
from lenses.composition import panel


def oracle_summary(cases):
    result = {}
    for trial, probabilities in cases:
        if probabilities is not None:
            bits = entropy_bits(probabilities)
            previous = result.setdefault(trial.condition, bits)
            if previous != bits:
                raise ValueError("the oracle loss varies within a condition")
    interaction = factorial(*(result[arm] for arm in ("00", "10", "01", "11")))
    return {"expected_bits": result, "factorial": asdict(interaction)}


def summarize(measurements, seed):
    by_trial = {item.trial.key: item for item in measurements}
    effects = {}
    for item in measurements:
        trial = item.trial
        if trial.condition != "11":
            continue
        w, i, _, form = trial.key

        def arm(condition):
            return by_trial[w, i, condition, form]

        baseline, only_a, only_b = (arm(k) for k in ("00", "10", "01"))
        cells = (baseline, only_a, only_b, item)
        for field in ("total", "admissibility", "discrimination"):
            losses = [getattr(m.loss, field) for m in cells]
            contrast = factorial(*losses)
            for name in ("both", "interaction"):
                effects.setdefault((form, f"{name}_{field}"), {})[w, i] = getattr(
                    contrast, name
                )
        lookup = arm("direct_control").loss.total - arm("direct").loss.total
        effects.setdefault((form, "lookup"), {})[w, i] = lookup
        for condition in ("flip_a", "flip_b"):
            changed = arm(condition)
            old, new = trial.truth, changed.trial.truth
            old_delta, new_delta = reversal(
                item.log2_probabilities[old],
                changed.log2_probabilities[old],
                item.log2_probabilities[new],
                changed.log2_probabilities[new],
            )
            for label, value in (("old", old_delta), ("new", new_delta)):
                effects.setdefault((form, f"{condition}_{label}"), {})[w, i] = value
    world_effects = {key: world_means(items) for key, items in effects.items()}
    names = {name for _, name in world_effects}
    for name in sorted(names):
        natural, symbolic = (
            world_effects[form, name] for form in ("natural", "symbolic")
        )
        world_effects["natural_minus_symbolic", name] = {
            world: value - symbolic[world] for world, value in natural.items()
        }
    return {
        "/".join(key): asdict(value)
        for key, value in bootstrap_worlds(world_effects, seed=seed).items()
    }


def serialized(measurement):
    trial = measurement.trial
    return dict(
        world=trial.world,
        item=trial.item,
        condition=trial.condition,
        representation=trial.representation,
        context=trial.context,
        continuations=dict(trial.continuations),
        truth=trial.truth,
        log2_probabilities=dict(measurement.log2_probabilities),
        loss_bits=asdict(measurement.loss),
        greedy_outcomes=sorted(measurement.greedy_outcomes),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle", action="store_true", help="validate finite worlds without a model"
    )
    parser.add_argument("--model", default="hf", help="lm-eval backend name")
    parser.add_argument("--model-args", default="", help="lm-eval backend arguments")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worlds < (1 if args.oracle else 2):
        parser.error("world count is too small for the requested mode")
    if not args.oracle and not args.model_args:
        parser.error("specify --model-args or use --oracle")
    cases = list(panel(worlds=args.worlds, seed=args.seed))
    trials = [trial for trial, _ in cases]
    pair_representations(trials, "natural", "symbolic")
    output = {"seed": args.seed, "worlds": args.worlds, "oracle": oracle_summary(cases)}
    if not args.oracle:
        from lm_eval.api.registry import get_model

        model = get_model(args.model).create_from_arg_string(
            args.model_args, {"device": args.device, "batch_size": args.batch_size}
        )
        measurements = score_panel(model, trials)

        # Preserve probability zeros as explicit JSON strings when a backend
        # gives them. Keep finite values numeric for subsequent analysis.
        def json_safe(value):
            if isinstance(value, float) and not isfinite(value):
                return str(value)
            if isinstance(value, dict):
                return {k: json_safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [json_safe(v) for v in value]
            return value

        output.update(
            model=args.model,
            measurements=json_safe([serialized(m) for m in measurements]),
        )
        # Signed contrasts with infinite losses are undefined. The raw
        # measurements remain available to inspect in that case.
        if all(
            isfinite(m.loss.total)
            and all(isfinite(p) for p in m.log2_probabilities.values())
            for m in measurements
        ):
            output["world_bootstrap"] = summarize(measurements, (args.seed, 244))
    content = json.dumps(output, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
