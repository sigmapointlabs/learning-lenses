"""Run a small set of controlled predictions and inspect individual answers."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
from string import ascii_letters

from lenses import composition, generalization, relevance, retention

from .harness import score_panel, validate_candidates
from .metrics import event_log2

LENSES = ("retention", "generalization", "relevance", "composition")


def quick_panel(lens, worlds, seed, encode):
    """Keep all conditions for the first item of each operation in each world."""
    options = {"worlds": worlds, "seed": seed}
    if lens == "composition":
        return [trial for trial, _ in composition.panel(**options) if trial.item == "0"]
    if lens == "relevance":
        panel = (trial for trial, _ in relevance.panel(list(ascii_letters), **options))
    else:
        # The two coordinate probes require distinct one-token, space-prefixed aliases.
        aliases = {}
        for letter in ascii_letters:
            tokens = encode(" " + letter)
            if len(tokens) == 1:
                aliases.setdefault(tokens[0], letter)
        if len(aliases) < 18:
            raise ValueError(
                "this probe requires 18 distinct single-token letter aliases"
            )
        builder = retention if lens == "retention" else generalization
        panel = builder.panel(encode, list(aliases.values()), **options)
    return [trial for trial in panel if trial.item in {"0", "8"}]


def record(m):
    trial = m.trial
    return {
        "world": trial.world,
        "item": trial.item,
        "condition": trial.condition,
        "representation": trial.representation,
        "prompt": trial.context,
        "answers": dict(trial.continuations),
        "correct": trial.truth,
        "relevant": list(trial.relevant),
        "log2p": dict(m.log2_probabilities),
        "first_choices": sorted(m.greedy_outcomes),
        "bits": {
            "total": m.loss.total,
            "validity": m.loss.admissibility,
            "relevance": m.loss.relevance,
            "discrimination": m.loss.discrimination,
        },
    }


def comparisons(lens, group):
    """Paired changes for one item and rendering, in bits."""

    def saved(before, after):
        return group[before].loss.total - group[after].loss.total

    if lens == "retention":
        return {"Recall after eight intervening examples": saved("base8", "true8")}
    if lens == "generalization":
        return {
            "Held-out answer with four informative blocks": saved(
                "4:control", "4:structured"
            )
        }
    if lens == "composition":
        return {
            "Direct lookup": saved("direct_control", "direct"),
            "Both links supplied": saved("00", "11"),
        }
    # Follow the new class (or the new member within the same class) in both prompts.
    results = {}
    for arm, label in (
        ("class_flip", "New class after reversing class evidence"),
        ("map_flip", "New member after reversing mapping evidence"),
    ):
        new = group[arm].trial
        subset = new.relevant if arm == "class_flip" else (new.truth,)
        given = new.continuations if arm == "class_flip" else new.relevant
        values = [
            event_log2(group[k].log2_probabilities, subset, given=given)
            for k in ("11", arm)
        ]
        results[label] = None if None in values else values[1] - values[0]
    return results


def summarize(lens, measurements):
    groups = {}
    for m in measurements:
        t = m.trial
        groups.setdefault((t.world, t.item, t.representation), {})[t.condition] = m
    values = {}
    for (_, _, form), group in groups.items():
        for question, change in comparisons(lens, group).items():
            values.setdefault(f"{question} ({form})", []).append(change)
    return {
        question: fmean(items)
        if all(x is not None and isfinite(x) for x in items)
        else None
        for question, items in values.items()
    }


def run(args):
    from lm_eval.api.registry import get_model

    if args.worlds < 1 or args.batch_size < 1 or args.seed < 0:
        raise ValueError("worlds and batch size must be positive and seed nonnegative")
    settings = {"device": args.device, "batch_size": args.batch_size}
    if args.backend == "hf":
        settings["pretrained"] = args.model
        if args.revision:
            settings["revision"] = args.revision
    elif args.model or args.revision:
        raise ValueError("for other backends, select the model using --model-args")
    model = get_model(args.backend).create_from_arg_string(args.model_args, settings)
    encode = getattr(model, "tok_encode", None)
    if not callable(encode) or getattr(model, "backend", "causal") != "causal":
        raise ValueError("this suite needs a causal likelihood backend with tok_encode")

    # BOS is a context convention, not part of an isolated candidate letter.
    def encode_piece(text):
        if args.backend == "hf":
            return model.tok_encode(text, add_special_tokens=False)
        return encode(text)

    report = {
        "model": args.model or getattr(model, "model_name", None),
        "revision": args.revision,
        "backend": args.backend,
        "worlds": args.worlds,
        "seed": args.seed,
        "lenses": {},
    }
    if args.backend == "hf":
        report["resolved_revision"] = getattr(model.config, "_commit_hash", None)
    for lens in dict.fromkeys(args.lens):
        try:
            trials = quick_panel(lens, args.worlds, args.seed, encode_piece)
            # Check the frozen controls before submitting a lens for inference.
            for trial in trials:
                validate_candidates(
                    trial, encode, max_length=getattr(model, "max_length", None)
                )
        except (AssertionError, ValueError) as err:
            reason = (
                str(err) or "tokenizer does not preserve the matched symbolic prompts"
            )
            report["lenses"][lens] = {"skipped": reason}
            print(f"{lens}: skipped ({reason})")
            continue
        print(f"{lens}: scoring {len(trials)} prompts", flush=True)
        measurements = score_panel(model, trials)
        summary = summarize(lens, measurements)
        for question, value in summary.items():
            display = "undefined" if value is None else f"{value:+.3f} bits"
            print(f"  {question}: {display}")
        report["lenses"][lens] = {
            "mean_change_bits": summary,
            "trials": [record(m) for m in measurements],
        }

    # JSON has no infinity. Keep zero-probability events inspectable.
    for result in report["lenses"].values():
        for row in result.get("trials", []):
            for scores in (row["log2p"], row["bits"]):
                for key, value in scores.items():
                    if isinstance(value, float) and not isfinite(value):
                        scores[key] = str(value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}")
    return 0 if any("trials" in r for r in report["lenses"].values()) else 1


def inspect_report(args):
    report = json.loads(args.file.read_text())
    result = report["lenses"].get(args.lens)
    if result is None or "skipped" in result:
        raise ValueError(f"{args.lens} was not measured in this report")
    for row in result["trials"]:
        if (row["world"], row["item"], row["condition"], row["representation"]) != (
            args.world,
            args.item,
            args.condition,
            args.form,
        ):
            continue
        print(row["prompt"])
        print("\nCandidate completions (probability over the full vocabulary):")
        for key, answer in row["answers"].items():
            marks = []
            if key == row["correct"]:
                marks.append("correct")
            if key in row["first_choices"]:
                marks.append("model's first choice")
            probability = 2 ** float(row["log2p"][key])
            print(f"  {answer!r}: {probability:.6g}  {'; '.join(marks)}")
        if not row["first_choices"]:
            print("The model's first choice fell outside these completions.")
        print("\nCost in bits:")
        for label, value in row["bits"].items():
            cost = "undefined" if value is None else f"{float(value) or 0.0:.3f}"
            print(f"  {label}: {cost}")
        return 0
    raise ValueError(
        "no matching trial; inspect the world, item, condition and representation fields in the JSON"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="score matched probes on a model")
    runner.add_argument(
        "model", nargs="?", help="Hugging Face model ID or local checkpoint directory"
    )
    runner.add_argument("--revision", help="Hugging Face checkpoint revision")
    runner.add_argument("--backend", default="hf", help="lm-eval backend (default: hf)")
    runner.add_argument(
        "--model-args", default="", help="additional lm-eval backend arguments"
    )
    runner.add_argument("--device", default="cpu")
    runner.add_argument("--batch-size", type=int, default=4)
    runner.add_argument("--worlds", type=int, default=2)
    runner.add_argument("--seed", type=int, default=20261201)
    runner.add_argument("--lens", choices=LENSES, nargs="+", default=LENSES)
    runner.add_argument(
        "--output", type=Path, default=Path("results/learning-lenses.json")
    )
    viewer = commands.add_parser(
        "inspect", help="read one saved prediction without running the model"
    )
    viewer.add_argument(
        "file", type=Path, nargs="?", default=Path("results/learning-lenses.json")
    )
    viewer.add_argument("--lens", choices=LENSES, default="composition")
    viewer.add_argument("--world", default="0")
    viewer.add_argument("--item", default="0")
    viewer.add_argument("--condition", default="direct")
    viewer.add_argument("--form", default="natural")
    args = parser.parse_args()
    if args.command == "run" and args.backend == "hf" and not args.model:
        parser.error("supply a Hugging Face model ID or local checkpoint directory")
    try:
        return run(args) if args.command == "run" else inspect_report(args)
    except (ValueError, OSError) as err:
        parser.exit(1, f"learning-lenses: {err}\n")
