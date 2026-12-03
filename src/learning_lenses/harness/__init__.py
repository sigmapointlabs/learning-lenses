"""Pass exact contexts and continuations to lm-eval's likelihood API."""

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

from ..distributions import Trial
from ..metrics import CodingLoss, coding_loss, nats_to_bits

Encoder = Callable[[str], Sequence[int]]


def validate_candidates(
    trial: Trial, encode: Encoder, *, max_length: int | None = None
) -> None:
    """Check that continuations denote disjoint token events behind one context."""
    # Causal lm-eval adapters move the context's trailing whitespace into
    # the continuation before tokenizing. The joined string stays identical.
    context = tuple(encode(trial.context.rstrip()))
    if not context:
        raise ValueError(f"{trial.key} needs a nonempty tokenized context")
    suffixes: list[tuple[int, ...]] = []
    for text in trial.continuations.values():
        whole = tuple(encode(trial.context + text))
        suffix = whole[len(context) :]
        if whole[: len(context)] != context or not suffix:
            raise ValueError(f"unstable token boundary for {trial.key}: {text!r}")
        if max_length is not None and len(whole) - 1 > max_length:
            raise ValueError(
                f"{trial.key} would be truncated by the likelihood backend"
            )
        if any(
            suffix[: len(other)] == other or other[: len(suffix)] == suffix
            for other in suffixes
        ):
            raise ValueError(f"candidate token events overlap for {trial.key}")
        suffixes.append(suffix)


@dataclass(frozen=True)
class Measurement:
    trial: Trial
    log2_probabilities: Mapping[str, float]
    greedy_outcomes: frozenset[str]
    loss: CodingLoss


def score_panel(
    model, trials: Iterable[Trial], *, encode: Encoder | None = None
) -> list[Measurement]:
    """Score a panel with a causal lm-eval model supporting loglikelihood.

    Supply the backend's tokenizer when it has no public tok_encode method.
    The encoder must match the backend's token and boundary conventions.
    """
    from lm_eval.api.instance import Instance

    if getattr(model, "backend", "causal") != "causal":
        raise ValueError("this adapter uses causal token boundaries")
    if encode is None:
        encode = getattr(model, "tok_encode", None)
    if not callable(encode):
        raise ValueError("provide an encoder to verify disjoint candidate events")
    panel = list(trials)
    if len({trial.key for trial in panel}) != len(panel):
        raise ValueError("duplicate trial keys")
    if not panel:
        return []
    max_length = getattr(model, "max_length", None)
    requests = []
    for doc_id, trial in enumerate(panel):
        validate_candidates(trial, encode, max_length=max_length)
        doc = dict(
            zip(
                ("world", "item", "condition", "representation"), trial.key, strict=True
            )
        )
        requests.extend(
            Instance(
                "loglikelihood",
                doc,
                (trial.context, text),
                index,
                metadata=("learning_lenses", doc_id, 1),
            )
            for index, text in enumerate(trial.continuations.values())
        )
    responses = list(model.loglikelihood(requests))
    if len(responses) != len(requests):
        raise ValueError("the backend returned an unexpected number of likelihoods")
    iterator = iter(responses)
    measured = []
    for trial in panel:
        scores = {}
        greedy = set()
        for key in trial.continuations:
            nats, is_greedy = next(iterator)
            scores[key] = nats_to_bits(float(nats))
            if is_greedy:
                greedy.add(key)
        measured.append(
            Measurement(
                trial,
                scores,
                frozenset(greedy),
                coding_loss(scores, trial.truth, trial.relevant),
            )
        )
    return measured
