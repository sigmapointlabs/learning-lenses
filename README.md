# Learning Lenses

Learning Lenses is a small extension to the [EleutherAI Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness). It uses the harness to score predictions and provides tools for constructing, auditing, and comparing the evidence behind those predictions. The examples came from controlled experiments on contextual recall, generalization, class relevance, and two-link composition.

Frank Kuehnel’s accompanying paper, *Towards a macroscopic science of learning*, explains how changing the evidence in a question can reveal what a model uses to answer it. [Read the paper (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Replay the location experiment](paper/README.md#replay-the-location-comparison)

## Run the suite on your model

Clone the repository, create a Python 3.12 environment, and install the Hugging Face backend.

```sh
git clone https://github.com/sigmapointlabs/learning-lenses.git
cd learning-lenses
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[hf]'
learning-lenses run EleutherAI/pythia-14m
learning-lenses inspect
```

With workflow access, you can also choose **Actions → Run Learning Lenses → Run workflow**. Enter a public Hugging Face model that fits on a CPU runner. Open the scoring step for the paired results and download the `learning-lenses-results` artifact to inspect the individual predictions.

The first run downloads a small pretrained causal language model and scores it on CPU. Substitute a Hugging Face model ID or a local checkpoint directory. Use `--revision` to select a checkpoint and `--device cuda` to run on a GPU. The two default worlds use a fixed seed so two models can see the same cases when their tokenizers support the same aliases. The quick run keeps the first query for each symbolic operation, and the first location question per world, with their matched prompts. It is meant for inspection. The full experiment builders and their larger panels are available below.

| Probe | What changes between the prompts? | What the terminal reports |
| --- | --- | --- |
| Retention | An association is supplied or withheld before eight intervening examples. | Bits saved on the recalled answer. |
| Generalization | Four blocks contain a useful mapping or matched control evidence. | Bits saved on a held-out combination. |
| Relevance | Evidence for the class or for the member within it is independently reversed. | Change in log probability of the new class among valid answers, or of the new member within that class. |
| Composition | A location is supplied directly, or must be inferred from two separately controlled links. | Bits saved against each matched control, in words and in symbols. |

The default inspection prints a location prompt, the correct answer, the probability of each possible completion and its coding costs. To see what changed, compare the supplied association with its control:

```sh
learning-lenses inspect --condition direct
learning-lenses inspect --condition direct_control
```

To compare checkpoints, keep the seed and world count fixed and save each run separately:

```sh
learning-lenses run EleutherAI/pythia-70m --revision step1000 --lens composition --output results/early.json
learning-lenses run EleutherAI/pythia-70m --revision step32000 --lens composition --output results/later.json
learning-lenses inspect results/early.json --condition 11
learning-lenses inspect results/later.json --condition 11
```

The JSON contains every measured prompt, its condition, correct answer, candidate strings, original log probabilities in bits, and the matched comparisons. Positive savings mean the correct answer became more probable. Read the original scores for both prompts as well. A single numerical gain cannot establish that a model used both links correctly. For a counterfactual on the same question, inspect `--condition flip_a` or `flip_b`.

The suite needs a causal model that scores supplied continuations over its full vocabulary. Other installed lm-eval backends can be selected with `--backend NAME --model-args '...'` if they expose a matching tokenizer and implement `loglikelihood`. Text-only chat responses do not supply these probabilities. Tokenizers and context windows differ: each skipped probe is identified in the terminal and in the saved report. Multi-token answers are scored as whole continuations. See `learning-lenses run --help` and `learning-lenses inspect --help` for selection and output options.

## Try the finite oracle

From this directory in a Python 3.10 or newer environment:

```sh
python -m pip install -e .
python -m experiments.babilong.run_matched --oracle --worlds 2
python -m unittest discover -s tests -v
```

The QA2-style oracle gives two bits of uncertainty with either link withheld and zero bits with both supplied. Both renderings use the same underlying worlds. This check requires NumPy and a CPU.

Use an installed lm-eval backend for model measurements. For example, the Hugging Face backend supports the following call from the project checkout.

```sh
python -m pip install -e '.[hf]'
python -m experiments.babilong.run_matched \
  --model hf \
  --model-args 'pretrained=EleutherAI/pythia-70m,revision=step143000,dtype=float32' \
  --device cpu --worlds 2 --output results/qa2-example.json
```

The output contains the exact prompts, original log probabilities, greedy outcomes and world-paired estimates. The example uses a small checkpoint and two worlds so the interface can be tried cheaply. To score unmodified benchmark tasks, use the harness directly with `babilong_qa1,babilong_qa2`. Its short-context QA1 and QA2 tasks use their own prompts and generation metric. The matched example uses a static possession–location graph inspired by QA2.

## Build a lens

An evaluation item has a stable world and item identity, a condition, a representation, and a set of named outcome events. Researchers choose the data-generating process and interventions. The package handles measurement and paired comparison.

```python
from learning_lenses.distributions import Trial
from learning_lenses.harness import score_panel

trial = Trial(
    world="w0",
    item="q0",
    condition="with_evidence",
    representation="natural",
    context="The book is in the kitchen.\nThe book is in the",
    continuations={"kitchen": " kitchen", "garden": " garden"},
    truth="kitchen",
)

# model is an initialized causal lm-eval backend
measurement = score_panel(model, [trial])[0]
print(measurement.loss)
```

| Component | What it provides |
|---|---|
| `distributions` | Frozen outcome labels and matched natural/symbolic or other representations |
| `oracles` | Exact finite posteriors from explicit prior weights and evidence consistency |
| `metrics` | Raw log loss in bits and a decomposition into admissibility, relevance, and discrimination |
| `interventions` | Two-factor simple effects, interaction, and directed counterfactual shifts |
| `statistics` | Item pairing, equal world weights, bootstrap intervals, and simultaneous bands on checkpoint differences |
| `harness` | Likelihood requests through the lm-eval Python model API |
| `lenses/` | Extracted retention, generalization, relevance, and composition world builders |

For a correct outcome $y$, a relevant subset $A$, and a scored vocabulary $V$, the three costs are $-\log_2 p(V)$, $-\log_2 p(A\mid V)$, and $-\log_2 p(y\mid A)$. They add to the original coding loss. Probability assigned outside $V$ still contributes to the score. If $A=V$, the middle term is zero whenever $p(V)>0$. Zero-mass conditioning events produce undefined conditional terms.

The adapter takes natural-log likelihoods from a causal backend and converts them to bits. It checks continuation boundaries, prefix-free token events, and known context limits before issuing requests. The candidate set defines the events being measured, so two aliases for the same answer need their own explicit event representation. The encoder must use the same convention as the backend. Backends without a public encoder can supply one with `score_panel(..., encode=...)`. See the upstream [model API](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/docs/model_guide.md).

For inference across worlds, construct matched differences per item and resample complete worlds. For trajectory comparisons, fix the panel across checkpoints and pass the planned contrast family to the simultaneous bootstrap. Position, punctuation, and tokenizer choices can change measurements. Keep the rendering identity and the raw control loss alongside each effect.

The trajectory example can replay the two families of simultaneous bands from an original S2 trajectory summary.

```sh
python -m experiments.trajectories.replay /path/to/learning-trajectories-20261201/results.json
```

The code, examples, and experimental lineage are independently inspectable. See [provenance](PROVENANCE.md) for the source experiments and extraction boundaries.
