# Towards a macroscopic science of learning — circulation draft

Two narrative chapters, abstract, references, four empirical vector PDF figures, and editable LaTeX. The card game is a conceptual illustration, not an experimental dataset.
The narrative uses validity, relevance and discrimination. The historical `admissibility_saved` field is retained in the summary data and is plotted as validity. `EXPERIMENT_NOTES.md` retains experimental details outside the reading narrative.
The [companion suite](../README.md#run-the-suite-on-your-model) includes a CPU quickstart for running four probes and inspecting one model prediction. This paper includes the item scores needed to replay its headline OLMo comparison.

## Replay the location comparison

Run `python replay_s4_locations.py` here with NumPy installed. It reads the archived [item scores](data/s4_olmo_locations.csv) and prints the four accuracy measures, the paired output-transition table and the world-bootstrap intervals. [Experiment notes and source hashes](EXPERIMENT_NOTES.md)

## Compile locally

```sh
latexmk -pdf main.tex
```

The figures are included; compiling requires only a standard LaTeX installation.
To rebuild the figures from the rounded report summaries:

```sh
python -m pip install numpy matplotlib
python make_figures.py
latexmk -pdf main.tex
```

## Provenance and release gate

S4 BABILong harness commit: `ccfa4ad1cdd3580d78c49967817115fb14144b50`.

`data/summary.json` supplies rounded values to the plotting script. The S4 headline estimates and intervals were also reproduced from the paired item scores. The remaining figures reproduce the December 1 report summaries. Before circulating the coordinated software/paper release:

- Replace or link the summary inputs to the frozen raw-result archive and its
  analysis outputs; cross-check all numerical statements and plots.
- Add an immutable release commit/tag, dependency lock,
  registered protocols, checkpoint revisions and reproduction commands.
- Verify CPU-only reanalysis and clean-install inference parity with the archived
  experiments, including failed gates.
- Confirm the final author/title/date and release availability.

The report is deliberately limited to diagnostic findings. No cross-format
invariance, universal developmental ordering, reliable composition, general
benchmark superiority, forecasting improvement or scaling-law explanation is
claimed. The original BABILong and matched static-world distributions differ.
