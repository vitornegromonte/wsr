# Documentation

## Guides: using the code

- [Getting started](guide/getting-started.md): install, datasets, training a zoo, the first experiment.
- [Running experiments](guide/running-experiments.md): every command with its E-number, where
  results go, and running on a remote GPU machine.
- [Code architecture](guide/architecture.md): the package layers, what each module does, adding an
  experiment, the checks.
- [Reproducibility](guide/reproducibility.md): versions, seeds, what is not in the repository, and
  the old-to-new module names.

## Research: what we found and how

- [Findings](research/findings.md): the results in brief, the status of the hypotheses, limitations
  and open questions.
- [Method](research/method.md): the zoo, the predictors, the baselines, what is held out, and how
  results are scored.
- [Glossary](research/glossary.md).

## Experiment log

[`experiments/`](experiments/README.md): one entry per experiment (question, setup, result,
output file), in five files by phase, with an index and the running summaries.

| file | experiments |
|---|---|
| [01-weights-only.md](experiments/01-weights-only.md) | E1–E8: zoo, regressors, variants, learning curve |
| [02-fine-tuning-and-cifar.md](experiments/02-fine-tuning-and-cifar.md) | E9–E13: fine-tuning baselines, warm start, CIFAR-10 |
| [03-diagnostics.md](experiments/03-diagnostics.md) | E14–E17: true path, order noise, size history, specificity |
| [04-continuation.md](experiments/04-continuation.md) | E18–E20: continuation targets, gradient field, NiNo-style jumps |
| [05-cwup.md](experiments/05-cwup.md) | E21–E24: CWUP, its controls, held-out tuning, budget sweep |

## Literature

- [Positive results in the literature](literature/positive-results-comparison.md): NiNo, G.pt and
  Theta against our setting, the gaps between them, and the experiments that test each gap.

## Papers

LaTeX sources in [`papers/`](papers/), with the bibliography `references.bib`.

- `cwup.tex` / [`cwup.pdf`](papers/cwup.pdf): the CWUP study (E21–E24), standalone.
- `research_proposal.tex` / [`research_proposal.pdf`](papers/research_proposal.pdf): the
  research proposal. The `.tex` is a body to paste into a template (ICML); the PDF is compiled in
  a generic two-column article.
- `research_concept.tex`: the original concept note.
