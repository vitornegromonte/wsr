# Using Saturn's ideas in the weight-space project

Branch: `saturn-ideas`. Status: design notes, nothing implemented from this document yet.

## 0. What this is, and what it rests on

Saturn is a time-series model, so none of this is a drop-in. The question is which of its
*ideas* address problems we have measured. For each idea below: the problem it targets,
a concrete design in our code, an experiment, and a rule for stopping.

**What was read.** The NeurIPS 2026 workshop paper (OpenReview `SzYqHXsMhz`): the
abstract only, because the full text is behind a bot check. The arXiv technical report
(2612.23735, same group): its abstract and web summaries and excerpts, not the full 41
pages. Statements about Saturn below are limited to those. Anything not in them is
labelled as our own extrapolation. If the PDF becomes available, sections 1 and 2 should
be checked against the methods section.

## 1. Saturn in one page

From the sources above:

| piece | what it is |
|---|---|
| Predict a representation, not the signal | A joint-embedding predictive architecture (JEPA). The authors argue that forecasting raw values spends capacity reproducing the waveform instead of the dynamics. |
| Contrastive negatives come for free | In the workshop paper, the mask split that sets up the prediction also supplies the negatives. One horizon is drawn per batch. An episode's own future is its positive, and every other episode's future at the same horizon is a negative. |
| No teacher, no latent prior | The same construction rules out the constant solution, so no separate teacher network and no prior on the latent distribution. |
| Predictor conditioned on the transformation | In the technical report, two views of one window differ by a time warp, and the predictor is told the warp. The representation must therefore keep timing information. This is contrasted with models that make warped views invariant. |
| Frozen representation, light readouts | One encoder with no task head. Classification, anomaly scoring, and event forecasting each use a small head (logistic regression, distance to normal examples, a ridge classifier per lead time). |
| Events, not values | Forecasting is posed as "will an event be under way at $t+\Delta t$", scored by AUROC, with ranking, timing and early-warning variants. |
| Honest baselines | The same encoder left untrained, compared at every seed. Dynamics families withheld from pretraining. A simpler future-value objective as a rival. |
| Stated trade-offs | The workshop abstract says the simpler objective forecasts better on timing but worse on ranking and early warning, so the unification "is a trade rather than a free win". It also says the classification probe trails the published field. |
| Synthetic-only pretraining | The report pretrains on generated signals from several physically motivated families with memory, saturation, hysteresis and feedback, with events and their precursors written in. |

## 2. Where our project already overlaps

| Saturn | ours | status |
|---|---|---|
| Predict in representation space | the distillation loss matches the target network's *outputs*, not its weights (E7, E11) | have it; it was our largest single gain |
| Horizon-conditioned predictor | size conditioning on the 5k-step grid (E7) | have it; on MNIST it helped alone and added nothing with the functional loss; on CIFAR-10 it was neutral alone and made the functional loss worse when combined |
| "Untrained encoder" baseline | the zero-initialised residual head, so the untrained predictor is exactly copying | have it |
| Per-seed reporting | paired bootstrap over seeds | have intervals; no per-seed win rate yet |
| Withheld families | none; one architecture, two datasets | missing (work package 5 in the proposal) |
| Contrastive negatives from the same horizon | none | **new** |
| Events instead of values | none | **new** |
| Self-supervised encoder + frozen heads | none | **new** |
| Synthetic pretraining | none | **new** |

## 3. Ideas

### I1. Contrastive seed-specificity (highest fit, lowest cost)

**Problem it targets.** The teacher ablation (E10) showed that replacing the true target
with *another seed's* target as the teacher leaves the functional-loss gain unchanged. So
the regressor learns a generic move toward better models, not a prediction about this
seed. Saturn's construction penalises exactly that: a prediction that is as close to
another episode's future as to its own cannot win the contrastive game.

**Design.** In `variants._train`, add a third loss term next to $\mathcal{L}_w$ and
$\mathcal{L}_f$. For a batch of items from **one size pair** (the analogue of one horizon
per batch), compute for each item $i$ an embedding of the predicted model and of the true
target, then an InfoNCE loss with item $i$'s own target as the positive and the other
items' targets as the negatives.

Embed the *change*, not the model. Under shared initialisation a source already
resembles its own target, so retrieval would be trivially good for plain copying. Use
$e_i = \mathrm{logits}(\hat w_i) - \mathrm{logits}(w_{n,i})$ on the probe images, compared
with $\mathrm{logits}(w_{m,j}) - \mathrm{logits}(w_{n,j})$. That strips the part the
source already carries.

New loss: $\mathcal{L} = \mathcal{L}_w + \lambda\,\mathcal{L}_f + \mu\,\mathcal{L}_c$, with
temperature and $\mu$ swept on validation seeds as in E11.

**Test.** The tuned regressor on MNIST 10k→60k and CIFAR-10 10k→50k, same seed splits.
Report (a) accuracy gain vs copying and vs tuned fine-tuning, (b) the seed-specificity
diagnostic of section 4, (c) the other-seed-teacher ablation again. With a contrastive
term, the other-seed teacher should now *hurt*.

**Expected outcome, honestly.** Proposition 1 in the proposal says the source holds
nothing about the extra data, so the seed-specific part of the target that depends on it
cannot be recovered from the source. The part that depends on the shared initialisation
and on the data the source already saw can. So: a modest gain at most, and a failure to
find any is itself informative.

**Stopping rule.** If the specificity gap of the tuned regressor is indistinguishable from
the mean-shift gap (zero by construction), skip I1. If the contrastive run matches the
functional run within noise on both datasets, drop it and say why.

**Cost.** About one module change and two runs per dataset.

### I2. Forecast events about the larger network, not its weights (a reframing)

**Problem it targets.** Predicting weights fails because the *direction* is unpredictable
from the source (E14: the true path is benign, but the predicted direction is generic).
Saturn sidesteps raw-value prediction by forecasting events.

**Design.** Define events from per-example behaviour of the pair (source, larger-data
model), on the test images:

- *gained*: the source is wrong and the larger model is right;
- *flipped*: the two models disagree;
- *lost*: the source is right and the larger model is wrong.

The predictor sees the source network (and the image) and outputs the probability of the
event. Scored by AUROC and average precision across held-out seeds, for several lead
times (target size $m$), which is the analogue of Saturn's lead-time sweep.

**Baselines that must be beaten.** The source's own margin or entropy on that image, and a
logistic regression on the source's logits. Without these, any gain just reflects "hard
images change".

**Test.** No new training of networks. Build the event table from the existing zoo, fit a
small gradient-boosted model or logistic regression on training seeds, score on held-out
seeds.

**Why it might matter.** It would give a well-posed, scoreable form of "what does more
data do to this model", usable as an early-warning signal, and it needs no weight
generation.

**Risk.** Much of the per-example change is order noise (CIFAR-10: about 54% of the
distance, E14). The event rate that is predictable from the source may be small. The
margin baseline may already capture it.

**Stopping rule.** If AUROC is within 0.01 of the margin baseline on both datasets, the
weights add nothing beyond the source's confidence and this direction is closed.

**Cost.** Low: no GPU training, a day of work.

### I3. A joint-embedding model of networks (largest, optional)

**Problem it targets.** Everything so far asks for weights back. Saturn's lesson is that a
*representation* learned to forecast can serve several readouts.

**Design.** An encoder $E(w)$ over the set of hidden units (Deep Sets or a small
transformer over units, permutation invariant by construction), producing a vector $z$.
A predictor $P(z_n, \text{horizon}) \to \hat z_m$, trained with the contrastive objective of
I1 at the embedding level: same seed's larger-size embedding is the positive, other seeds'
embeddings at the same size pair are the negatives. No decoder to weights. The zoo gives
$\text{seeds} \times \text{sizes}$ views (50 × 5, or 50 × 12 on the dense grid).

**Frozen readouts**, each a small head on the frozen embedding:

| task | analogue | head |
|---|---|---|
| identify the training-set size of a network | classification | logistic regression |
| retrieve a network's own larger-size sibling among others | the contrastive task itself | top-1 accuracy |
| predict the larger model's accuracy | forecasting a value | ridge regression |
| predict events as in I2 | event forecasting | ridge classifier per lead time |

**Baselines.** The same encoder untrained, per seed, with the number of seeds where the
trained one wins. The mean-shift and copy-the-source embeddings.

**Which views to make invariant, which to condition on** (Saturn's contrast with
invariance-based models): make function-preserving transformations invariant (hidden-unit
permutation, ReLU rescaling of incoming against outgoing weights), and condition the
predictor on what is informative (the dataset size). Invariance to training-set size
would erase exactly the information the model must carry.

**Cost and risk.** The highest of the list: a new architecture and training loop, and it
produces embeddings, not weights, so it would not feed the warm-start work. Worth doing
only if I1 or I2 shows that seed-level signal exists.

### I4. One horizon per batch, with size conditioning

We already condition on sizes. What Saturn adds is sampling **one horizon per batch**, so
that contrastive negatives all share a horizon. This is a prerequisite for I1 when
training on the dense grid, and a small change to the batch sampler in
`variants._train`. Not a separate experiment.

### I5. Synthetic pretraining zoo (for the cross-task work package)

**Problem it targets.** One dataset and one architecture family can only teach a
dataset-specific average. The proposal's fifth work package proposes training across
tasks.

**Design.** Generate many tasks cheaply: teacher MLPs with controlled width, label noise,
class overlap and input dimension, plus Gaussian-mixture and low-rank-structure inputs.
Train students at several sizes with shared initialisation. Pretrain a predictor (or the
I3 encoder) on that zoo. Evaluate on MNIST and CIFAR-10 *withheld*, the analogue of
Saturn's withheld dynamics families.

**Risk.** The report's synthetic data is designed around physical mechanisms. Ours would
need to cover what real image datasets do to an MLP, which is unknown. A negative result
would not say much beyond "this synthetic family was not enough".

**Cost.** Moderate: a task generator and a larger zoo, then the training in I1 or I3.

### I6. Evaluation habits worth adopting now (no new modelling)

1. **Per-seed win rates.** For every predictor, report the fraction of held-out seeds on
   which it beats copying, next to the interval.
2. **Frozen-readout suite for any embedding work (I3).** Three tasks, each rescaled to a
   common scale (CAFE puts chance at 50 and perfect at 100) and averaged with equal weight. A possible set:
   classify the training-set size (classification); flag a network trained on corrupted
   labels or with too few steps (anomaly identification); the events of I2 (forecasting
   events).
3. **Withheld-family tests.** Leave one dataset out when training across datasets.
4. **State the trade.** Our weight-loss versus function-loss result is the same kind of
   trade Saturn reports: weight-only regression wins on weight metrics, and function
   supervision wins on accuracy. Present both columns.

## 4. The seed-specificity diagnostic (precursor to I1, already running)

`weight_space/specificity_experiment.py` asks, for held-out seeds in 5-fold cross-validation
and comparing only within the same held-out fold, whether a predicted change is closer to
its own seed's true change than to another seed's. Reported in residual space (cosine) and
function space (KL on the test images), with identity, mean shift and fine-tuning as
reference points, and with the other-seed-teacher regressor included. Positive gap means
seed-specific. Mean shift is zero by construction. Its outcome decides how much weight I1
deserves.

## 5. What we would not borrow

- **Collapse-avoidance machinery as such.** Our regressor has a fixed supervised target,
  so there is no collapse to avoid. The contrastive term in I1 is for specificity, not
  stability.
- **Time-warp views.** The warp is specific to time series. Our analogue of a known
  transformation is the dataset size, which we already condition on.
- **Their headline claims.** The reported gains are on time-series benchmarks, and the
  workshop paper itself says the classification probe trails the published field.

## 6. Suggested order and decision points

| step | what | depends on | cost | decision |
|---|---|---|---|---|
| 0 | specificity diagnostic (running) | — | done | If the functional regressor's residual gap is no larger than the mean shift's, skip I1. |
| 1 | per-seed win rates (I6.1) | — | trivial | Add to every table. |
| 2 | I2 event forecasting | zoo only | low | If AUROC is not above the margin baseline, close it. |
| 3 | I1 contrastive term (with I4) | step 0 | low–moderate | If the other-seed-teacher ablation still matches, drop it. |
| 4 | I3 joint-embedding model, with the I6.2 readouts | a positive step 2 or 3 | high | Only then. |
| 5 | I5 synthetic zoo | step 4 or the proposal's cross-task work package | moderate | Optional. |

## 7. How this changes the proposal

- Work package 2 (a learned update from the new data) gains a contrastive term (I1).
- A new work package: event forecasting (I2), including the lead-time sweep.
- Work package 5 (experience across tasks) gains the synthetic zoo (I5) and the
  withheld-dataset protocol (I6.3).
- The statistics work package gains per-seed win rates (I6.1).

## 8. References

- Petersen et al., *Saturn: Self-Supervised Time Series Models Enable Classification and
  Event Forecasting*, NeurIPS 2026 workshop on Foundation Models for Temporal Systems
  (OpenReview `SzYqHXsMhz`). Abstract read.
- Maggioni et al., *Saturn: the frontier time-series foundation model for physical
  systems*, arXiv:2612.23735. Abstract and excerpts read.
- A closely related paper surfaced in search, not read beyond its abstract: *HEPA: A
  Self-Supervised Horizon-Conditioned Event Predictive Architecture for Time Series*
  (arXiv:2605.11130), a JEPA with a horizon-conditioned predictor for event prediction.
- Entries for the first reference are in `docs/references.bib` (`petersen2026saturn`).
