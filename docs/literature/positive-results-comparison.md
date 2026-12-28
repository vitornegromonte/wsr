# Our method against the positive results in the literature

Purpose: find where works that report *positive* results differ from our setup, and turn each
difference into an experiment. Nothing here claims our method matches them; they solve related
but different problems.

## 0. What this rests on

| work | what was read |
|---|---|
| NiNo, Knyazev et al., ICLR 2025 (arXiv:2409.04434) | abstract |
| G.pt, Peebles et al., 2022 (arXiv:2209.12892) | abstract |
| Theta, Weight Space Labs blog, Dec 2026 | the full post (a company blog, not peer-reviewed) |
| Forward-only weight-space programming, Yao 2026 (arXiv:2611.34612) | abstract |

Statements below about methods go no further than those texts. Where I add detail from memory
or inference it is marked *(inference)*.

## 1. What the positive results do

| | what is predicted | from what | horizon | side information | breadth | success metric |
|---|---|---|---|---|---|---|
| **NiNo** (and WNN before it) | near-future parameters of the same Adam run, every few steps | past parameters of that run, with a graph neural network over neuron connectivity | a few steps | the trajectory itself *(inference: several past checkpoints)* | vision and language tasks | up to 50% fewer Adam steps |
| **G.pt** | a parameter update | initial parameters plus a *prompted* loss, error or return | one update | the desired metric | many architectures; supervised and RL | reaches the prompted metric in one update |
| **Theta** | reconstruct, refine, or optimise in a latent space | weights, through a learned autoencoder | n/a | none for reconstruction; the task loss for latent optimisation | 50,000 models | 2.8x fewer steps than Adam on a small CNN (blog claim) |
| **Forward-only editing** | an edit, in closed form | forward-observable statistics | n/a | the behaviour to edit | seven modalities, 35 models | beats gradient-free and analytic baselines on five benchmarks |
| **Ours** | the weights after training on 6x more data | the source weights only | one jump of 6x | none | one MLP, two datasets | accuracy over copying (best: 7% of the gap) and steps saved |

## 2. The gaps

Each gap is a difference from the positive results, with the evidence from our own runs.

| # | gap | what the positive results do | our evidence |
|---|---|---|---|
| G1 | **Target definition** | the target is a later point of the *same run*, so there is no re-draw of the batch order | ours is an independent retrain. Order noise is 18% (MNIST) and 54% (CIFAR-10) of the source–target distance (E14). |
| G2 | **Horizon** | a few steps, or one update | ours is a 6x jump. The true path is benign (E14), but our predicted direction is not. |
| G3 | **Side information** | trajectory, prompted metric, or the behaviour to edit | ours has none. Fine-tuning, which sees data, closes 26%/45% of the gap (E14); weights alone close 7%. |
| G4 | **Interaction between units** | NiNo uses neuron connectivity (a graph network) | our per-unit network sees each unit alone, with no context from other units. *(inference: this limits what it can model)* |
| G5 | **Breadth** | many tasks and architectures | one MLP family on two datasets. |
| G6 | **Metric** | steps saved against a standard optimiser | we report accuracy over copying and, for warm starts, steps to a goal (E15). The two are not comparable (see section 4). |

## 3. How we exploit each gap

| gap | experiment | status | what would count as a positive result |
|---|---|---|---|
| G1, G2 | **E18, continuation targets.** Redefine the target as the source continued for k steps on the larger set, for k from 25 to 800, with two continuations that differ only in batch order. Report the noise share, the achievable gain, and our predictors, and the second continuation as an oracle. | **done (MNIST)**: see section 3a | a horizon at which a weights-only predictor beats mean shift and copying by a margin, with the weight error well below copying's |
| G4 | **E25, unit interaction.** Give each unit a pooled summary of all units (a Deep Sets context), which keeps permutation equivariance. Compare with the current per-unit network on E18 and on the original pair. | planned | a higher output-change specificity and accuracy gain than the context-free network |
| G3 | **E26, history from the same run.** Predict k steps ahead from the last *several* checkpoints of one run, as NiNo does. E20 used the current weights plus a velocity baseline; a learned predictor of the history is not yet tested. In our setting this replaces the size axis, where the history did not help (E16). | planned | beats the velocity baseline of E20 at some horizon |
| G6 | **E20, NiNo-style periodic jumps.** Adam trains; every 100 real steps a predictor jumps the weights k steps ahead for free. Count real steps to the goal against plain Adam, with mean-shift and velocity-extrapolation jumps in the same loop. | **done**: see section 3c | fewer real steps than plain Adam and than the velocity baseline |
| G1 | **E21–E23, CWUP.** Give the predictor a summary of a labelled sample of the new data (general, gradient or structured statistics) and train with weight, functional, combined or contrastive losses. Budget-matched against fine-tuning on the same sample, with controls (shuffled statistics, 200 seeds, held-out tuning). | **done (MNIST, CIFAR-10)**: see section 3d | beats fine-tuning on the same sample |
| G3 | **E27, prompted metric.** Condition the predictor on the target's accuracy or loss, as G.pt does. | optional | the prompted predictor beats the unprompted one |
| G5 | **E28, breadth.** More datasets, widths and a small CNN. | proposal WP5/WP6 | the same pattern across settings, with the noise share predicting difficulty |

### 3a. What E18 found

With a continuation target, the same regressor that lost to copying on independent retrains
beats copying on MNIST at every horizon from 25 to 800 steps (functional loss), closing 25–51%
of the gain, against 7% before. On CIFAR-10 the effect is weak (section 3b, E19). Its weight error is 0.53–0.88 of copying's, and it reaches 44–61% of
the best possible reduction given the order noise. Mean shift does not work. The prediction is
worth up to about 110 steps of real training, however far ahead it jumps. The order-noise share
at k=800 (0.17) matches the independent retrain (0.18), so noise is not the explanation. We
suspect the target is, in a continuation, a local function of the weights, and in a retrain it
is not (untested). So G1 is a large part of our gap, and G2 (horizon) is not.

Order: E18 first, because it changes only the target and tells us how much of the gap is the
target definition and how much is the method. It showed a regime where prediction works on MNIST (weakly on CIFAR-10, E19), so the gradient-field tests (section 3b) and the NiNo-style test (section 3c) came next.

### 3b. Next, given E18

1. **Gradient-field test (E19, done).** Supported on MNIST: the predicted change aligns with
   the gradient's sign as strongly as the true change does (0.33–0.36 against 0.34–0.39), and a
   rule trained on MNIST fails on Fashion-MNIST, losing up to 9 points at 400 steps while the
   in-task rule gains. On CIFAR-10 it is weak: short horizons lose and only the functional loss
   at 400 steps gains (22% of the gap).
2. **E10 and E17 repeated in this regime (E19, done)**: the teacher still contributes about
   nothing (at most +0.04 points), and behavioural specificity is again small.
3. **E25, unit interaction**, to raise the 44–61% of the reducible part.
4. **NiNo-style periodic jumps (E20, done)**: see section 3c.

### 3c. What the NiNo-style test found (E20)

The protocol is NiNo's, run with our predictors; it is not NiNo's own model. Plain Adam from the
10k source needs a median of 1,400 real steps on MNIST and 1,550 on CIFAR-10 to come within 0.5
points of the large-data model. Jumping every 100 real steps:

| | MNIST, k=100 | MNIST, k=200 | CIFAR-10, k=100 | CIFAR-10, k=200 |
|---|---|---|---|---|
| mean shift | −50 | −56 | −121 | −101 |
| velocity extrapolation | −172 | −230 | −137 | −9 (n.s.) |
| our weight-loss predictor | −162 | −260 | +52 (n.s.) | +13 (n.s.) |
| our functional predictor | −160 | −256 | +15 (n.s.) | +20 (n.s.) |

(real steps against plain Adam; negative = fewer). On MNIST the learned predictors save 11–19% of
the steps (1.17x to 1.27x on the median), which is far below NiNo's reported "up to 50%", and the
trivial velocity baseline is close behind. On CIFAR-10 they save nothing, while the simple
baselines save about 6–9%. Each jump claims 100 or 200 virtual steps but delivers roughly 13–24
real steps of progress.

### 3d. What the CWUP tests found (E21–E23)

The predictor is the per-unit network plus features of a 2,048-image labelled sample of the new data;
fine-tuning gets the same sample. Gain over copying, in points:

| | MNIST | CIFAR-10 |
|---|---|---|
| gradient statistics help over weights only | yes (+0.10 retrain, +0.14 continuation, 200 seeds) | yes (+0.85, +0.69, 200 seeds, held-out tuning) |
| beats fine-tuning on the same sample | yes with 200 seeds (+0.31 retrain, +0.42 continuation) | no: −0.37 retrain, +0.09 continuation (n.s.), after held-out tuning of both |
| general statistics | harm at 40 seeds, neutral at 200 | harm at 40 seeds, neutral at 200 |
| as the labelled sample grows (512 to 8192 images) | not run | leads fine-tuning by 0.6 to 0.7 points on continuations at 512 to 1024 images, ties at 2048, loses from 4096; never wins on retrains (E24) |

Gradient statistics beat statistics shuffled across seeds by 0.19 to 1.20 points, so they carry real
information. The harm at 40 seeds was overfitting (E22). A contrastive term between seeds never
improved accuracy. This is the first setting in which a predictor beat the fine-tuning baseline, on
MNIST only; the absolute gains stay small (CWUP closes 13% of the MNIST retrain gap).

## 4. Why our warm-start numbers are not NiNo's 50%

Our MNIST warm start reaches the goal in 1000 steps from the prediction and 1850 from scratch,
which looks like a 46% saving. It is not comparable to NiNo's claim: our start already has a
trained 10k model for free, and the reference NiNo beats is the same optimiser running from the
same initialisation. The fair comparisons are the controls we ran (a briefly fine-tuned source,
1350 steps; a mean-shift start, 1200 steps) and the periodic-jump test E20.

## 5. Caveats

- Abstract-level reading for three of the four works. Their full methods may change the picture.
- Their positive results are about *accelerating training*. Ours is about predicting across
  dataset sizes. Matching their setting (E18, E20) tests our method in theirs; it does not make
  the original question easier.
- The Theta numbers come from a company blog and are not peer-reviewed.

## 6. References

- Knyazev et al., *Accelerating Training with Neuron Interaction and Nowcasting Networks*,
  ICLR 2025, arXiv:2409.04434.
- Peebles et al., *Learning to Learn with Generative Models of Neural Network Checkpoints*,
  arXiv:2209.12892.
- Weight Space Labs, *Theta: a foundation model of neural networks*, blog post, Dec 2026.
- Yao, *Do We Really Need an LLM for Weight-Space Programming?*, arXiv:2611.34612.
