# CWUP: a predictor conditioned on a summary of the new data (E21–E24)

Part of the [experiment log](README.md). Conventions (intervals, units, hardware) are stated there.

## E21. CWUP: a predictor conditioned on a summary of the new data

- **Question:** the weights-only predictor cannot know what the extra data will do (Proposition 1).
  If it also receives a summary of a small sample of that data, can it learn the direction and size
  of the update? The seven internal experiments of the CWUP proposal, in order.
- **Setup:** `weight_space.predictors.cwup`, `new_data`, `cwup_experiment`. The Conditional Weight Update
  Predictor is the per-unit, permutation-equivariant predictor of E7/E11 with one addition: each
  unit's input also carries features of the new data (per-unit features, and global ones tiled over
  the units). The head starts at zero, so an untrained CWUP copies the source. Information levels:
  Z0 none (the weights-only control); Z1 general statistics of the sample (class distribution, input
  mean and spread, the source's hidden-unit activations, mean logits, entropy, loss and accuracy);
  Z2 gradient statistics (mean gradient per unit projected onto the update basis, its norm, variance
  and agreement across 8 minibatches, per-layer norms and variances); Z3 Z2 plus structured
  statistics (outgoing and bias gradients, alignment with the unit's own weights, class-conditional
  gradient norms, top eigenvalue of the gradient covariance). Losses: weight (λw=1), functional
  (λf only), combined (λw=1, λf=10 MNIST / 3 CIFAR-10), and combined plus a contrastive term
  (InfoNCE on the change in the network's outputs, negatives from other seeds at the same size pair,
  μ=1, τ=0.1). 5-fold cross-validation over 50 seeds.
- **Budget matching (the proposal's experimental caution):** every level uses the same labelled
  sample of 2048 images per seed, drawn from images outside the seed's own small training set and
  outside the probe images; the fine-tuning baseline trains on that same sample, with its learning rate
  and number of steps chosen to favour it. The functional and contrastive losses use probe images
  disjoint from every sample. 14 unit tests cover the sampling rules, the statistics, the levels'
  dimensions, the untrained copy, equivariance, and training with each loss.
- **Four settings:** MNIST and CIFAR-10, each as an independent retrain and as a continuation.
- **Result, combined loss (accuracy gain over copying in points [95% CI]; the paired difference from
  Z0 with the same loss in parentheses):**

  | | MNIST retrain (γ=+4.17) | MNIST continuation k=200 (γ=+1.10) | CIFAR-10 retrain (γ=+7.01) | CIFAR-10 continuation k=400 (γ=+3.12) |
  |---|---|---|---|---|
  | fine-tune, same 2048 images | +0.26 [+0.21, +0.32] | +0.26 | **+1.69** [+1.50, +1.88] | **+1.69** |
  | Z0 (weights only) | +0.37 [+0.29, +0.45] | +0.50 [+0.46, +0.54] | +0.29 [+0.19, +0.39] | +0.64 [+0.54, +0.74] |
  | Z1 general statistics | −0.24 (−0.61 [−0.82, −0.40]) | +0.25 (−0.26 [−0.41, −0.14]) | −0.63 (−0.92 [−1.08, −0.76]) | −0.08 (−0.72 [−0.90, −0.55]) |
  | Z2 gradient statistics | +0.08 (−0.29 [−0.46, −0.14]) | **+0.56** (+0.06 [+0.01, +0.11]) | +0.68 (+0.38 [+0.23, +0.53]) | **+1.18** (+0.54 [+0.40, +0.68]) |
  | Z3 structured | −0.06 (−0.42 [−0.56, −0.30]) | +0.53 (+0.03 [−0.03, +0.09]) | +0.52 (+0.23 [+0.08, +0.39]) | +1.04 (+0.40 [+0.26, +0.55]) |

  Z2 combined against fine-tuning on the same sample: −0.18 [−0.37, −0.01] (MNIST retrain),
  **+0.30 [+0.24, +0.36]** (MNIST continuation), −1.01 [−1.15, −0.88] (CIFAR-10 retrain),
  −0.51 [−0.67, −0.34] (CIFAR-10 continuation). The weight-only and functional-only columns are in
  `results/remote/cwup/*/*.md`.
- **Findings, in the proposal's order:**
  1. **Z1 (general statistics) never helps.** It is worse than Z0 under every loss in all four settings
     (for example −0.61 to −0.92 points for the combined loss on both retrains).
  2. **Z2 (gradient statistics) helps in three of four settings**, by +0.06 (MNIST continuation), +0.38
     (CIFAR-10 retrain) and +0.54 (CIFAR-10 continuation) points over Z0, and hurts in the MNIST retrain
     (−0.29). On CIFAR-10 continuation it nearly doubles the gain (+0.64 → +1.18).
  3. **Z3 (structured) adds nothing over Z2.** It is equal or slightly lower in all four.
  4. **Loss.** Weight loss alone is the worst in three of four settings (on MNIST continuation it
     beats the functional loss alone), and with Z1–Z3 it is worse still on the retrains (−2.1 to −3.6
     points). The combined loss is the best at both Z0 and Z2 in all four settings. The conclusion of
     E7 holds with information.
  5. **Against fine-tuning on the same budget, CWUP wins in one setting of four** (MNIST continuation,
     +0.30 over fine-tuning) and loses clearly on CIFAR-10 (−0.51 and −1.01), where fine-tuning gains +1.69.
  6. **The contrastive term collapsed.** At μ=1, τ=0.1 the predicted change shrank to almost nothing in all
     four settings (gain −0.00 to +0.21, cosine with the true change 0.02–0.16, against 0.4–0.6 on MNIST and
     0.2–0.3 on CIFAR-10 without it), so it is not a fair test of the idea. It did raise behavioural
     specificity on MNIST continuation (Z2: logit gap +0.17 against +0.12 without it), with no accuracy gain.
- **Behavioural specificity** (logit-change gap) roughly doubles with Z2 and Z3 on both retrains and on MNIST
  continuation (for example +0.17 against +0.10 on CIFAR-10 retrain), even where accuracy falls.
- **Reading:** the premise holds only partly. Gradient statistics carry usable information about the new
  data, but not enough to beat simply fine-tuning on the same labelled sample on CIFAR-10, and general
  statistics hurt. Fine-tuning costs the same order as computing the statistics (tens of gradient steps
  on the sample against eight minibatch gradients), so there is no clear compute advantage either.
- **Caveats and untested explanations:**
  - 40 training seeds against 12 to 60 extra features per unit. We suspected overfitting. **Tested in E22:**
    with 200 seeds the harm disappears, and shuffled statistics show the gradient statistics do carry
    information.
  - No hyperparameters were tuned for CWUP (code size, hidden width, steps, weight decay, feature scaling).
  - The fine-tuning baseline's settings were picked on the seeds it is scored on, which favours it.
  - The contrastive term was run once with an untuned weight. **Followed up in E22** with a repaired form,
    a warm-up and smaller weights; it still does not help accuracy.
  - The sample is 2048 labelled images, about 4–5% of the new data in the retrains.

## E22. CWUP controls: shuffled statistics, 200 seeds, contrastive variants

Three follow-ups to E21, each testing an explanation or a repair. Same setup as E21 (labelled sample of
2048 new images per seed, combined loss unless stated, 5-fold cross-validation, the same fine-tuning
baseline); results in `results/remote/cwup_followup/`.

**1. Shuffled statistics.** Each seed receives another seed's statistics (a cyclic shift, so no seed keeps
its own). If a gain survives, it did not come from the information. Gain over copying in points; the
information effect is real minus shuffled, with a 95% CI from the paired per-seed difference; the feature
cost is shuffled minus Z0.

| | level | real | shuffled | information effect | feature cost |
|---|---|---|---|---|---|
| MNIST retrain (Z0 +0.37) | Z1 / Z2 / Z3 | −0.24 / +0.08 / −0.06 | −0.47 / −0.07 / −0.42 | +0.23 (n.s.) / +0.15 (n.s.) / **+0.36** [+0.15, +0.60] | −0.84 / −0.44 / −0.79 |
| MNIST continuation (Z0 +0.50) | Z1 / Z2 / Z3 | +0.25 / +0.56 / +0.53 | +0.18 / +0.37 / +0.34 | +0.07 (n.s.) / **+0.19** [+0.14, +0.24] / **+0.19** [+0.14, +0.25] | −0.32 / −0.13 / −0.16 |
| CIFAR-10 retrain (Z0 +0.29) | Z1 / Z2 / Z3 | −0.63 / +0.68 / +0.52 | −0.91 / −0.35 / −0.67 | +0.27 [+0.02, +0.53] / **+1.03** [+0.82, +1.24] / **+1.20** [+1.01, +1.39] | −1.20 / −0.64 / −0.96 |
| CIFAR-10 continuation (Z0 +0.64) | Z1 / Z2 / Z3 | −0.08 / +1.18 / +1.04 | −0.22 / +0.23 / +0.07 | +0.14 (n.s.) / **+0.95** [+0.78, +1.13] / **+0.97** [+0.82, +1.12] | −0.86 / −0.41 / −0.57 |

- **Gradient statistics (Z2, Z3) carry real information**: real beats shuffled by 0.19 to 1.20 points in
  three of four settings (MNIST retrain: Z3 only).
- **General statistics (Z1) carry almost none**: real is indistinguishable from shuffled in three of four.
- **Adding features costs**: shuffled statistics always land below Z0 (0.13 to 1.20 points).

**2. 200 seeds** (160 training seeds per fold instead of 40; the MNIST zoo of 200 seeds). Combined loss, gain
over copying [95% CI] and the paired difference from Z0:

| | 40 seeds | 200 seeds |
|---|---|---|
| retrain (γ=+4.14): Z0 | +0.37 | +0.43 [+0.40, +0.47] |
| Z1 | −0.24 | +0.48 (+0.05 [+0.01, +0.08]) |
| Z2 | +0.08 | **+0.53** [+0.49, +0.57] (+0.10 [+0.06, +0.14]) |
| Z3 | −0.06 | +0.51 (+0.07 [+0.04, +0.10]) |
| fine-tune, same sample | +0.26 | +0.22 [+0.20, +0.25]; Z2 minus fine-tune +0.31 [+0.26, +0.35] |
| continuation k=200 (γ=+1.08): Z0 | +0.50 | +0.50 [+0.49, +0.52] |
| Z1 | +0.25 | +0.54 (+0.04 [+0.02, +0.05]) |
| Z2 | +0.56 | **+0.64** [+0.61, +0.66] (+0.14 [+0.12, +0.16]) |
| Z3 | +0.53 | +0.63 (+0.13 [+0.11, +0.15]) |
| fine-tune, same sample | +0.26 | +0.22; Z2 minus fine-tune +0.42 [+0.40, +0.43] |

With the weight loss alone the harm also disappears (retrain: Z1 −1.59, Z2 −1.48 against Z0 −1.57, where
40 seeds gave −2.57, −2.14 against −1.68). **The harm from extra information at 40 seeds was overfitting.**
At 200 seeds every level is at or above Z0, Z2 is best, and CWUP beats the budget-matched fine-tuning by
+0.31 (retrain) and +0.42 (continuation) points. Z2 closes 13% of the retrain gap and 59% of the continuation
gain (0.64 of 1.08). The logit-change gap on continuation rises from +0.047 (Z0) to +0.142 (Z2).

**2b. 200 seeds on CIFAR-10** (200-seed zoo, sizes 10k and 50k; combined loss, λf=3; gain over copying
[95% CI], paired difference from Z0, paired difference from fine-tuning on the same 2048 images):

| | retrain (γ=+7.05) | continuation k=400 (γ=+3.26) |
|---|---|---|
| fine-tune, same sample | +1.71 [+1.61, +1.81] | +1.71 |
| Z0 | +0.58 [+0.53, +0.63] | +0.89 [+0.84, +0.93] |
| Z1 | +0.63 (+0.05) | +0.86 (−0.03) |
| Z2 | **+1.43** [+1.36, +1.50] (+0.85); vs fine-tune −0.28 [−0.35, −0.21] | **+1.58** [+1.52, +1.64] (+0.69); vs fine-tune −0.13 [−0.21, −0.05] |
| Z3 | +1.43 (+0.85); vs fine-tune −0.29 | +1.53 (+0.65); vs fine-tune −0.18 |

With 160 training seeds per fold, Z2 rises from +0.68 to +1.43 (retrain) and from +1.18 to +1.58 (continuation),
and the harm from Z1 disappears. The gap to fine-tuning shrinks from −1.01 to −0.28 and from −0.51 to −0.13
points but stays significantly negative: **on CIFAR-10, CWUP still does not beat fine-tuning on the same
labelled sample**, though it comes close. Whether more seeds (or tuning) would close the rest is untested.

**3. Contrastive variants.** The collapse of E21 came from the cosine form dividing by the norm of the
predicted change, whose gradient grows as that norm shrinks. New: a `dot` form (no division by the
predicted norm, scaled by the typical true change) and a linear warm-up over half of training, with
μ ∈ {0.1, 0.3}. Combined loss, gain in points:

| | no contrastive | dot 0.1 | dot 0.3 | cosine 0.1 | cosine 0.3 |
|---|---|---|---|---|---|
| MNIST retrain, Z0 / Z2 | +0.37 / +0.08 | +0.36 / −0.01 | +0.32 / −0.35 | −0.04 / +0.04 | +0.02 / +0.09 |
| MNIST continuation, Z0 / Z2 | +0.50 / +0.57 | +0.44 / +0.33 | +0.26 / −0.05 | +0.26 / +0.32 | +0.01 / +0.11 |
| CIFAR-10 retrain, Z0 / Z2 | +0.29 / +0.68 | +0.05 / +0.27 | −0.61 / −1.21 | +0.00 / +0.44 | −0.35 / −0.02 |
| CIFAR-10 continuation, Z0 / Z2 | +0.64 / +1.18 | +0.59 / +0.89 | +0.38 / −0.01 | +0.60 / +1.04 | +0.47 / +0.88 |

- **No variant improves accuracy** in any of the eight Z0/Z2 comparisons. The dot form at 0.1 is roughly
  neutral at Z0 (−0.01 to −0.06 on three of four) and costs 0.1 to 0.4 at Z2; at 0.3 it hurts clearly.
- **The dot form avoids the collapse**: the cosine of the predicted weight change with the true change stays
  at 0.5–0.6 on MNIST (0.02–0.09 in E21). The cosine form still shrinks the change on MNIST even with warm-up (cosine with the true change 0.14–0.33 at μ=0.3 and 0.1 on retrain, 0.19–0.31 at μ=0.3 on continuation, gain ≈0).
- **Behavioural specificity does rise** (for example MNIST continuation Z2, cosine 0.1: logit gap +0.185
  against +0.121) **without any accuracy gain**, so specificity is not what limits accuracy here.

**Conclusions.**
- Gradient statistics of a labelled sample are real, usable information about the new data (E22.1), and with
  enough training seeds a CWUP using them beats fine-tuning on the same sample on MNIST (E22.2).
- The harm seen in E21 was overfitting from too few training seeds, not a property of the information.
- The Saturn-style contrastive term does not help accuracy in any setting we tried.

**Caveats.**
- With 200 seeds CIFAR-10 still loses to fine-tuning (−0.28 retrain, −0.13 continuation points), so we do
  not know whether more seeds or tuning close the rest of that gap.
- No CWUP hyperparameters were tuned (code size, hidden width, steps, weight decay, feature scaling), and the
  fine-tuning baseline's settings were chosen on the seeds it is scored on, which favours it.
- The shuffle control tests information about a seed's own network and sample; because seeds have different
  initialisations, another seed's unit-level features also do not line up with this seed's units.
- The contrastive term was run at four settings with one temperature (0.1) and 40 training seeds per fold, so
  in-batch negatives number at most 39.

## E23. Held-out tuning of CWUP and of fine-tuning (CIFAR-10, 200 seeds)

- **Question:** E22 left CWUP 0.13–0.28 points behind fine-tuning on CIFAR-10, with CWUP untuned and
  fine-tuning tuned on its own scored seeds. Does fair tuning change the verdict?
- **Protocol** (`weight_space.experiments.cwup_tuning`; both methods get the same rules): 40 validation seeds and
  160 report seeds; test images split in half (A for selection, B for reporting). CWUP: 30 random
  configurations plus the default (code 8/16/32, hidden 32/64/128, steps 500/1000/2000, lr, weight decay,
  λf), fitted on the report seeds and scored on the validation seeds on half A; the winner is scored by
  5-fold cross-validation on the report seeds on half B. Fine-tuning: 4 learning rates and up to 200
  steps, chosen on the validation seeds on half A, scored on the report seeds on half B. No reported
  number depends on a seed or image used for selection. Combined loss, labelled sample of 2048 images.
- **Result** (gain over copying in points [95% CI]; difference from tuned fine-tuning in brackets):

  | | retrain (γ=+6.95) | continuation k=400 (γ=+3.13) |
  |---|---|---|
  | fine-tune, tuned on held-out | +1.62 [+1.49, +1.75] | +1.62 |
  | Z0 default / tuned | +0.42 / +0.48 | +0.82 / +1.12 |
  | Z2 default | +1.27 (−0.35 [−0.44, −0.26]) | +1.56 (−0.06 [−0.17, +0.04]) |
  | Z2 tuned | +1.26 (**−0.37** [−0.47, −0.27]) | **+1.72** [+1.58, +1.85] (+0.09 [−0.01, +0.19]) |

- **Reading:**
  - **Retrain:** tuning does nothing for Z2 (+1.27 default, +1.26 tuned) and CWUP still loses to
    fine-tuning by 0.37 points. The untuned CWUP was not the reason.
  - **Continuation:** tuning raises Z2 by +0.16 and Z0 by +0.30, and CWUP and fine-tuning are tied
    (+0.09, interval includes zero). So tuning removes the deficit here but does not give a win.
  - **Fine-tuning's old advantage was small:** its tuned gain on held-out seeds (+1.62) is below the
    earlier self-selected +1.71, by about the selection optimism one expects.
  - The information effect survives tuning: Z2 beats Z0 by +0.78 (retrain) and +0.60 (continuation)
    when both are tuned.
- **Caveats:**
  - Random search over 31 configurations of six settings, one search seed, one split. Tuned
    differences of 0.1–0.3 points are within what a different split or search could change.
  - The gains of the winning configurations on the validation seeds (+1.75, +2.04) exceed their
    report gains (+1.26, +1.72): selection on 40 seeds is optimistic, which is why the report seeds are separate.
  - Feature scaling, the statistics' own design and the contrastive term were not tuned.
  - One labelled budget (2048 images) and one dataset pair.

## E24. Labelled budget sweep: where CWUP and fine-tuning cross (CIFAR-10, 200 seeds)

- **Question:** E23 left CWUP level with fine-tuning on continuations and behind on retrains at 2048
  labelled images. How does the comparison change with the size of the labelled sample?
- **Setup:** the E23 protocol (held-out tuning of both methods on 40 validation seeds and test half A,
  scored on 160 other seeds and half B), Z2 with the combined loss, at 512, 1024, 4096 and 8192 images,
  with 12 random CWUP configurations plus the default per budget (E23's 2048 used 30). Results in
  `results/remote/cwup_tuning/budget/`.
- **Result** (gain over copying in points; Z2 minus tuned fine-tuning with 95% CI):

  | images | fine-tune | retrain Z2 (γ=+6.95) | Z2 − fine-tune | continuation Z2 (γ=+3.13) | Z2 − fine-tune |
  |---|---|---|---|---|---|
  | 512 | +0.82 | +0.85 | +0.03 [−0.06, +0.13] | +1.54 | **+0.72** [+0.63, +0.81] |
  | 1024 | +1.14 | +1.07 | −0.07 [−0.16, +0.03] | +1.74 | **+0.61** [+0.51, +0.70] |
  | 2048 (E23) | +1.62 | +1.26 | **−0.37** [−0.47, −0.27] | +1.72 | +0.09 [−0.01, +0.19] |
  | 4096 | +2.24 | +1.44 | **−0.80** [−0.88, −0.71] | +2.05 | **−0.19** [−0.28, −0.10] |
  | 8192 | +2.78 | +1.53 | **−1.24** [−1.34, −1.14] | +2.21 | **−0.57** [−0.66, −0.48] |

- **Reading:**
  - **Fine-tuning scales with the sample and CWUP barely does.** Over a 16-fold increase in images,
    fine-tuning gains +0.82 → +2.78; CWUP gains +0.85 → +1.53 on retrains and +1.54 → +2.21 on
    continuations. Statistics of more images add little to a predictor that does not take those images'
    gradients itself.
  - **CWUP is useful only when the sample is small.** On continuations it beats fine-tuning by 0.6–0.7
    points at 512–1024 images, ties at 2048 and loses from 4096. On retrains it never wins; it ties at
    512–1024 and loses from 2048.
  - So the earlier "CWUP matches fine-tuning" was a statement about one budget; it holds at about 2048
    for continuations and fails beyond.
- **Caveats:**
  - Fine-tuning's chosen settings sit at the edge of its grid: the lowest learning rate (1e-4) at every
    budget, and 170–190 of at most 200 steps at 4096 and 8192. A wider grid could raise fine-tuning at
    large budgets, so the large-budget losses of CWUP are, if anything, understated. At 512 the chosen
    10 steps is the minimum of the grid.
  - 12 random CWUP configurations per budget, one search seed and one split; the budgets share validation seeds.
  - Statistics were computed in chunks of 20 seeds at 8192 images because they did not fit in memory;
    a test checks that chunking leaves the statistics unchanged.
  - Fine-tuning cost grows with the sample, while CWUP's statistics cost grows only linearly in a
    cheap forward and gradient pass; compute was not measured, so no cost advantage is claimed.
