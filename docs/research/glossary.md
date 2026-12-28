# Glossary

- **Zoo**: the trained networks, one per seed per size. **Shared init**: the same seed starts
  from identical weights at every size.
- **Source / target**: the small-data network, and the larger-data one to predict.
- **Identity**: copying the source. **Mean shift**: copying plus the average residual.
- **κ**: the fraction of the accuracy gap (what real training on more data gains) that a
  predictor closes.
- **Noise share ρ**: the fraction of the source–target distance that is batch-order luck,
  estimated from two same-init, same-data runs with different batch order.
- **Seed-specificity**: whether a prediction is closer to its own seed's true change than to
  another seed's.
- **Out-of-bag (OOB)**: seeds not drawn in a bootstrap resample, used only for scoring.
- **γ (gamma)**: what the real target gains over the source, the ceiling for a predictor.
- **Retrain / continuation**: the two target regimes. A retrain is an independent run at the
  larger size; a continuation is the source trained further on the larger set for k steps.
- **CWUP**: the Conditional Weight Update Predictor, which also receives statistics of a
  labelled sample of the new data at levels Z0 (none) to Z3 (structured gradient statistics).
- **Budget-matched**: a comparison in which every method sees the same labelled images.
