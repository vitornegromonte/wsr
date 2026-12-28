#!/usr/bin/env bash
# P2 (TASK.md): CWUP + fine-tuning hybrid across the labelled budget, with a wider fine-tuning grid
# (lr 3e-5..3e-3, up to 400 steps). CIFAR-10, 200 seeds, Z2. Usage: ... REGIME BUDGET...
#   scripts/remote/launch.sh 1 p2_retrain bash scripts/remote/runs/2026-12-28_p2_hybrid_budget.sh retrain 512 1024 2048 4096 8192
set -euo pipefail
regime=$1; shift
WS=".venv/bin/python -m weight_space"
extra=(); [ "$regime" = continuation ] && extra=(--k 400)
for b in "$@"; do
  echo "$(date +%T) START $regime $b"
  $WS run cwup_tuning --dataset cifar10 --zoo results/zoo_cifar_200 --regime "$regime" "${extra[@]}" \
    --budget "$b" --trials 12 --levels Z2 --hybrid --ft-lrs 3e-5 1e-4 3e-4 1e-3 3e-3 --ft-max-steps 400 \
    --out results/hybrid_budget --tag "${regime}_b$b"
  echo "$(date +%T) END $regime $b"
done
