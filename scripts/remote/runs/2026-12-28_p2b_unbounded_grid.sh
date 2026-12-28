#!/usr/bin/env bash
# P2b (TASK.md): P2 with a fine-tuning grid that reaches lower learning rates and more steps
# (lr 1e-5..1e-3, up to 600 steps), because P2's fine-tuning chose the grid's minimum lr (3e-5).
#   scripts/remote/launch.sh 0 p2b_cont bash scripts/remote/runs/2026-12-28_p2b_unbounded_grid.sh continuation 512 2048 8192
set -euo pipefail
regime=$1; shift
WS=".venv/bin/python -m weight_space"
extra=(); [ "$regime" = continuation ] && extra=(--k 400)
for b in "$@"; do
  echo "$(date +%T) START $regime $b"
  $WS run cwup_tuning --dataset cifar10 --zoo results/zoo_cifar_200 --regime "$regime" "${extra[@]}" \
    --budget "$b" --trials 12 --levels Z2 --hybrid --ft-lrs 1e-5 3e-5 1e-4 3e-4 1e-3 --ft-max-steps 600 \
    --out results/hybrid_budget_wide --tag "${regime}_b$b"
  echo "$(date +%T) END $regime $b"
done
