#!/usr/bin/env bash
# P3 (TASK.md): CWUP trained on the 200 MNIST seeds, tested on the 50 Fashion-MNIST seeds, Z0 vs Z2,
# continuation horizons of E19. scripts/remote/launch.sh 1 p3 bash scripts/remote/runs/2026-12-28_p3_cwup_transfer.sh
set -euo pipefail
WS=".venv/bin/python -m weight_space"
for k in 200 400; do
  echo "$(date +%T) START k=$k"
  $WS run cwup_transfer --zoo-a results/zoo_200 --zoo-b results/zoo_fmnist --k $k --budget 2048 \
    --out results/cwup_transfer --tag continuation_k$k
  echo "$(date +%T) END k=$k"
done
