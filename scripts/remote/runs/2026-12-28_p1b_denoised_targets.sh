#!/usr/bin/env bash
# P1b (TASK.md): train CWUP on the weight average of 8 continuations (a less noisy and better
# target) instead of one. Same flags as P2, budget 2048, so CIFAR-10 compares with P2's
# continuation_b2048 (draws=1). MNIST runs both draws=1 and draws=8.
set -euo pipefail
WS=".venv/bin/python -m weight_space"
common=(--regime continuation --budget 2048 --trials 12 --levels Z2 --hybrid
        --ft-lrs 3e-5 1e-4 3e-4 1e-3 3e-3 --ft-max-steps 400 --out results/denoised_targets)
run() { echo "$(date +%T) START $1"; shift; "$@"; echo "$(date +%T) END"; }
run "cifar draws=8" $WS run cwup_tuning --dataset cifar10 --zoo results/zoo_cifar_200 --k 400 "${common[@]}" --target-draws 8 --tag cifar10_k400_draws8
run "mnist draws=8" $WS run cwup_tuning --zoo results/zoo_200 --k 200 "${common[@]}" --target-draws 8 --tag mnist_k200_draws8
run "mnist draws=1" $WS run cwup_tuning --zoo results/zoo_200 --k 200 "${common[@]}" --target-draws 1 --tag mnist_k200_draws1
