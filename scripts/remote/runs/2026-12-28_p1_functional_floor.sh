#!/usr/bin/env bash
# P1 (TASK.md): functional floor. Extra target draws that differ only in batch order, then the
# accuracy of their weight average as the number of draws grows. Run on the GPU machine from the
# project directory, e.g. scripts/remote/launch.sh 0 p1 bash scripts/remote/runs/2026-12-28_p1_functional_floor.sh
set -euo pipefail
WS=".venv/bin/python -m weight_space"
run() { echo "$(date +%T) START $1"; shift; "$@"; echo "$(date +%T) END"; }
# results/zoo_alt and results/zoo_alt_cifar (offset 5000011) already exist: draw 2.
for j in 3 4 5 6 7 8; do
  off=$((7000001 + 1009 * j))
  [ -f results/zoo_alt$j/size_60000.npz ] || run "mnist draw $j" $WS run train_zoo --sizes 60000 --seeds 50 --epochs 5 --shuffle-offset $off --out results/zoo_alt$j
  [ -f results/zoo_alt_cifar$j/size_50000.npz ] || run "cifar draw $j" $WS run train_zoo --dataset cifar10 --sizes 50000 --seeds 50 --epochs 5 --shuffle-offset $off --out results/zoo_alt_cifar$j
done
OUT=results/functional_floor
run "mnist retrain" $WS run functional_floor --zoo results/zoo_gpu --regime retrain --alt-zoos results/zoo_alt results/zoo_alt{3..8} --out $OUT/mnist --tag retrain
run "cifar retrain" $WS run functional_floor --dataset cifar10 --zoo results/zoo_cifar --regime retrain --alt-zoos results/zoo_alt_cifar results/zoo_alt_cifar{3..8} --out $OUT/cifar10 --tag retrain
run "mnist continuation" $WS run functional_floor --zoo results/zoo_gpu --regime continuation --k 200 --draws 8 --out $OUT/mnist --tag continuation_k200
run "cifar continuation" $WS run functional_floor --dataset cifar10 --zoo results/zoo_cifar --regime continuation --k 400 --draws 8 --out $OUT/cifar10 --tag continuation_k400
