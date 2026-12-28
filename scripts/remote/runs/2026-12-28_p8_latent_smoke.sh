#!/usr/bin/env bash
# P8 step 2 smoke test (TASK.md): latent prediction and latent fine-tuning with Theta-200M.
set -euo pipefail
W=~/theta_work
SNAP=~/theta_dl/hf/hub/models--weightspacelabs--theta-200M/snapshots/f7e7f518f777035b8cb0dedf835603145c3caedf
run() { echo "$(date +%T) START $1"; shift; "$@"; echo "$(date +%T) END"; }
one() { # dataset zoo k lam_f
  [ -f $W/$1_ft.npz ] || run "export $1" env WS_DATASET=$1 .venv/bin/python scripts/theta/export_for_theta.py --zoo $2 --k $3 --budget 2048 --out $W/$1_ft.npz
  run "smoke $1" ~/theta_dl/env/bin/python scripts/theta/latent_smoke.py --data $W/$1_ft.npz --lape $W/lape.safetensors --theta $SNAP --lam-f $4 --out results/theta/$1
}
one mnist results/zoo_gpu 200 10
one cifar10 results/zoo_cifar 400 3
