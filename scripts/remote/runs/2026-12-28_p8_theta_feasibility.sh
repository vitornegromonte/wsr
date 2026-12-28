#!/usr/bin/env bash
# P8 step 0-2 (TASK.md): Theta feasibility. Export our networks (project env, JAX), make LAPE vectors
# with a local Qwen3-Embedding-8B (Theta env, torch), then round trip + oracle per dataset.
# Theta env: ~/theta_dl/env (uv venv with wsl-theta 1.0.2); weights in ~/theta_dl/hf (pinned revision).
set -euo pipefail
W=~/theta_work; mkdir -p $W
SNAP=~/theta_dl/hf/hub/models--weightspacelabs--theta-200M/snapshots/f7e7f518f777035b8cb0dedf835603145c3caedf
TPY=~/theta_dl/env/bin/python
run() { echo "$(date +%T) START $1"; shift; "$@"; echo "$(date +%T) END"; }
[ -f $W/mnist.npz ] || run "export mnist" env WS_DATASET=mnist .venv/bin/python scripts/theta/export_for_theta.py --zoo results/zoo_gpu --k 200 --out $W/mnist.npz
[ -f $W/cifar10.npz ] || run "export cifar10" env WS_DATASET=cifar10 .venv/bin/python scripts/theta/export_for_theta.py --zoo results/zoo_cifar --k 400 --out $W/cifar10.npz
[ -f $W/lape.safetensors ] || run "lape" env HF_HOME=$HOME/theta_dl/hf $TPY scripts/theta/lape_gen.py --theta $SNAP --cache $HOME/theta_dl/hf/hub --out $W/lape.safetensors
for ds in mnist cifar10; do
  [ -f results/theta/$ds/roundtrip_oracle.json ] && continue
  run "oracle $ds" $TPY scripts/theta/roundtrip_oracle.py --data $W/$ds.npz --lape $W/lape.safetensors --theta $SNAP --out results/theta/$ds
done
