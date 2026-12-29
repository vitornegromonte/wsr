#!/usr/bin/env bash
# P8 step 3 (TASK.md): revised latent CWUP vs the weight-space CWUP hybrid, CIFAR-10, P2 protocol.
#   smoke:  scripts/remote/launch.sh 0 p8_lc_smoke bash scripts/remote/runs/2026-12-29_p8_latent_cwup.sh smoke
#   full:   ... p8_lc_a bash scripts/remote/runs/2026-12-29_p8_latent_cwup.sh 512 8192   (one GPU each)
set -euo pipefail
W=~/theta_work
SNAP=~/theta_dl/hf/hub/models--weightspacelabs--theta-200M/snapshots/f7e7f518f777035b8cb0dedf835603145c3caedf
TPY=~/theta_dl/env/bin/python
run() { echo "$(date +%T) START $1"; shift; "$@"; echo "$(date +%T) END"; }
if [ "$1" = smoke ]; then
  [ -f $W/mnist_lc_smoke.npz ] || run "export smoke" env WS_DATASET=mnist .venv/bin/python scripts/theta/export_for_theta.py --zoo results/zoo_gpu --k 200 --budget 512 --draws 2 --out $W/mnist_lc_smoke.npz
  run "smoke" $TPY scripts/theta/latent_cwup.py --data $W/mnist_lc_smoke.npz --lape $W/lape.safetensors --theta $SNAP --budget 512 --val 10 --folds 2 --fit-steps 20 --ft-max-steps 40 --out results/latent_cwup_smoke
  exit 0
fi
# The export is shared by every budget (samples are nested prefixes); wait if another chain makes it.
lock=$W/cifar10_lc.lock
if mkdir $lock 2>/dev/null; then
  [ -f $W/cifar10_lc.npz ] || run "export cifar10" env WS_DATASET=cifar10 .venv/bin/python scripts/theta/export_for_theta.py --zoo results/zoo_cifar_200 --k 400 --budget 8192 --draws 8 --out $W/cifar10_lc.npz
  touch $W/cifar10_lc.done
fi
while [ ! -f $W/cifar10_lc.done ]; do sleep 30; done
for b in "$@"; do
  cmp=results/hybrid_budget_wide/continuation_b$b.json
  extra=(); [ -f $cmp ] && extra=(--compare $cmp)
  run "latent cwup $b" $TPY scripts/theta/latent_cwup.py --data $W/cifar10_lc.npz --lape $W/lape.safetensors --theta $SNAP --budget $b "${extra[@]}" --out results/latent_cwup
done
