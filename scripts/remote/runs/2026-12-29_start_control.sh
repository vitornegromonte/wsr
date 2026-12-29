#!/usr/bin/env bash
# Start control (TASK.md): is the hybrid's gain the prediction's, or any moved start's?
#   smoke: scripts/remote/launch.sh 0 sc_smoke bash scripts/remote/runs/2026-12-29_start_control.sh smoke
#   full:  scripts/remote/launch.sh 0 sc bash scripts/remote/runs/2026-12-29_start_control.sh 512 2048 8192
set -euo pipefail
W=~/theta_work
SNAP=~/theta_dl/hf/hub/models--weightspacelabs--theta-200M/snapshots/f7e7f518f777035b8cb0dedf835603145c3caedf
TPY=~/theta_dl/env/bin/python
run() { echo "$(date +%T) START $1"; shift; "$@"; echo "$(date +%T) END"; }
if [ "$1" = smoke ]; then
  $TPY -c "import numpy as np; d=np.load('$W/mnist_lc_smoke.npz'); r=np.random.default_rng(0); np.savez('$W/fake_pred_b512.npz', pred=d['src']+0.01*r.standard_normal(d['src'].shape).astype('float32'), budget=512)"
  run smoke $TPY scripts/theta/start_control.py --data $W/mnist_lc_smoke.npz --preds $W/fake_pred_b512.npz --lape $W/lape.safetensors --theta $SNAP --val 10 --folds 2 --fit-steps 20 --ft-max-steps 40 --out results/start_control_smoke
  exit 0
fi
preds=()
for b in "$@"; do
  f=$W/cwup_pred_b$b.npz; preds+=($f)
  [ -f $f ] || run "cwup predictions $b" env WS_DATASET=cifar10 .venv/bin/python scripts/theta/export_cwup_predictions.py --zoo results/zoo_cifar_200 --p2b results/hybrid_budget_wide/continuation_b$b.json --budget $b --out $f
done
run control $TPY scripts/theta/start_control.py --data $W/cifar10_lc.npz --preds "${preds[@]}" --lape $W/lape.safetensors --theta $SNAP --out results/start_control
