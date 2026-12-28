#!/usr/bin/env bash
# Start a command on one GPU of the remote machine and return immediately.
#   scripts/remote/launch.sh GPU NAME COMMAND...
#   scripts/remote/launch.sh 0 cwup_cifar ws run cwup_levels --dataset cifar10 --zoo results/zoo_cifar
# A leading `ws` runs the launcher from the remote environment. Output goes to ~/logs/NAME.log,
# and the real exit code to ~/logs/NAME.status when the command ends (see status.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/remote/common.sh
[ $# -ge 3 ] || { sed -n '2,6p' "$0"; exit 2; }
gpu=$1 name=$2; shift 2
[ "$1" = ws ] && { shift; set -- .venv/bin/python -m weight_space "$@"; }
# The command travels as a script on stdin, so its arguments need only one level of quoting.
{
  echo "cd $WS_REMOTE_DIR"
  echo "export CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_PREALLOCATE=false"
  printf '%q ' "$@"; echo "> ~/logs/$name.log 2>&1"
  echo "echo \$? > ~/logs/$name.status"
} | "${SSH[@]}" "mkdir -p ~/logs && rm -f ~/logs/$name.status && cat > ~/logs/$name.sh"
"${SSH[@]}" "nohup bash ~/logs/$name.sh >/dev/null 2>&1 &"
echo "started $name on GPU $gpu; log ~/logs/$name.log"
