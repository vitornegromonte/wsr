#!/usr/bin/env bash
# Copy result tables (Markdown and JSON only) from the remote machine into results/remote/.
#   scripts/remote/fetch.sh REMOTE_SUBDIR [LOCAL_NAME]
#   scripts/remote/fetch.sh results_diag/cwup_tuning cwup_tuning
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/remote/common.sh
[ $# -ge 1 ] || { sed -n '2,4p' "$0"; exit 2; }
src=${1%/} dst=results/remote/${2:-$(basename "$1")}
mkdir -p "$dst"
rsync -az --include '*/' --include '*.md' --include '*.json' --exclude '*' \
  "$WS_REMOTE:$WS_REMOTE_DIR/$src/" "$dst/"
echo "fetched into $dst"
