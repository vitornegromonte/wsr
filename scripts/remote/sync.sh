#!/usr/bin/env bash
# Copy the code to the GPU machine. Results, data, the environment and caches are never
# touched on either side; files deleted locally are deleted remotely.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/remote/common.sh
rsync -az --delete \
  --exclude .git --exclude .venv --exclude __pycache__ --exclude .ruff_cache \
  --exclude .pytest_cache --exclude .hypothesis --exclude 'results*' --exclude data \
  ./ "$WS_REMOTE:$WS_REMOTE_DIR/"
echo "synced to $WS_REMOTE:$WS_REMOTE_DIR"
