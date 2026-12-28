#!/usr/bin/env bash
# Report each named run as running, done (exit 0) or failed (exit code), with its last log line.
#   scripts/remote/status.sh NAME...
# Exits 0 when every run has finished, 1 while any is still running, 2 if the host is unreachable.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/remote/common.sh
[ $# -ge 1 ] || { sed -n '2,4p' "$0"; exit 2; }
out=$("${SSH[@]}" "for n in $*; do
  if [ -f ~/logs/\$n.status ]; then s=\$(cat ~/logs/\$n.status); [ \"\$s\" = 0 ] && st=done || st=\"failed (exit \$s)\";
  elif [ -f ~/logs/\$n.log ]; then st=running; else st='not found'; fi
  printf '%-28s %-18s %s\n' \"\$n\" \"\$st\" \"\$(tail -n 1 ~/logs/\$n.log 2>/dev/null | cut -c1-90)\"; done") || {
  echo "cannot reach $WS_REMOTE"; exit 2; }
echo "$out"
! grep -q " running " <<<"$out"
