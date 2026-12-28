# Shared settings for the remote GPU scripts. Source it; do not run it.
#   WS_REMOTE      ssh host of the GPU machine (required; an alias from ~/.ssh/config works)
#   WS_REMOTE_DIR  project directory on that machine (default: ~/weight-space)
: "${WS_REMOTE:?set WS_REMOTE to the ssh host of the GPU machine}"
WS_REMOTE_DIR="${WS_REMOTE_DIR:-~/weight-space}"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 "$WS_REMOTE")
