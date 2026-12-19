#!/usr/bin/env sh
# Run the 20-step demo in a fresh workspace, then open the workbench.
# Usage: scripts/demo.sh [workspace-folder]   (default: ./demo-workspace)
set -e
WS="${1:-demo-workspace}"
nf --workspace "$WS" demo --fresh
echo
echo "Opening the workbench at http://127.0.0.1:8770 (Ctrl+C to stop)"
exec nf --workspace "$WS" serve --worker
