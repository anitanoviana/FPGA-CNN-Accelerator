#!/bin/bash
# run_sim.sh — Run HLS C Simulation
#
# Usage: ./scripts/run_sim.sh
#
# Author: Dina

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
HLS_SRC="$PROJECT_DIR/src/hls"

echo "╔══════════════════════════════════════════════════╗"
echo "║     CNN Accelerator — C Simulation Runner        ║"
echo "╚══════════════════════════════════════════════════╝"

if ! command -v vitis_hls &> /dev/null; then
    echo "ERROR: vitis_hls not found in PATH"
    exit 1
fi

cd "$HLS_SRC"
echo "Running C simulation..."
vitis_hls -f hls_config.tcl

echo ""
echo "═══ Simulation Complete ═══"
