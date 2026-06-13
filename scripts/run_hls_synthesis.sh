#!/bin/bash
# run_hls_synthesis.sh — Run Vitis HLS synthesis
#
# Usage: ./scripts/run_hls_synthesis.sh
#
# Author: Dina

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
HLS_SRC="$PROJECT_DIR/src/hls"

echo "╔══════════════════════════════════════════════════╗"
echo "║     CNN Accelerator — HLS Synthesis Runner       ║"
echo "╚══════════════════════════════════════════════════╝"

# Check Vitis HLS
if ! command -v vitis_hls &> /dev/null; then
    echo "ERROR: vitis_hls not found in PATH"
    echo "Source the Xilinx tools environment:"
    echo "  source /opt/Xilinx/Vitis_HLS/2023.1/settings64.sh"
    exit 1
fi

echo ""
echo "═══ Running HLS Synthesis ═══"
echo "  Source: $HLS_SRC"
echo "  Target: xc7z020clg484-1 (Zynq-7020)"
echo "  Clock:  100 MHz"
echo ""

cd "$HLS_SRC"
vitis_hls -f hls_config.tcl

echo ""
echo "═══ Synthesis Complete ═══"
echo "  Reports: $HLS_SRC/cnn_accelerator/solution1/syn/report/"
echo "  IP:      $HLS_SRC/cnn_accelerator/solution1/impl/ip/"
