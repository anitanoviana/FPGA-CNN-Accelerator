/**
 * @file hls_config.tcl
 * @brief Vitis HLS Synthesis Script
 *
 * Automates the HLS design flow:
 *   1. Create project & add source files
 *   2. Set top function
 *   3. Run C simulation
 *   4. Run C synthesis
 *   5. Generate synthesis reports
 *   6. Export IP for Vivado integration
 *
 * Usage: vitis_hls -f hls_config.tcl
 *
 * @author Dina
 * @date 2026
 */

# ─────────────────────────────────────────────────────────────────────
# Project Configuration
# ─────────────────────────────────────────────────────────────────────

set project_name    "cnn_accelerator"
set top_function    "cnn_accelerator"
set part            "xc7z020clg484-1"     ;# Zynq-7020
set clock_period    10.0                   ;# 100 MHz target

# ─────────────────────────────────────────────────────────────────────
# Create Project
# ─────────────────────────────────────────────────────────────────────

open_project -reset $project_name
set_top $top_function

# Add source files
add_files cnn_accelerator.cpp
add_files cnn_accelerator.h
add_files -tb cnn_testbench.cpp

# ─────────────────────────────────────────────────────────────────────
# Solution: Default Synthesis
# ─────────────────────────────────────────────────────────────────────

open_solution "solution1" -flow_target vivado
set_part $part
create_clock -period $clock_period -name default

# ─────────────────────────────────────────────────────────────────────
# Run C Simulation
# ─────────────────────────────────────────────────────────────────────

puts "═══ Running C Simulation ═══"
csim_design -clean
puts "C Simulation: PASSED"

# ─────────────────────────────────────────────────────────────────────
# Run C Synthesis
# ─────────────────────────────────────────────────────────────────────

puts "═══ Running C Synthesis ═══"
csynth_design
puts "C Synthesis: COMPLETE"

# ─────────────────────────────────────────────────────────────────────
# Export Reports
# ─────────────────────────────────────────────────────────────────────

puts "═══ Exporting Reports ═══"
report_design -report
report_resource
report_timing

# ─────────────────────────────────────────────────────────────────────
# Export IP for Vivado
# ─────────────────────────────────────────────────────────────────────

puts "═══ Exporting IP ═══"
export_design -format ip_catalog -description "CNN Accelerator IP" -vendor "fpga-cnn" -library "accelerator" -version "1.0"
puts "IP Export: COMPLETE"

# ─────────────────────────────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────────────────────────────

close_project
puts "═══ HLS Flow Complete ═══"
