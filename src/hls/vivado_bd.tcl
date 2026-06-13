/**
 * @file vivado_bd.tcl
 * @brief Vivado Block Design Script
 *
 * Creates a complete Zynq SoC block design with:
 *   - Zynq PS (ARM Cortex-A9)
 *   - CNN Accelerator HLS IP
 *   - AXI SmartConnect interconnect
 *   - AXI Protocol Converters
 *
 * Usage: vivado -source vivado_bd.tcl
 *
 * @author Dina
 * @date 2026
 */

# ─────────────────────────────────────────────────────────────────────
# Project Setup
# ─────────────────────────────────────────────────────────────────────

set project_name "CNN_Accelerator_SoC"
set part         "xc7z020clg484-1"
set ip_repo      "./cnn_accelerator/solution1/impl/ip"

create_project $project_name ./$project_name -part $part -force

# ─────────────────────────────────────────────────────────────────────
# Add HLS IP Repository
# ─────────────────────────────────────────────────────────────────────

set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog

# ─────────────────────────────────────────────────────────────────────
# Create Block Design
# ─────────────────────────────────────────────────────────────────────

create_bd_design "system"

# Zynq Processing System
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR"} [get_bd_cells ps7]

# Configure PS7 for HP port
set_property -dict [list \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
] [get_bd_cells ps7]

# CNN Accelerator IP
create_bd_cell -type ip -vlnv fpga-cnn:accelerator:cnn_accelerator:1.0 cnn_acc

# AXI SmartConnect
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
] [get_bd_cells smartconnect]

# ─────────────────────────────────────────────────────────────────────
# Connections
# ─────────────────────────────────────────────────────────────────────

# PS GP0 → SmartConnect → CNN Accelerator
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] \
                    [get_bd_intf_pins smartconnect/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smartconnect/M00_AXI] \
                    [get_bd_intf_pins cnn_acc/s_axi_control]

# Clock and Reset
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Master "/ps7/M_AXI_GP0" Clk "Auto"} [get_bd_intf_pins cnn_acc/s_axi_control]

# ─────────────────────────────────────────────────────────────────────
# Validate & Generate
# ─────────────────────────────────────────────────────────────────────

validate_bd_design
save_bd_design

# Generate output products
generate_target all [get_files system.bd]

# Create HDL wrapper
make_wrapper -files [get_files system.bd] -top
add_files -norecurse ./$project_name/$project_name.srcs/sources_1/bd/system/hdl/system_wrapper.v

puts "═══ Block Design Complete ═══"
puts "Next steps:"
puts "  1. Run Synthesis: launch_runs synth_1 -jobs 4"
puts "  2. Run Implementation: launch_runs impl_1 -jobs 4"
puts "  3. Generate Bitstream: launch_runs impl_1 -to_step write_bitstream"
