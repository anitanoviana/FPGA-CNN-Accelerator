/**
 * @file cnn_accelerator.h
 * @brief CNN Hardware Accelerator — Type Definitions & Constants
 *
 * Defines the AXI4-Stream interface types, tensor dimensions, and
 * configuration constants for the FPGA-based CNN inference pipeline.
 *
 * Target: Xilinx Zynq-7000 / Zynq UltraScale+ FPGAs
 * Tool:   Xilinx Vitis HLS 2023.1+
 *
 * @author Dina
 * @date 2026
 */

#ifndef CNN_ACCELERATOR_H
#define CNN_ACCELERATOR_H

#include "hls_stream.h"
#include "ap_axi_sdata.h"
#include "ap_int.h"

// ─────────────────────────────────────────────────────────────────────
// AXI4-Stream Interface Type
// ─────────────────────────────────────────────────────────────────────

/**
 * AXI4-Stream data type with 32-bit data bus.
 * Fields: data (payload), keep (byte enable), strb (strobe),
 *         user (sideband), last (packet boundary), dest (routing), id (tag).
 */
typedef ap_axiu<32, 1, 1, 1> AXI_VAL;

// ─────────────────────────────────────────────────────────────────────
// Tensor Dimensions
// ─────────────────────────────────────────────────────────────────────

/// Input tensor: 32×32 single-channel image (flattened)
#define INPUT_HEIGHT    32
#define INPUT_WIDTH     32
#define INPUT_SIZE      (INPUT_HEIGHT * INPUT_WIDTH)   // 1024

/// Convolution filter: 3×3 kernel
#define FILTER_HEIGHT   3
#define FILTER_WIDTH    3
#define FILTER_SIZE     (FILTER_HEIGHT * FILTER_WIDTH)  // 9

/// Convolution output: 16×16 (valid padding, stride 2)
#define CONV_OUT_HEIGHT 16
#define CONV_OUT_WIDTH  16
#define CONV_OUT_SIZE   (CONV_OUT_HEIGHT * CONV_OUT_WIDTH)  // 256

/// Max pooling output: 8×8 (2×2 window, stride 2)
#define POOL_HEIGHT     2
#define POOL_WIDTH      2
#define POOL_OUT_HEIGHT (CONV_OUT_HEIGHT / POOL_HEIGHT)  // 8
#define POOL_OUT_WIDTH  (CONV_OUT_WIDTH / POOL_WIDTH)    // 8
#define POOL_OUT_SIZE   (POOL_OUT_HEIGHT * POOL_OUT_WIDTH) // 64

// ─────────────────────────────────────────────────────────────────────
// Configuration Constants
// ─────────────────────────────────────────────────────────────────────

/// Data type for intermediate computations (float32)
typedef float DATA_T;

/// Stride for convolution (1 = no downsampling in conv, 2 in pooling)
#define CONV_STRIDE     1
#define POOL_STRIDE     2

/// Activation: ReLU (threshold = 0)
#define RELU_THRESHOLD  0.0f

#endif // CNN_ACCELERATOR_H
