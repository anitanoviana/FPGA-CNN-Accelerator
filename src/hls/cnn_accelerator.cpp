/**
 * @file cnn_accelerator.cpp
 * @brief CNN Hardware Accelerator — HLS C++ Implementation
 *
 * Implements a complete CNN inference pipeline in hardware:
 *   1. Input tensor loading via AXI4-Stream
 *   2. 3×3 Convolution with configurable stride
 *   3. ReLU activation
 *   4. 2×2 Max Pooling with stride 2
 *   5. Output tensor streaming via AXI4-Stream
 *
 * Design Goals:
 *   - II=1 pipeline for maximum throughput
 *   - Full array partitioning for parallel access
 *   - AXI4-Stream interface for seamless SoC integration
 *   - Free-running (no block-level handshaking)
 *
 * Target: Xilinx Zynq-7000 / Zynq UltraScale+ FPGAs
 * Tool:   Xilinx Vitis HLS 2023.1+
 *
 * @author Dina
 * @date 2026
 */

#include "cnn_accelerator.h"

// ─────────────────────────────────────────────────────────────────────
// Helper: Read tensor from AXI4-Stream
// ─────────────────────────────────────────────────────────────────────

/**
 * @brief Read a 1D tensor from the AXI4-Stream input.
 * @param stream  Input AXI4-Stream
 * @param buffer  Destination array
 * @param size    Number of elements to read
 */
static void read_tensor(hls::stream<AXI_VAL> &stream, DATA_T *buffer, int size) {
    #pragma HLS INLINE
    for (int i = 0; i < size; i++) {
        #pragma HLS PIPELINE II=1
        AXI_VAL val = stream.read();
        buffer[i] = val.data;
    }
}

// ─────────────────────────────────────────────────────────────────────
// Helper: Write tensor to AXI4-Stream
// ─────────────────────────────────────────────────────────────────────

/**
 * @brief Write a 1D tensor to the AXI4-Stream output.
 * @param stream  Output AXI4-Stream
 * @param buffer  Source array
 * @param size    Number of elements to write
 */
static void write_tensor(hls::stream<AXI_VAL> &stream, const DATA_T *buffer, int size) {
    #pragma HLS INLINE
    for (int i = 0; i < size; i++) {
        #pragma HLS PIPELINE II=1
        AXI_VAL val;
        val.data = buffer[i];
        val.keep = 0xF;           // All bytes valid
        val.strb = 0xF;           // All bytes strobed
        val.user = 0;             // No sideband
        val.last = (i == size - 1);  // TLAST on last element
        val.dest = 0;             // Default destination
        val.id   = 0;             // No transaction ID
        stream.write(val);
    }
}

// ─────────────────────────────────────────────────────────────────────
// Stage 1: 2D Convolution with ReLU Activation
// ─────────────────────────────────────────────────────────────────────

/**
 * @brief Compute 2D convolution + ReLU on input tensor.
 *
 * Applies a 3×3 filter over the 32×32 input with valid padding,
 * producing a 16×16 output. ReLU activation is applied inline.
 *
 * @param input   Flattened 32×32 input tensor
 * @param filter  3×3 convolution kernel (9 elements)
 * @param output  Flattened 16×16 output tensor (256 elements)
 */
static void conv2d_relu(const DATA_T *input, const DATA_T *filter, DATA_T *output) {
    #pragma HLS INLINE off

    int out_idx = 0;
    for (int row = 0; row < CONV_OUT_HEIGHT; row++) {
        for (int col = 0; col < CONV_OUT_WIDTH; col++) {
            #pragma HLS PIPELINE II=1

            // Compute 3×3 convolution at position (row, col)
            DATA_T acc = 0;
            for (int kr = 0; kr < FILTER_HEIGHT; kr++) {
                for (int kc = 0; kc < FILTER_WIDTH; kc++) {
                    int in_row = row * CONV_STRIDE + kr;
                    int in_col = col * CONV_STRIDE + kc;
                    int in_idx = in_row * INPUT_WIDTH + in_col;
                    int flt_idx = kr * FILTER_WIDTH + kc;
                    acc += input[in_idx] * filter[flt_idx];
                }
            }

            // ReLU activation: max(0, acc)
            output[out_idx++] = (acc < RELU_THRESHOLD) ? RELU_THRESHOLD : acc;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// Stage 2: 2×2 Max Pooling
// ─────────────────────────────────────────────────────────────────────

/**
 * @brief Apply 2×2 max pooling with stride 2.
 *
 * Reduces spatial dimensions by half: 16×16 → 8×8.
 * Each output element is the maximum of a 2×2 window.
 *
 * @param input   Flattened 16×16 input tensor (256 elements)
 * @param output  Flattened 8×8 output tensor (64 elements)
 */
static void maxpool_2x2(const DATA_T *input, DATA_T *output) {
    #pragma HLS INLINE off

    int out_idx = 0;
    for (int row = 0; row < POOL_OUT_HEIGHT; row++) {
        for (int col = 0; col < POOL_OUT_WIDTH; col++) {
            #pragma HLS PIPELINE II=1

            // Find maximum in 2×2 window
            DATA_T max_val = 0;
            for (int pr = 0; pr < POOL_HEIGHT; pr++) {
                for (int pc = 0; pc < POOL_WIDTH; pc++) {
                    int in_row = row * POOL_STRIDE + pr;
                    int in_col = col * POOL_STRIDE + pc;
                    int in_idx = in_row * CONV_OUT_WIDTH + in_col;
                    DATA_T val = input[in_idx];
                    if (val > max_val) {
                        max_val = val;
                    }
                }
            }
            output[out_idx++] = max_val;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// Top-Level: CNN Accelerator
// ─────────────────────────────────────────────────────────────────────

/**
 * @brief Top-level CNN accelerator function.
 *
 * Complete inference pipeline:
 *   AXI4-Stream In → Load Input → Load Filter → Conv+ReLU → MaxPool → AXI4-Stream Out
 *
 * Interface:
 *   - in_data:  AXI4-Stream input (1024 floats + 9 floats)
 *   - out_data: AXI4-Stream output (64 floats)
 *
 * @param in_data   Input AXI4-Stream
 * @param out_data  Output AXI4-Stream
 */
void cnn_accelerator(hls::stream<AXI_VAL> &in_data,
                     hls::stream<AXI_VAL> &out_data) {
    // ── HLS Interface Pragmas ──────────────────────────────────────
    #pragma HLS INTERFACE axis port=in_data       name=s_axis_input
    #pragma HLS INTERFACE axis port=out_data      name=m_axis_output
    #pragma HLS INTERFACE ap_ctrl_none port=return // Free-running mode

    // ── Internal Buffers ───────────────────────────────────────────
    DATA_T input_buf[INPUT_SIZE];       // 32×32 input tensor
    DATA_T filter_buf[FILTER_SIZE];     // 3×3 convolution kernel
    DATA_T conv_out[CONV_OUT_SIZE];     // 16×16 conv output
    DATA_T pool_out[POOL_OUT_SIZE];     // 8×8 pooled output

    // ── Array Partitioning for Parallel Access ─────────────────────
    #pragma HLS ARRAY_PARTITION variable=input_buf  complete dim=1
    #pragma HLS ARRAY_PARTITION variable=filter_buf complete dim=1
    #pragma HLS ARRAY_PARTITION variable=conv_out   complete dim=1
    #pragma HLS ARRAY_PARTITION variable=pool_out   complete dim=1

    // ── Pipeline Execution ─────────────────────────────────────────

    // Stage 0: Load tensors from AXI4-Stream
    read_tensor(in_data, input_buf, INPUT_SIZE);
    read_tensor(in_data, filter_buf, FILTER_SIZE);

    // Stage 1: Convolution + ReLU activation
    conv2d_relu(input_buf, filter_buf, conv_out);

    // Stage 2: Max pooling (2×2, stride 2)
    maxpool_2x2(conv_out, pool_out);

    // Stage 3: Stream output tensor
    write_tensor(out_data, pool_out, POOL_OUT_SIZE);
}
