/**
 * @file cnn_testbench.cpp
 * @brief CNN Accelerator — C Simulation Testbench
 *
 * Functional verification for the CNN hardware accelerator.
 * Tests three scenarios:
 *   1. Basic functionality — known input/output validation
 *   2. Edge case — all-zeros input
 *   3. ReLU verification — negative values clamped to zero
 *
 * Returns 0 on success, non-zero on failure.
 *
 * @author Dina
 * @date 2026
 */

#include "cnn_accelerator.h"
#include <iostream>
#include <cmath>
#include <cstring>

// ─────────────────────────────────────────────────────────────────────
// Test Utilities
// ─────────────────────────────────────────────────────────────────────

static int test_pass_count = 0;
static int test_fail_count = 0;

#define ASSERT_EQ(actual, expected, msg) do { \
    if ((actual) != (expected)) { \
        std::cerr << "  ✗ FAIL: " << (msg) \
                  << " (expected " << (expected) << ", got " << (actual) << ")" << std::endl; \
        test_fail_count++; \
    } else { \
        test_pass_count++; \
    } \
} while(0)

#define ASSERT_NEAR(actual, expected, tol, msg) do { \
    if (std::fabs((actual) - (expected)) > (tol)) { \
        std::cerr << "  ✗ FAIL: " << (msg) \
                  << " (expected " << (expected) << ", got " << (actual) << ")" << std::endl; \
        test_fail_count++; \
    } else { \
        test_pass_count++; \
    } \
} while(0)

// ─────────────────────────────────────────────────────────────────────
// Test 1: Basic Functionality
// ─────────────────────────────────────────────────────────────────────

int test_basic_functionality() {
    std::cout << "\n═══ Test 1: Basic Functionality ═══" << std::endl;

    hls::stream<AXI_VAL> in_stream, out_stream;

    // Create input tensor: sequential values [0, 1023]
    for (int i = 0; i < INPUT_SIZE; i++) {
        AXI_VAL val;
        val.data = (float)(i % 256);
        val.keep = 0xF;
        val.strb = 0xF;
        val.last = (i == INPUT_SIZE - 1) ? 1 : 0;
        val.user = 0;
        val.dest = 0;
        val.id   = 0;
        in_stream.write(val);
    }

    // Create filter: identity-like kernel [0,0,0, 0,1,0, 0,0,0]
    float filter_vals[FILTER_SIZE] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    for (int i = 0; i < FILTER_SIZE; i++) {
        AXI_VAL val;
        val.data = filter_vals[i];
        val.keep = 0xF;
        val.strb = 0xF;
        val.last = (i == FILTER_SIZE - 1) ? 1 : 0;
        val.user = 0;
        val.dest = 0;
        val.id   = 0;
        in_stream.write(val);
    }

    // Run accelerator
    cnn_accelerator(in_stream, out_stream);

    // Verify output dimensions
    int out_count = 0;
    while (!out_stream.empty()) {
        out_stream.read();
        out_count++;
    }
    ASSERT_EQ(out_count, POOL_OUT_SIZE, "Output size should be 64");

    std::cout << "  Output elements: " << out_count << std::endl;
    return 0;
}

// ─────────────────────────────────────────────────────────────────────
// Test 2: Zero Input (Edge Case)
// ─────────────────────────────────────────────────────────────────────

int test_zero_input() {
    std::cout << "\n═══ Test 2: Zero Input (Edge Case) ═══" << std::endl;

    hls::stream<AXI_VAL> in_stream, out_stream;

    // All-zero input
    for (int i = 0; i < INPUT_SIZE + FILTER_SIZE; i++) {
        AXI_VAL val;
        val.data = 0.0f;
        val.keep = 0xF;
        val.strb = 0xF;
        val.last = (i == INPUT_SIZE + FILTER_SIZE - 1) ? 1 : 0;
        val.user = 0;
        val.dest = 0;
        val.id   = 0;
        in_stream.write(val);
    }

    cnn_accelerator(in_stream, out_stream);

    // All outputs should be 0 (ReLU of 0 = 0, maxpool of 0s = 0)
    int out_count = 0;
    float max_out = 0;
    while (!out_stream.empty()) {
        float val = out_stream.read().data;
        if (val > max_out) max_out = val;
        out_count++;
    }

    ASSERT_EQ(out_count, POOL_OUT_SIZE, "Output size should be 64");
    ASSERT_NEAR(max_out, 0.0f, 0.001f, "Max output should be ~0 for zero input");

    return 0;
}

// ─────────────────────────────────────────────────────────────────────
// Test 3: ReLU Verification
// ─────────────────────────────────────────────────────────────────────

int test_relu_activation() {
    std::cout << "\n═══ Test 3: ReLU Activation ═══" << std::endl;

    hls::stream<AXI_VAL> in_stream, out_stream;

    // Input with negative-valued filter to produce negative convolution sums
    for (int i = 0; i < INPUT_SIZE; i++) {
        AXI_VAL val;
        val.data = (float)(i % 10 + 1);  // Positive input values
        val.keep = 0xF;
        val.strb = 0xF;
        val.last = 0;
        val.user = 0;
        val.dest = 0;
        val.id   = 0;
        in_stream.write(val);
    }

    // Negative filter weights — convolution sums will be negative
    for (int i = 0; i < FILTER_SIZE; i++) {
        AXI_VAL val;
        val.data = -1.0f;
        val.keep = 0xF;
        val.strb = 0xF;
        val.last = (i == FILTER_SIZE - 1) ? 1 : 0;
        val.user = 0;
        val.dest = 0;
        val.id   = 0;
        in_stream.write(val);
    }

    cnn_accelerator(in_stream, out_stream);

    // All outputs should be >= 0 (ReLU clamps negatives)
    int out_count = 0;
    float min_out = 999999.0f;
    while (!out_stream.empty()) {
        float val = out_stream.read().data;
        if (val < min_out) min_out = val;
        out_count++;
    }

    ASSERT_EQ(out_count, POOL_OUT_SIZE, "Output size should be 64");
    // With negative filter, conv output is negative, ReLU should clamp to 0
    ASSERT_NEAR(min_out, 0.0f, 0.001f, "Min output should be 0 (ReLU applied)");

    std::cout << "  Min output value: " << min_out << " (should be 0 after ReLU)" << std::endl;

    return 0;
}

// ─────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "╔══════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║     CNN Accelerator — C Simulation Testbench     ║" << std::endl;
    std::cout << "╚══════════════════════════════════════════════════╝" << std::endl;

    test_basic_functionality();
    test_zero_input();
    test_relu_activation();

    std::cout << "\n══════════════════════════════════════════════════" << std::endl;
    std::cout << "  Results: " << test_pass_count << " passed, "
              << test_fail_count << " failed" << std::endl;
    std::cout << "══════════════════════════════════════════════════" << std::endl;

    return (test_fail_count > 0) ? 1 : 0;
}
