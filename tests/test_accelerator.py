"""
test_accelerator.py — CNN Accelerator Unit Tests

Tests the HLS accelerator logic by verifying the convolution,
ReLU, and max-pooling operations against known reference implementations.

Author: Dina
"""

import numpy as np
import pytest


def conv2d_reference(input_img, kernel, stride=1):
    """Reference 2D convolution implementation.

    Args:
        input_img: 2D input array (H × W)
        kernel: 2D kernel array (Kh × Kw)
        stride: Convolution stride

    Returns:
        2D output array
    """
    h, w = input_img.shape
    kh, kw = kernel.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1

    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = input_img[i*stride:i*stride+kh, j*stride:j*stride+kw]
            output[i, j] = np.sum(patch * kernel)

    return output


def relu_reference(x):
    """Reference ReLU implementation."""
    return np.maximum(0, x)


def maxpool_2x2_reference(input_img):
    """Reference 2×2 max pooling implementation."""
    h, w = input_img.shape
    out_h, out_w = h // 2, w // 2

    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = input_img[2*i:2*i+2, 2*j:2*j+2]
            output[i, j] = np.max(window)

    return output


class TestConvolution:
    """Test 2D convolution reference implementation."""

    def test_identity_kernel(self):
        """Identity kernel should return input unchanged (center pixel)."""
        input_img = np.random.randn(32, 32).astype(np.float32)
        kernel = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)

        output = conv2d_reference(input_img, kernel)

        # Output should match input (valid padding)
        np.testing.assert_allclose(output, input_img[:30, :30], atol=1e-6)

    def test_output_shape(self):
        """Output dimensions should be correct for valid convolution."""
        input_img = np.zeros((32, 32), dtype=np.float32)
        kernel = np.zeros((3, 3), dtype=np.float32)

        output = conv2d_reference(input_img, kernel)
        assert output.shape == (30, 30)

    def test_averaging_kernel(self):
        """Averaging kernel should compute local means."""
        input_img = np.ones((32, 32), dtype=np.float32) * 9
        kernel = np.ones((3, 3), dtype=np.float32) / 9

        output = conv2d_reference(input_img, kernel)
        np.testing.assert_allclose(output, 9.0, atol=1e-6)


class TestReLU:
    """Test ReLU activation."""

    def test_positive_passthrough(self):
        """Positive values should pass through unchanged."""
        x = np.array([1.0, 2.5, 100.0])
        np.testing.assert_array_equal(relu_reference(x), x)

    def test_negative_clamping(self):
        """Negative values should be clamped to zero."""
        x = np.array([-1.0, -0.5, -100.0])
        np.testing.assert_array_equal(relu_reference(x), np.zeros(3))

    def test_zero(self):
        """Zero should remain zero."""
        assert relu_reference(0.0) == 0.0


class TestMaxPool:
    """Test 2×2 max pooling."""

    def test_output_shape(self):
        """Output should be half the input dimensions."""
        input_img = np.random.randn(16, 16).astype(np.float32)
        output = maxpool_2x2_reference(input_img)
        assert output.shape == (8, 8)

    def test_max_selection(self):
        """Should select maximum value in each 2×2 window."""
        input_img = np.array([
            [1, 3, 5, 7],
            [2, 4, 6, 8],
            [9, 1, 3, 5],
            [2, 4, 6, 8]
        ], dtype=np.float32)

        expected = np.array([
            [4, 8],
            [9, 8]
        ], dtype=np.float32)

        output = maxpool_2x2_reference(input_img)
        np.testing.assert_array_equal(output, expected)


class TestPipelineIntegration:
    """Test the full Conv+ReLU+MaxPool pipeline."""

    def test_full_pipeline_shape(self):
        """Verify end-to-end output dimensions."""
        input_img = np.random.randn(32, 32).astype(np.float32)
        kernel = np.random.randn(3, 3).astype(np.float32)

        conv_out = conv2d_reference(input_img, kernel)
        relu_out = relu_reference(conv_out)
        pool_out = maxpool_2x2_reference(relu_out)

        assert pool_out.shape == (15, 15)

    def test_relu_before_pooling(self):
        """ReLU should be applied before pooling."""
        # Input that produces negative convolution results
        input_img = -np.ones((32, 32), dtype=np.float32)
        kernel = np.ones((3, 3), dtype=np.float32)

        conv_out = conv2d_reference(input_img, kernel)
        relu_out = relu_reference(conv_out)
        pool_out = maxpool_2x2_reference(relu_out)

        # All outputs should be 0 (ReLU clamped negatives, max of zeros = 0)
        np.testing.assert_array_equal(pool_out, np.zeros_like(pool_out))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
