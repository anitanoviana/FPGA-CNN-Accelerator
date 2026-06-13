"""
quantize.py — INT8 Post-Training Quantization Pipeline

Shared quantization utilities for all model architectures.
Supports both per-channel and per-tensor quantization.

Author: Dina
"""

import os
import numpy as np
import tensorflow as tf


def create_representative_dataset(x_data, num_samples=200):
    """Create representative dataset generator for quantization calibration.

    Args:
        x_data: Calibration data (numpy array or tf.data.Dataset)
        num_samples: Number of samples for calibration

    Yields:
        Single sample wrapped in a list (TFLite requirement)
    """
    if isinstance(x_data, tf.data.Dataset):
        for image, _ in x_data.unbatch().batch(1).take(num_samples):
            yield [tf.cast(image, tf.float32)]
    else:
        indices = np.random.choice(len(x_data), min(num_samples, len(x_data)),
                                   replace=False)
        for idx in indices:
            yield [x_data[idx:idx+1].astype(np.float32)]


def quantize_model(model, representative_data, output_path,
                   input_type=tf.int8, output_type=tf.int8):
    """Quantize a Keras model to INT8.

    Args:
        model: Trained Keras model
        representative_data: Calibration data (numpy or tf.data.Dataset)
        output_path: Path to save .tflite file
        input_type: Input tensor type (default: INT8)
        output_type: Output tensor type (default: INT8)

    Returns:
        Dictionary with quantization results
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: create_representative_dataset(
        representative_data
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = input_type
    converter.inference_output_type = output_type

    quantized_model = converter.convert()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(quantized_model)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)

    return {
        'path': output_path,
        'size_mb': round(size_mb, 2),
        'input_type': str(input_type),
        'output_type': str(output_type)
    }


def benchmark_tflite(model_path, x_test, y_test):
    """Benchmark a TFLite model for accuracy and latency.

    Args:
        model_path: Path to .tflite file
        x_test: Test images (numpy array)
        y_test: Test labels (numpy array)

    Returns:
        Dictionary with benchmark results
    """
    import time

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Quantization parameters
    input_scale = input_details[0].get('quantization_parameters', {}).get('scales', [1.0])[0]
    input_zero = input_details[0].get('quantization_parameters', {}).get('zero_points', [0])[0]

    correct = 0
    latencies = []

    for i in range(len(x_test)):
        input_data = x_test[i:i+1].astype(np.float32)

        # Quantize input if model expects INT8
        if input_details[0]['dtype'] == np.int8:
            input_data = (input_data / input_scale + input_zero).astype(np.int8)

        start = time.perf_counter()
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        latency = (time.perf_counter() - start) * 1000  # ms
        latencies.append(latency)

        pred = interpreter.get_tensor(output_details[0]['index'])
        if np.argmax(pred) == (np.argmax(y_test[i]) if y_test.ndim > 1 else y_test[i]):
            correct += 1

    accuracy = correct / len(x_test)
    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)

    return {
        'accuracy': round(accuracy, 4),
        'avg_latency_ms': round(avg_latency, 2),
        'p95_latency_ms': round(p95_latency, 2),
        'throughput_fps': round(1000 / avg_latency, 1),
        'total_samples': len(x_test)
    }
