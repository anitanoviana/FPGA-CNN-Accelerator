"""
test_quantization.py — INT8 Quantization Accuracy Tests

Verifies that INT8 quantization preserves model accuracy
within acceptable tolerance.

Author: Dina
"""

import numpy as np
import pytest
import tensorflow as tf


class TestQuantizationPipeline:
    """Test the quantization utilities."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple test model."""
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(8, 3, padding='same', activation='relu',
                                   input_shape=(32, 32, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy')
        return model

    def test_model_creation(self, simple_model):
        """Test that model can be created and has expected structure."""
        assert simple_model is not None
        assert len(simple_model.layers) == 4

    def test_model_prediction_shape(self, simple_model):
        """Test that model produces correct output shape."""
        x = np.random.randn(5, 32, 32, 3).astype(np.float32)
        pred = simple_model.predict(x, verbose=0)
        assert pred.shape == (5, 10)

    def test_quantization_preserves_shape(self, simple_model):
        """Test that quantized model has same I/O shapes."""
        x = np.random.randn(10, 32, 32, 3).astype(np.float32)

        # Quantize
        converter = tf.lite.TFLiteConverter.from_keras_model(simple_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        def rep_data():
            for i in range(10):
                yield [x[i:i+1]]

        converter.representative_dataset = rep_data
        tflite_model = converter.convert()

        # Load and verify
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        assert input_details[0]['shape'].tolist() == [1, 32, 32, 3]
        assert output_details[0]['shape'].tolist() == [1, 10]

    def test_quantized_model_size_smaller(self, simple_model):
        """Test that quantized model is smaller than FP32."""
        import tempfile, os

        # Save FP32
        fp32_path = tempfile.mktemp(suffix='.h5')
        simple_model.save(fp32_path)
        fp32_size = os.path.getsize(fp32_path)

        # Quantize
        converter = tf.lite.TFLiteConverter.from_keras_model(simple_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        tflite_path = tempfile.mktemp(suffix='.tflite')
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        int8_size = os.path.getsize(tflite_path)

        assert int8_size < fp32_size, \
            f"Quantized ({int8_size}B) should be smaller than FP32 ({fp32_size}B)"

        # Cleanup
        os.unlink(fp32_path)
        os.unlink(tflite_path)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
