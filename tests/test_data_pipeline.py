"""
test_data_pipeline.py — Data Loading & Preprocessing Tests

Verifies that data loaders produce correctly shaped and normalized outputs.

Author: Dina
"""

import numpy as np
import pytest
import tensorflow as tf


class TestCIFAR100Loader:
    """Test CIFAR-100 data loading."""

    def test_cifar100_loads(self):
        """Test that CIFAR-100 loads successfully."""
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data()
        assert x_train.shape == (50000, 32, 32, 3)
        assert x_test.shape == (10000, 32, 32, 3)

    def test_cifar100_normalization(self):
        """Test that data can be normalized to [0, 1]."""
        (x_train, _), _ = tf.keras.datasets.cifar100.load_data()
        x_norm = x_train.astype('float32') / 255.0
        assert x_norm.min() >= 0.0
        assert x_norm.max() <= 1.0

    def test_cifar100_classes(self):
        """Test that labels are in correct range."""
        (_, y_train), _ = tf.keras.datasets.cifar100.load_data()
        assert y_train.min() >= 0
        assert y_train.max() < 100


class TestDataAugmentation:
    """Test data augmentation pipeline."""

    def test_augmentation_preserves_shape(self):
        """Test that augmented images have same shape."""
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            horizontal_flip=True
        )

        x = np.random.randn(10, 32, 32, 3).astype('float32')
        y = np.zeros((10, 100))

        gen = datagen.flow(x, y, batch_size=5)
        x_batch, y_batch = next(gen)

        assert x_batch.shape == (5, 32, 32, 3)
        assert y_batch.shape == (5, 100)


class TestQuantizeModule:
    """Test quantize.py utilities."""

    def test_representative_dataset_generator(self):
        """Test that representative dataset yields correct format."""
        from src.utils.quantize import create_representative_dataset

        x_data = np.random.randn(50, 32, 32, 3).astype(np.float32)
        gen = create_representative_dataset(x_data, num_samples=5)

        samples = list(gen)
        assert len(samples) == 5
        assert samples[0][0].shape == (1, 32, 32, 3)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
