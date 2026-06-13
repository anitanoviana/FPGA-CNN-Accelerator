"""
data_loader.py — Dataset Loading & Preprocessing Utilities

Unified data loading interface for CIFAR-100, Caltech-101, and Tiny ImageNet.
Handles downloading, preprocessing, augmentation, and batching.

Author: Dina
"""

import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras.datasets import cifar100
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def load_cifar100(batch_size=128, augment=True):
    """Load CIFAR-100 with optional data augmentation.

    Returns:
        (train_gen, test_ds, num_classes, input_shape)
    """
    (x_train, y_train), (x_test, y_test) = cifar100.load_data()

    # Normalize
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    y_train = to_categorical(y_train, 100)
    y_test = to_categorical(y_test, 100)

    if augment:
        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode='nearest'
        )
        train_gen = datagen.flow(x_train, y_train, batch_size=batch_size)
    else:
        train_gen = tf.data.Dataset.from_tensor_slices(
            (x_train, y_train)
        ).shuffle(50000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices(
        (x_test, y_test)
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_gen, test_ds, 100, (32, 32, 3)


def load_caltech101(input_shape=(224, 224), batch_size=32):
    """Load Caltech-101 from TensorFlow Datasets.

    Returns:
        (ds_train, ds_test, num_classes, input_shape)
    """
    (ds_train, ds_test), info = tfds.load(
        'caltech101',
        split=['train[:80%]', 'train[80%:]'],
        shuffle_files=True,
        as_supervised=False,
        with_info=True
    )

    num_classes = info.features['label'].num_classes

    def preprocess(sample):
        image = tf.image.resize(sample['image'], input_shape)
        image = tf.cast(image, tf.float32) / 255.0
        return image, sample['label']

    ds_train = (ds_train.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
                .shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE))
    ds_test = (ds_test.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
               .batch(batch_size).prefetch(tf.data.AUTOTUNE))

    return ds_train, ds_test, num_classes, (*input_shape, 3)


def load_imagenette(input_shape=(64, 64), batch_size=64):
    """Load Imagenette (ImageNet subset) from TensorFlow Datasets.

    Returns:
        (ds_train, ds_test, num_classes, input_shape)
    """
    (ds_train, ds_test), info = tfds.load(
        'imagenette/320px-v2',
        split=['train', 'validation'],
        shuffle_files=True,
        as_supervised=True,
        with_info=True
    )

    num_classes = info.features['label'].num_classes

    def preprocess(image, label):
        image = tf.image.resize(image, input_shape)
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    ds_train = (ds_train.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
                .shuffle(2000).batch(batch_size).prefetch(tf.data.AUTOTUNE))
    ds_test = (ds_test.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
               .batch(batch_size).prefetch(tf.data.AUTOTUNE))

    return ds_train, ds_test, num_classes, (*input_shape, 3)


def get_loader(dataset_name, **kwargs):
    """Unified dataset loader interface.

    Args:
        dataset_name: One of 'cifar100', 'caltech101', 'imagenette'

    Returns:
        (train_data, test_data, num_classes, input_shape)
    """
    loaders = {
        'cifar100': load_cifar100,
        'caltech101': load_caltech101,
        'imagenette': load_imagenette,
    }

    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                         f"Available: {list(loaders.keys())}")

    return loaders[dataset_name](**kwargs)
