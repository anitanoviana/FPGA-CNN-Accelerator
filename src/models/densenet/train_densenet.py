"""
train_densenet.py — DenseNet-121 Training & INT8 Quantization for Caltech-101

Uses transfer learning from ImageNet-pretrained DenseNet-121, fine-tunes on
Caltech-101, and quantizes to INT8 for FPGA deployment.

Usage:
    python train_densenet.py [--epochs 30] [--batch-size 32] [--output-dir models/densenet]

Author: Dina
"""

import argparse
import os
import json
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input


# ─────────────────────────────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────────────────────────────

def build_densenet_transfer(input_shape=(224, 224, 3), num_classes=101):
    """Build DenseNet-121 with transfer learning.

    Uses ImageNet-pretrained backbone with custom classification head.

    Args:
        input_shape: Input image dimensions
        num_classes: Number of output classes

    Returns:
        Compiled Keras model
    """
    # Load pretrained backbone
    base_model = DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Freeze early layers, fine-tune later layers
    for layer in base_model.layers[:100]:
        layer.trainable = False
    for layer in base_model.layers[100:]:
        layer.trainable = True

    # Custom classification head
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation='relu',
                     kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs=base_model.input, outputs=x,
                        name='DenseNet121_Caltech101')


# ─────────────────────────────────────────────────────────────────────
# Data Pipeline
# ─────────────────────────────────────────────────────────────────────

def load_caltech101(input_shape=(224, 224)):
    """Load and preprocess Caltech-101 dataset.

    Returns:
        (x_train, y_train, x_test, y_test) — preprocessed for DenseNet
    """
    # Load from TensorFlow Datasets
    (ds_train, ds_test), ds_info = tfds.load(
        'caltech101',
        split=['train[:80%]', 'train[80%:]'],
        shuffle_files=True,
        as_supervised=False,
        with_info=True
    )

    num_classes = ds_info.features['label'].num_classes

    def preprocess(sample):
        image = tf.image.resize(sample['image'], input_shape)
        image = tf.cast(image, tf.float32)
        image = preprocess_input(image)  # DenseNet-specific preprocessing
        label = sample['label']
        return image, label

    # Process datasets
    ds_train = ds_train.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds_train = ds_train.shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)

    ds_test = ds_test.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds_test = ds_test.batch(32).prefetch(tf.data.AUTOTUNE)

    return ds_train, ds_test, num_classes


# ─────────────────────────────────────────────────────────────────────
# INT8 Quantization
# ─────────────────────────────────────────────────────────────────────

def quantize_to_int8(model, representative_ds, output_path):
    """Quantize model to INT8 using post-training quantization."""
    def representative_data_gen():
        for image, _ in representative_ds.take(200):
            yield [image]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    quantized_model = converter.convert()

    with open(output_path, 'wb') as f:
        f.write(quantized_model)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  INT8 model saved: {output_path} ({size_mb:.2f} MB)")
    return output_path


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Train DenseNet-121 on Caltech-101')
    parser.add_argument('--epochs', type=int, default=30, help='Fine-tuning epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--output-dir', type=str, default='models/densenet',
                        help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("═══ Loading Caltech-101 ═══")
    ds_train, ds_test, num_classes = load_caltech101()
    print(f"  Classes: {num_classes}")

    # Build model
    print("\n═══ Building DenseNet-121 (Transfer Learning) ═══")
    model = build_densenet_transfer(num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    cb = [
        callbacks.ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-7),
        callbacks.EarlyStopping(patience=7, restore_best_weights=True),
        callbacks.ModelCheckpoint(
            os.path.join(args.output_dir, 'best_model.h5'),
            save_best_only=True, monitor='val_accuracy'
        ),
    ]

    # Train
    print("\n═══ Fine-tuning ═══")
    history = model.fit(
        ds_train,
        epochs=args.epochs,
        validation_data=ds_test,
        callbacks=cb,
        verbose=1
    )

    # Evaluate
    fp32_results = model.evaluate(ds_test, verbose=0)
    fp32_acc = fp32_results[1] if isinstance(fp32_results, list) else fp32_results
    print(f"\n  FP32 Accuracy: {fp32_acc:.4f}")

    # Quantize
    print("\n═══ INT8 Quantization ═══")
    tflite_path = os.path.join(args.output_dir, 'densenet121_caltech101_int8.tflite')
    quantize_to_int8(model, ds_train, tflite_path)

    # Save results
    results = {
        'model': 'DenseNet-121',
        'dataset': 'Caltech-101',
        'fp32_accuracy': float(fp32_acc),
        'model_size_mb': os.path.getsize(tflite_path) / (1024 * 1024),
        'epochs': len(history.history['loss'])
    }
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {args.output_dir}/results.json")


if __name__ == '__main__':
    main()
