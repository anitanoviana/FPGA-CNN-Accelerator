"""
train_resnet.py — ResNet-18 Training & INT8 Quantization for CIFAR-100

Trains a custom ResNet-18 from scratch on CIFAR-100 with data augmentation,
then quantizes to INT8 via TensorFlow Lite for FPGA deployment.

Usage:
    python train_resnet.py [--epochs 50] [--batch-size 128] [--output-dir models/resnet]

Author: Dina
"""

import argparse
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.datasets import cifar100
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical


# ─────────────────────────────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────────────────────────────

def residual_block(x, filters, downsample=False):
    """Residual block with optional downsampling.

    Args:
        x: Input tensor
        filters: Number of output filters
        downsample: If True, use stride 2 to halve spatial dimensions

    Returns:
        Output tensor with residual connection
    """
    stride = 2 if downsample else 1
    identity = x

    # Main path: Conv → BN → ReLU → Conv → BN
    out = layers.Conv2D(filters, 3, strides=stride, padding='same',
                        kernel_initializer='he_normal')(x)
    out = layers.BatchNormalization()(out)
    out = layers.ReLU()(out)

    out = layers.Conv2D(filters, 3, strides=1, padding='same',
                        kernel_initializer='he_normal')(out)
    out = layers.BatchNormalization()(out)

    # Shortcut path: match dimensions if needed
    if downsample or identity.shape[-1] != filters:
        identity = layers.Conv2D(filters, 1, strides=stride, padding='same')(identity)
        identity = layers.BatchNormalization()(identity)

    # Residual connection + ReLU
    out = layers.Add()([out, identity])
    out = layers.ReLU()(out)
    return out


def build_resnet18(input_shape=(32, 32, 3), num_classes=100):
    """Build ResNet-18 architecture adapted for CIFAR-100.

    Modified from ImageNet ResNet-18:
    - Removed initial max-pool (CIFAR images are small)
    - Reduced channel counts for efficiency
    - Added dropout for regularization

    Args:
        input_shape: Input image dimensions
        num_classes: Number of output classes

    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=input_shape)

    # Initial convolution (no max-pool for small images)
    x = layers.Conv2D(64, 3, strides=1, padding='same',
                      kernel_initializer='he_normal')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # ResNet stages
    x = residual_block(x, 64)
    x = residual_block(x, 64)

    x = residual_block(x, 128, downsample=True)
    x = residual_block(x, 128)

    x = residual_block(x, 256, downsample=True)
    x = residual_block(x, 256)

    x = residual_block(x, 512, downsample=True)
    x = residual_block(x, 512)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs, x, name='ResNet18_CIFAR100')


# ─────────────────────────────────────────────────────────────────────
# Data Pipeline
# ─────────────────────────────────────────────────────────────────────

def load_cifar100():
    """Load and preprocess CIFAR-100 dataset.

    Returns:
        (x_train, y_train, x_test, y_test) — normalized to [0, 1]
    """
    (x_train, y_train), (x_test, y_test) = cifar100.load_data()

    # Normalize to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # One-hot encode labels
    y_train = to_categorical(y_train, 100)
    y_test = to_categorical(y_test, 100)

    return x_train, y_train, x_test, y_test


def create_augmenter():
    """Create data augmenter for training.

    Returns:
        ImageDataGenerator with standard augmentation
    """
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )


# ─────────────────────────────────────────────────────────────────────
# INT8 Quantization
# ─────────────────────────────────────────────────────────────────────

def quantize_to_int8(model, x_representative, output_path):
    """Quantize model to INT8 using post-training quantization.

    Args:
        model: Trained Keras model
        x_representative: Representative dataset for calibration (100-500 samples)
        output_path: Path to save .tflite file

    Returns:
        Path to quantized model
    """
    def representative_data_gen():
        for i in range(min(200, len(x_representative))):
            yield [x_representative[i:i+1]]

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
    parser = argparse.ArgumentParser(description='Train ResNet-18 on CIFAR-100')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--output-dir', type=str, default='models/resnet',
                        help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("═══ Loading CIFAR-100 ═══")
    x_train, y_train, x_test, y_test = load_cifar100()
    print(f"  Train: {x_train.shape}, Test: {x_test.shape}")

    # Build model
    print("\n═══ Building ResNet-18 ═══")
    model = build_resnet18(input_shape=(32, 32, 3), num_classes=100)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # Callbacks
    cb = [
        callbacks.ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6),
        callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        callbacks.ModelCheckpoint(
            os.path.join(args.output_dir, 'best_model.h5'),
            save_best_only=True, monitor='val_accuracy'
        ),
    ]

    # Train
    print("\n═══ Training ═══")
    augmenter = create_augmenter()
    history = model.fit(
        augmenter.flow(x_train, y_train, batch_size=args.batch_size),
        epochs=args.epochs,
        validation_data=(x_test, y_test),
        callbacks=cb,
        verbose=1
    )

    # Evaluate
    fp32_loss, fp32_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n  FP32 Accuracy: {fp32_acc:.4f}")

    # Quantize
    print("\n═══ INT8 Quantization ═══")
    tflite_path = os.path.join(args.output_dir, 'resnet18_cifar100_int8.tflite')
    quantize_to_int8(model, x_train[:500], tflite_path)

    # Evaluate INT8 model
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    correct = 0
    for i in range(len(x_test)):
        input_data = x_test[i:i+1].astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        pred = interpreter.get_tensor(output_details[0]['index'])
        if np.argmax(pred) == np.argmax(y_test[i]):
            correct += 1

    int8_acc = correct / len(x_test)
    print(f"  INT8 Accuracy: {int8_acc:.4f}")

    # Save training history
    results = {
        'model': 'ResNet-18',
        'dataset': 'CIFAR-100',
        'fp32_accuracy': float(fp32_acc),
        'int8_accuracy': float(int8_acc),
        'accuracy_drop': float(fp32_acc - int8_acc),
        'epochs': len(history.history['loss']),
        'model_size_mb': os.path.getsize(tflite_path) / (1024 * 1024)
    }
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {args.output_dir}/results.json")


if __name__ == '__main__':
    main()
