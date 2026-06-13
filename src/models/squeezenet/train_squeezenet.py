"""
train_squeezenet.py — SqueezeNet Training & INT8 Quantization for Tiny ImageNet

Implements SqueezeNet with Fire modules for lightweight CNN inference,
trained on Tiny ImageNet (Imagenette subset) and quantized to INT8.

Usage:
    python train_squeezenet.py [--epochs 40] [--batch-size 64] [--output-dir models/squeezenet]

Author: Dina
"""

import argparse
import os
import json
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models, callbacks


# ─────────────────────────────────────────────────────────────────────
# Model Architecture: SqueezeNet Fire Modules
# ─────────────────────────────────────────────────────────────────────

def fire_module(x, squeeze_filters, expand_filters, name='fire'):
    """SqueezeNet Fire module.

    Architecture: Squeeze (1×1) → Expand (1×1 + 3×3) → Concat

    Args:
        x: Input tensor
        squeeze_filters: Number of 1×1 squeeze filters
        expand_filters: Number of 1×1 and 3×3 expand filters
        name: Module name prefix

    Returns:
        Concatenated output tensor
    """
    # Squeeze layer: 1×1 convolution to reduce channels
    squeeze = layers.Conv2D(squeeze_filters, 1, padding='same',
                            activation='relu', name=f'{name}_squeeze')(x)

    # Expand layers: parallel 1×1 and 3×3 convolutions
    expand_1x1 = layers.Conv2D(expand_filters, 1, padding='same',
                               activation='relu', name=f'{name}_expand_1x1')(squeeze)
    expand_3x3 = layers.Conv2D(expand_filters, 3, padding='same',
                               activation='relu', name=f'{name}_expand_3x3')(squeeze)

    # Concatenate expand outputs
    return layers.Concatenate(name=f'{name}_concat')([expand_1x1, expand_3x3])


def build_squeezenet(input_shape=(64, 64, 3), num_classes=200):
    """Build SqueezeNet architecture for Tiny ImageNet.

    Modified from original SqueezeNet:
    - Adjusted input size for Tiny ImageNet (64×64)
    - Reduced initial conv filters
    - Added batch normalization for training stability

    Args:
        input_shape: Input image dimensions
        num_classes: Number of output classes

    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=input_shape)

    # Initial convolution
    x = layers.Conv2D(64, 3, strides=2, padding='same',
                      activation='relu', name='conv1')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(3, strides=2, padding='same', name='maxpool1')(x)

    # Fire modules with progressive channel expansion
    x = fire_module(x, 16, 64, name='fire2')
    x = fire_module(x, 16, 64, name='fire3')
    x = layers.MaxPooling2D(3, strides=2, padding='same', name='maxpool3')(x)

    x = fire_module(x, 32, 128, name='fire4')
    x = fire_module(x, 32, 128, name='fire5')
    x = layers.MaxPooling2D(3, strides=2, padding='same', name='maxpool5')(x)

    x = fire_module(x, 48, 192, name='fire6')
    x = fire_module(x, 48, 192, name='fire7')
    x = fire_module(x, 64, 256, name='fire8')
    x = fire_module(x, 64, 256, name='fire9')

    # Dropout for regularization
    x = layers.Dropout(0.5, name='drop9')(x)

    # Classification head
    x = layers.Conv2D(num_classes, 1, padding='same',
                      activation='relu', name='conv10')(x)
    x = layers.GlobalAveragePooling2D(name='avgpool10')(x)
    x = layers.Activation('softmax', name='softmax')(x)

    return models.Model(inputs, x, name='SqueezeNet_TinyImageNet')


# ─────────────────────────────────────────────────────────────────────
# Data Pipeline
# ─────────────────────────────────────────────────────────────────────

def load_tiny_imagenet(input_shape=(64, 64)):
    """Load Imagenette (subset of ImageNet) dataset.

    Uses Imagenette as a proxy for Tiny ImageNet (easier to download).

    Returns:
        (ds_train, ds_test, num_classes)
    """
    (ds_train, ds_test), ds_info = tfds.load(
        'imagenette/320px-v2',
        split=['train', 'validation'],
        shuffle_files=True,
        as_supervised=True,
        with_info=True
    )

    num_classes = ds_info.features['label'].num_classes

    def preprocess(image, label):
        image = tf.image.resize(image, input_shape)
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    ds_train = (ds_train
                .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
                .shuffle(2000)
                .batch(64)
                .prefetch(tf.data.AUTOTUNE))

    ds_test = (ds_test
               .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
               .batch(64)
               .prefetch(tf.data.AUTOTUNE))

    return ds_train, ds_test, num_classes


# ─────────────────────────────────────────────────────────────────────
# INT8 Quantization
# ─────────────────────────────────────────────────────────────────────

def quantize_to_int8(model, representative_ds, output_path):
    """Quantize model to INT8 using post-training quantization."""
    def representative_data_gen():
        for image, _ in representative_ds.unbatch().batch(1).take(200):
            yield [tf.cast(image, tf.float32)]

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
    parser = argparse.ArgumentParser(description='Train SqueezeNet on Tiny ImageNet')
    parser.add_argument('--epochs', type=int, default=40, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--output-dir', type=str, default='models/squeezenet',
                        help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("═══ Loading Tiny ImageNet (Imagenette) ═══")
    ds_train, ds_test, num_classes = load_tiny_imagenet()
    print(f"  Classes: {num_classes}")

    # Build model
    print("\n═══ Building SqueezeNet ═══")
    model = build_squeezenet(input_shape=(64, 64, 3), num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # Callbacks
    cb = [
        callbacks.ReduceLROnPlateau(patience=4, factor=0.5, min_lr=1e-6),
        callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        callbacks.ModelCheckpoint(
            os.path.join(args.output_dir, 'best_model.h5'),
            save_best_only=True, monitor='val_accuracy'
        ),
    ]

    # Train
    print("\n═══ Training ═══")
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
    tflite_path = os.path.join(args.output_dir, 'squeezenet_tinyimagenet_int8.tflite')
    quantize_to_int8(model, ds_train, tflite_path)

    # Save Keras model
    model.save(os.path.join(args.output_dir, 'squeezenet.h5'))

    # Save results
    results = {
        'model': 'SqueezeNet',
        'dataset': 'Tiny ImageNet (Imagenette)',
        'fp32_accuracy': float(fp32_acc),
        'model_size_mb': os.path.getsize(tflite_path) / (1024 * 1024),
        'epochs': len(history.history['loss'])
    }
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {args.output_dir}/results.json")


if __name__ == '__main__':
    main()
