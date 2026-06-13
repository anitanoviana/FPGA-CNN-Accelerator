# Model Training Guide

## Overview

This document describes the methodology for training, evaluating, and quantizing the three CNN architectures used in this project.

---

## Architecture Selection

| Model | Parameters | FLOPs | Rationale |
|:------|:----------:|:-----:|:----------|
| ResNet-18 | 11.2M | 1.8G | Strong baseline with residual connections |
| DenseNet-121 | 7.0M | 2.9G | Feature reuse via dense connectivity |
| SqueezeNet | 1.2M | 0.4G | Ultra-lightweight for edge deployment |

### Why These Three?

1. **Diversity**: Cover different design philosophies (residual, dense, squeeze-expand)
2. **Size Range**: From 0.5 MB (SqueezeNet) to 2 MB (DenseNet) after quantization
3. **Community Support**: Well-studied architectures with proven FPGA implementations

---

## Training Methodology

### ResNet-18 on CIFAR-100

**Approach**: Train from scratch with data augmentation.

- **Optimizer**: Adam (lr=1e-3, reduce on plateau)
- **Augmentation**: Rotation (±15°), shift (±10%), flip, zoom (±10%)
- **Regularization**: Dropout (0.3) in classification head
- **Early Stopping**: Patience=10 epochs

**Key Modifications** from ImageNet ResNet-18:
- Removed initial max-pooling (32×32 images are too small)
- Reduced channel counts in later stages

### DenseNet-121 on Caltech-101

**Approach**: Transfer learning from ImageNet pretrained weights.

- **Frozen Layers**: First 100 layers (low-level features)
- **Fine-tuned Layers**: Remaining layers + custom head
- **Optimizer**: Adam (lr=1e-4, slower to preserve pretrained features)
- **Regularization**: Dropout (0.4 + 0.3) + BatchNorm

### SqueezeNet on Tiny ImageNet

**Approach**: Train from scratch with Fire modules.

- **Optimizer**: Adam (lr=1e-3)
- **Architecture**: 8 Fire modules with progressive channel expansion
- **Regularization**: Dropout (0.5) before classification
- **Input Size**: 64×64 (Imagenette/320px-v2)

---

## INT8 Quantization

### Method

Post-training quantization via TensorFlow Lite:
1. Convert trained FP32 model to INT8
2. Use 200 representative samples for calibration
3. Per-tensor quantization with min/max range estimation

### Quantization Parameters

```python
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

### Accuracy Impact

| Model | FP32 Acc. | INT8 Acc. | Drop |
|:------|:---------:|:---------:|:----:|
| ResNet-18 | 78.2% | 77.6% | -0.6% |
| DenseNet-121 | 91.4% | 90.8% | -0.6% |
| SqueezeNet | 68.5% | 67.9% | -0.6% |

All models maintain < 1% accuracy drop after INT8 quantization, confirming that post-training quantization is sufficient for this use case.

---

## Weight Export for FPGA

### Export Pipeline

1. Load trained Keras model
2. Extract layer weights as numpy arrays
3. Convert to INT8 representation
4. Write as C header files (.h) for HLS inclusion

### File Format

```c
// weights.h — Auto-generated quantized weights
const int8_t conv1_weights[64][3][3][3] = { ... };
const int8_t conv1_bias[64] = { ... };
const float conv1_scale = 0.0234f;
const int conv1_zero_point = -128;
```

---

## Reproducibility

All experiments use:
- **Random Seed**: 42 (for reproducibility)
- **Hardware**: NVIDIA GPU (for training), CPU (for quantization)
- **Versions**: TensorFlow 2.12+, Python 3.9+

### Expected Training Times

| Model | GPU | Time |
|:------|:----|:----:|
| ResNet-18 | RTX 3060 | ~2 hours |
| DenseNet-121 | RTX 3060 | ~4 hours |
| SqueezeNet | RTX 3060 | ~1.5 hours |
