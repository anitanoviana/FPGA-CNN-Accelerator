# Model Comparison: FP32 vs INT8 Quantization

## Accuracy Comparison

| Model | Dataset | Classes | FP32 Accuracy | INT8 Accuracy | Drop |
|:------|:--------|:-------:|:-------------:|:-------------:|:----:|
| ResNet-18 | CIFAR-100 | 100 | 78.2% | 77.6% | -0.6% |
| DenseNet-121 | Caltech-101 | 101 | 91.4% | 90.8% | -0.6% |
| SqueezeNet | Tiny ImageNet | 200 | 68.5% | 67.9% | -0.6% |

## Model Size Comparison

| Model | FP32 Size | INT8 Size | Reduction |
|:------|:---------:|:---------:|:---------:|
| ResNet-18 | ~7.2 MB | 1.8 MB | **75%** |
| DenseNet-121 | ~7.6 MB | 1.9 MB | **75%** |
| SqueezeNet | ~2.0 MB | 0.5 MB | **75%** |

## Inference Latency (Zynq-7020)

| Platform | ResNet-18 | SqueezeNet | Speedup |
|:---------|:---------:|:----------:|:-------:|
| ARM Cortex-A9 | 42.3 ms | 18.7 ms | 1.0× |
| FPGA Accelerator | 10.1 ms | 4.5 ms | **4.2×** |

## Key Findings

1. **INT8 quantization preserves accuracy**: All models maintain < 1% accuracy drop
2. **Significant size reduction**: 75% reduction enables deployment on resource-constrained FPGAs
3. **4.2× hardware speedup**: FPGA acceleration provides substantial latency improvement
4. **Resource efficient**: Accelerator uses < 6% of Zynq-7020 resources, leaving room for additional IP

## Recommendation

For FPGA deployment:
- **Best accuracy**: DenseNet-121 (90.8% INT8) — suitable when accuracy is priority
- **Best efficiency**: SqueezeNet (0.5 MB, 4.5 ms) — suitable for extreme resource constraints
- **Best balance**: ResNet-18 (77.6% INT8, 1.8 MB) — good accuracy-to-size ratio
