# Architecture Guide

## System Overview

The FPGA-CNN-Accelerator implements a complete hardware-software co-design pipeline for CNN inference on embedded FPGA platforms. The system consists of three major subsystems:

```
┌─────────────────────────────────────────────────────────────────┐
│                    Software Pipeline (Python/TF)                 │
│                                                                 │
│  Training ──▶ Quantization ──▶ Weight Export ──▶ Bitstream Gen  │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                    Hardware Pipeline (HLS C++)                   │
│                                                                 │
│  AXI In ──▶ Conv2D+ReLU ──▶ MaxPool ──▶ AXI Out                │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                    SoC Integration (Vivado)                      │
│                                                                 │
│  ARM PS ◄──► AXI SmartConnect ◄──► CNN Accelerator IP           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### Software Path

1. **Model Training**: CNN architectures (ResNet, DenseNet, SqueezeNet) are trained on standard image classification benchmarks using TensorFlow/Keras
2. **INT8 Quantization**: Post-training quantization via TensorFlow Lite reduces model size by ~75% with minimal accuracy loss (< 1%)
3. **Weight Extraction**: Quantized weights are exported as header files or memory initialization files for HLS
4. **Bitstream Generation**: Vitis HLS synthesizes the accelerator to RTL, Vivado generates the bitstream

### Hardware Path

1. **Input Loading**: 32×32 image tensor is streamed into the accelerator via AXI4-Stream (1024 × 32-bit transfers)
2. **Filter Loading**: 3×3 convolution kernel is streamed in (9 × 32-bit transfers)
3. **Convolution + ReLU**: 2D convolution computes output feature map, ReLU clamps negative values to zero
4. **Max Pooling**: 2×2 max pooling with stride 2 reduces spatial dimensions by half
5. **Output Streaming**: Result tensor (8×8 = 64 values) is streamed out via AXI4-Stream

---

## HLS Accelerator Architecture

### Pipeline Stages

The accelerator implements a linear pipeline with four stages:

| Stage | Operation | Input | Output | Latency |
|:------|:----------|:------|:-------|:--------|
| 0 | Load Input | AXI4-Stream | 32×32 buffer | 1,024 cycles |
| 1 | Conv + ReLU | 32×32 input + 3×3 filter | 16×16 output | 256 cycles |
| 2 | MaxPool | 16×16 input | 8×8 output | 64 cycles |
| 3 | Stream Output | 8×8 buffer | AXI4-Stream | 64 cycles |
| **Total** | | | | **1,408 cycles** |

### Parallelism Strategy

- **Array Partitioning**: All internal buffers use `#pragma HLS ARRAY_PARTITION complete` for single-cycle parallel access
- **Pipeline II=1**: Each compute loop achieves Initiation Interval of 1, producing one result per clock cycle
- **No Data Hazards**: Sequential pipeline stages eliminate read-after-write dependencies

### Memory Architecture

```
┌──────────────────────────────────────────────┐
│              FPGA Block RAM (BRAM)            │
│                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │  Input   │  │  Filter  │  │  Conv    │   │
│  │  Buffer  │  │  Buffer  │  │  Output  │   │
│  │  4 KB    │  │  36 B    │  │  1 KB    │   │
│  └──────────┘  └──────────┘  └──────────┘   │
│                                              │
│  ┌──────────┐                                │
│  │  Pool    │                                │
│  │  Output  │                                │
│  │  256 B   │                                │
│  └──────────┘                                │
└──────────────────────────────────────────────┘
```

### AXI4-Stream Interface

The accelerator uses AXI4-Stream for data transfer, which provides:
- **Backpressure**: `TREADY`/`TVALID` handshaking prevents data loss
- **Packet Framing**: `TLAST` signals frame boundaries
- **Byte Enable**: `TKEEP`/`TSTRB` for partial-word transfers
- **Sideband**: `TUSER`/`TDEST`/`TID` for routing and metadata

---

## SoC Integration

### Zynq Block Design

```
┌─────────────────────────────────────────────────────────────┐
│                    Zynq-7000 SoC                             │
│                                                             │
│  ┌─────────────┐     ┌──────────────┐     ┌─────────────┐  │
│  │   ARM       │     │    AXI       │     │   CNN       │  │
│  │   Cortex-A9 │◄───►│   SmartConnect│◄───►│ Accelerator │  │
│  │   (PS)      │ GP0 │              │     │   IP        │  │
│  └──────┬──────┘     └──────────────┘     └─────────────┘  │
│         │                                                   │
│         │ HP0                                               │
│         ▼                                                   │
│  ┌──────────────┐                                          │
│  │    DDR3      │                                          │
│  │    Memory    │                                          │
│  └──────────────┘                                          │
└─────────────────────────────────────────────────────────────┘
```

### Memory-Mapped Control

The accelerator is exposed to the ARM processor via AXI4-Lite memory-mapped interface:
- **Base Address**: Assigned by Vivado during block design
- **Control Register**: Start/done signals for synchronous operation
- **Status Register**: Busy flag, error codes

---

## Quantization Analysis

### INT8 Quantization Impact

| Metric | FP32 | INT8 | Change |
|:-------|:-----|:-----|:-------|
| Model Size | ~8 MB | ~2 MB | **-75%** |
| Inference Latency | 42.3 ms | 10.1 ms | **-76%** |
| Accuracy (ResNet) | 78.2% | 77.6% | -0.6% |
| Memory Bandwidth | 32 bits | 8 bits | **-75%** |

### Quantization Error Analysis

The primary source of accuracy loss is weight quantization noise. Mitigation strategies:
1. **Calibration Dataset**: Use 200+ representative samples for optimal scale factors
2. **Per-Channel Quantization**: Different scale factors per output channel
3. **Mixed Precision**: Keep sensitive layers in FP32 (not implemented in this project)

---

## Future Extensions

- [ ] Multi-layer support (stack multiple conv+pool stages)
- [ ] Batch processing for higher throughput
- [ ] Weight streaming from DDR for larger models
- [ ] DMA integration for zero-copy data transfer
- [ ] Support for depthwise separable convolutions (MobileNet)
