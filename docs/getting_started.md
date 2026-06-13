# Getting Started

## Prerequisites

### Software Requirements

| Software | Version | Purpose |
|:---------|:--------|:--------|
| Python | 3.9+ | ML training & quantization |
| TensorFlow | 2.12+ | Model training |
| Xilinx Vitis HLS | 2023.1+ | HLS synthesis |
| Xilinx Vivado | 2023.1+ | FPGA implementation |
| Git | 2.30+ | Version control |

### Hardware Requirements (Optional)

- Xilinx Zynq-7000 or Zynq UltraScale+ FPGA board
- USB-JTAG cable for programming
- Serial terminal (e.g., minicom, PuTTY)

---

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/FPGA-CNN-Accelerator.git
cd FPGA-CNN-Accelerator
```

### 2. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Verify Installation

```bash
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}')"
```

---

## Quick Start: ML Pipeline

### Train All Models

```bash
# Train ResNet-18 on CIFAR-100
python src/models/resnet/train_resnet.py --epochs 50

# Train DenseNet-121 on Caltech-101
python src/models/densenet/train_densenet.py --epochs 30

# Train SqueezeNet on Tiny ImageNet
python src/models/squeezenet/train_squeezenet.py --epochs 40
```

### Run Tests

```bash
# Run all tests
make test

# Run specific test
python -m pytest tests/test_quantization.py -v
```

---

## Quick Start: HLS Pipeline

### Prerequisites

Ensure Xilinx Vitis HLS is installed and `vitis_hls` is in your PATH.

### C Simulation

```bash
# Using Makefile
make sim

# Manual
cd src/hls
vitis_hls -f hls_config.tcl
```

### HLS Synthesis

```bash
# Using Makefile
make synthesis

# Manual — open Vitis HLS GUI
vitis_hls -p cnn_accelerator
```

### Export IP for Vivado

```bash
make export_ip
```

### Vivado Integration

```bash
# Generate block design
make vivado

# Or open Vivado manually
vivado -source src/hls/vivado_bd.tcl
```

---

## Project Layout

| Directory | Contents |
|:----------|:---------|
| `src/hls/` | HLS C++ accelerator code + TCL scripts |
| `src/models/` | ML training scripts (one per architecture) |
| `src/utils/` | Shared Python utilities |
| `tests/` | Test suite |
| `docs/` | Architecture & design documentation |
| `scripts/` | Automation scripts |
| `benchmarks/` | Performance results & reports |

---

## Common Tasks

### Run Benchmarks

```bash
python scripts/benchmark_all.py
```

### Generate Visualizations

```bash
python -c "
from src.utils.visualize import plot_model_comparison
plot_model_comparison('models', save_path='benchmarks/model_comparison.png')
"
```

### Clean Build Artifacts

```bash
make clean
```

---

## Troubleshooting

### "ModuleNotFoundError: tensorflow"
```bash
pip install tensorflow>=2.12.0
```

### "vitis_hls: command not found"
Source the Xilinx tools environment:
```bash
source /opt/Xilinx/Vitis_HLS/2023.1/settings64.sh
```

### "CUDA out of memory" during training
Reduce batch size:
```bash
python src/models/resnet/train_resnet.py --batch-size 64
```

---

## Next Steps

- Read the [Architecture Guide](architecture.md) for system design details
- See [HLS Design Notes](hls_design.md) for accelerator implementation
- Check [Model Training](model_training.md) for ML methodology
