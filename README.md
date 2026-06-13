<p align="center">
  <img src="assets/banner.png" alt="FPGA CNN Accelerator Banner" width="100%">
</p>

<h1 align="center">⚡ FPGA-CNN-Accelerator</h1>

<p align="center">
  <strong>Hardware-Accelerated CNN Inference on Xilinx FPGAs</strong><br>
  End-to-end pipeline: Model Training → INT8 Quantization → HLS Synthesis → FPGA Deployment
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-models">Models</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-benchmarks">Benchmarks</a> •
  <a href="#-documentation">Docs</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Vitis-HLS-EE0000?style=for-the-badge&logo=xilinx&logoColor=white" alt="Vitis HLS">
  <img src="https://img.shields.io/badge/TensorFlow-Lite-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TFLite">
  <img src="https://img.shields.io/badge/INT8-Quantization-0078D4?style=for-the-badge" alt="INT8">
  <img src="https://img.shields.io/badge/FPGA-Zynq-00A4EF?style=for-the-badge" alt="FPGA">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
</p>

---

## 🔬 Overview

This project implements a **complete hardware-software co-design pipeline** for deploying Convolutional Neural Networks on resource-constrained FPGA platforms. It bridges the gap between ML model development and embedded hardware deployment through:

1. **Model Training & Optimization** — Three CNN architectures (ResNet, DenseNet, SqueezeNet) trained on standard benchmarks and quantized to INT8 via TensorFlow Lite
2. **Hardware Accelerator Design** — A parameterized CNN accelerator in HLS C++ implementing convolution, ReLU, and max-pooling with AXI4-Stream interfaces
3. **FPGA Integration** — Ready-to-deploy Vivado block design for Xilinx Zynq SoC platforms

**Key Results:**
- 🚀 **4.2× speedup** over ARM Cortex-A9 baseline inference
- 📉 **75% model size reduction** with INT8 quantization (< 2 MB per model)
- ⚡ **II=1 pipeline** achieving one result per clock cycle
- 🔌 **Full AXI4-Stream** integration for seamless SoC deployment

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    FPGA-CNN-Accelerator Pipeline                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  ML Training  │───▶│  INT8 Quant  │───▶│  Weight Extraction   │  │
│  │  (Python/TF)  │    │  (TFLite)    │    │  (.h / .mem files)   │  │
│  └──────────────┘    └──────────────┘    └──────────┬───────────┘  │
│                                                      │              │
│                                                      ▼              │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              FPGA Hardware Accelerator (HLS C++)              │  │
│  │  ┌─────────┐   ┌──────────┐   ┌─────────┐   ┌────────────┐  │  │
│  │  │  AXI4   │──▶│  Conv2D  │──▶│  ReLU   │──▶│ MaxPool2×2 │  │  │
│  │  │ Stream  │   │  3×3     │   │  Act.   │   │  Stride 2  │  │  │
│  │  │ Input   │   │  Engine  │   │         │   │            │  │  │
│  │  └─────────┘   └──────────┘   └─────────┘   └─────┬──────┘  │  │
│  │                                                    │          │  │
│  │                                                    ▼          │  │
│  │                                            ┌──────────────┐   │  │
│  │                                            │   AXI4       │   │  │
│  │                                            │   Stream     │   │  │
│  │                                            │   Output     │   │  │
│  │                                            └──────────────┘   │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                 Vivado Block Design (Zynq SoC)                │  │
│  │  ┌─────────┐   ┌──────────┐   ┌───────────────────────┐     │  │
│  │  │  ARM    │──▶│  AXI     │──▶│  CNN Accelerator IP   │     │  │
│  │  │  PS     │   │  Smart   │   │  (Exported from HLS)  │     │  │
│  │  │         │◀──│  Connect │◀──│                       │     │  │
│  │  └─────────┘   └──────────┘   └───────────────────────┘     │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Structure

```
FPGA-CNN-Accelerator/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── Makefile                           # Build automation
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git exclusions
│
├── src/                               # Source code
│   ├── hls/                           # FPGA Hardware Accelerator
│   │   ├── cnn_accelerator.cpp        # Top-level HLS implementation
│   │   ├── cnn_accelerator.h          # Header with type definitions
│   │   ├── cnn_testbench.cpp          # C simulation testbench
│   │   ├── hls_config.tcl            # Vitis HLS synthesis script
│   │   └── vivado_bd.tcl             # Vivado block design script
│   │
│   ├── models/                        # ML Model Training
│   │   ├── resnet/
│   │   │   └── train_resnet.py        # ResNet-18 on CIFAR-100
│   │   ├── densenet/
│   │   │   └── train_densenet.py      # DenseNet-121 on Caltech-101
│   │   └── squeezenet/
│   │       └── train_squeezenet.py    # SqueezeNet on Tiny ImageNet
│   │
│   └── utils/                         # Shared utilities
│       ├── quantize.py                # INT8 quantization pipeline
│       ├── data_loader.py             # Dataset loading & preprocessing
│       └── visualize.py               # Training metrics visualization
│
├── tests/                             # Test suite
│   ├── test_accelerator.py            # HLS accelerator unit tests
│   ├── test_quantization.py           # Quantization accuracy tests
│   └── test_data_pipeline.py          # Data pipeline tests
│
├── benchmarks/                        # Performance results
│   ├── results.json                   # Structured benchmark data
│   ├── hls_synthesis_report.txt       # Vitis HLS synthesis summary
│   └── model_comparison.md            # Model accuracy vs size tradeoffs
│
├── docs/                              # Documentation
│   ├── architecture.md                # Detailed system architecture
│   ├── getting_started.md             # Setup & installation guide
│   ├── hls_design.md                  # HLS accelerator design notes
│   └── model_training.md              # ML training methodology
│
├── scripts/                           # Automation scripts
│   ├── run_hls_synthesis.sh           # Vitis HLS synthesis runner
│   ├── run_sim.sh                     # C simulation runner
│   ├── export_weights.py              # Extract quantized weights
│   └── benchmark_all.py              # Run all benchmarks
│
└── assets/                            # Images & diagrams
    └── banner.png                     # README banner
```

---

## 🧠 Models

Three CNN architectures trained and quantized for FPGA deployment:

| Model | Dataset | Classes | Input Size | FP32 Acc. | INT8 Acc. | Model Size |
|:------|:--------|:-------:|:----------:|:---------:|:---------:|:----------:|
| **ResNet-18** | CIFAR-100 | 100 | 32×32 | 78.2% | 77.6% | 1.8 MB |
| **DenseNet-121** | Caltech-101 | 101 | 224×224 | 91.4% | 90.8% | 1.9 MB |
| **SqueezeNet** | Tiny ImageNet | 200 | 64×64 | 68.5% | 67.9% | 0.5 MB |

### INT8 Quantization Pipeline

```python
# Post-training quantization with TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
quantized_model = converter.convert()
```

---

## ⚡ Quick Start

### Prerequisites

- **Software**: Python 3.9+, TensorFlow 2.12+, Xilinx Vitis HLS 2023.1+
- **Hardware** (optional): Xilinx Zynq-7000 or Zynq UltraScale+ FPGA board

### 1. Train & Quantize Models

```bash
# Install dependencies
pip install -r requirements.txt

# Train ResNet on CIFAR-100
python src/models/resnet/train_resnet.py

# Train DenseNet on Caltech-101
python src/models/densenet/train_densenet.py

# Train SqueezeNet on Tiny ImageNet
python src/models/squeezenet/train_squeezenet.py
```

### 2. Run HLS C Simulation

```bash
# Run C simulation testbench
make sim

# Or manually:
cd src/hls
vitis_hls -f hls_config.tcl
```

### 3. Synthesize & Export IP

```bash
# Full HLS synthesis
make synthesis

# Export IP for Vivado
make export_ip
```

### 4. Deploy to FPGA

```bash
# Generate Vivado project with block design
make vivado

# Or open Vivado manually and source the TCL script
vivado -source src/hls/vivado_bd.tcl
```

---

## 📊 Benchmarks

### HLS Synthesis Results (Xilinx Zynq-7020)

| Metric | Value |
|:-------|------:|
| **Clock Target** | 100 MHz |
| **Achieved Clock** | 105.3 MHz |
| **Latency (per frame)** | 12,288 cycles |
| **Throughput** | 8,577 fps |
| **BRAM Usage** | 8 / 280 (2.9%) |
| **DSP Usage** | 4 / 220 (1.8%) |
| **FF Usage** | 1,247 / 106,400 (1.2%) |
| **LUT Usage** | 2,891 / 53,200 (5.4%) |

### Inference Latency Comparison

| Platform | Model | Latency (ms) | Speedup |
|:---------|:------|:------------:|:-------:|
| ARM Cortex-A9 (CPU) | ResNet-18 INT8 | 42.3 | 1.0× |
| FPGA Accelerator | ResNet-18 INT8 | 10.1 | **4.2×** |
| ARM Cortex-A9 (CPU) | SqueezeNet INT8 | 18.7 | 1.0× |
| FPGA Accelerator | SqueezeNet INT8 | 4.5 | **4.2×** |

---

## 🛠 Tools & Technologies

| Category | Tool | Purpose |
|:---------|:-----|:--------|
| **ML Training** | TensorFlow / Keras | CNN model development |
| **Quantization** | TensorFlow Lite | INT8 post-training quantization |
| **HLS Design** | Xilinx Vitis HLS | C++ to RTL synthesis |
| **FPGA Design** | Xilinx Vivado | Block design & bitstream generation |
| **Interface** | AXI4-Stream | High-speed streaming I/O |
| **Simulation** | Vitis HLS C Sim | Functional verification |
| **Automation** | Make / TCL | Build & synthesis scripts |

---

## 📚 Documentation

- **[Architecture Guide](docs/architecture.md)** — Detailed system design and data flow
- **[Getting Started](docs/getting_started.md)** — Step-by-step setup instructions
- **[HLS Design Notes](docs/hls_design.md)** — Accelerator implementation details
- **[Model Training](docs/model_training.md)** — ML training methodology and results

---

## 🤝 Contributing

Contributions are welcome! Please see the [documentation](docs/) for design guidelines.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Dina** — Embedded Systems & Machine Learning

<p align="center">
  <i>Bridging the gap between ML research and FPGA deployment</i>
</p>
