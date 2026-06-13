# FPGA-CNN-Accelerator Makefile
# Automates ML training, HLS synthesis, and testing workflows

.PHONY: help test sim synthesis export_ip vivado clean train-all benchmark

# ─────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────

PYTHON      ?= python3
VITIS_HLS   ?= vitis_hls
VIVADO      ?= vivado
HLS_SRC     := src/hls
HLS_CONFIG  := $(HLS_SRC)/hls_config.tcl

# ─────────────────────────────────────────────────────────────────────
# Help
# ─────────────────────────────────────────────────────────────────────

help: ## Show this help message
	@echo "FPGA-CNN-Accelerator — Available Targets"
	@echo "════════════════════════════════════════════"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ─────────────────────────────────────────────────────────────────────
# ML Pipeline
# ─────────────────────────────────────────────────────────────────────

train-resnet: ## Train ResNet-18 on CIFAR-100
	$(PYTHON) src/models/resnet/train_resnet.py

train-densenet: ## Train DenseNet-121 on Caltech-101
	$(PYTHON) src/models/densenet/train_densenet.py

train-squeezenet: ## Train SqueezeNet on Tiny ImageNet
	$(PYTHON) src/models/squeezenet/train_squeezenet.py

train-all: train-resnet train-densenet train-squeezenet ## Train all models

# ─────────────────────────────────────────────────────────────────────
# HLS Pipeline
# ─────────────────────────────────────────────────────────────────────

sim: ## Run HLS C Simulation
	cd $(HLS_SRC) && $(VITIS_HLS) -f hls_config.tcl

synthesis: ## Run HLS C Synthesis
	cd $(HLS_SRC) && $(VITIS_HLS) -f hls_config.tcl

export_ip: synthesis ## Export HLS IP for Vivado
	@echo "IP exported to $(HLS_SRC)/cnn_accelerator/solution1/impl/ip/"

vivado: ## Generate Vivado block design
	$(VIVADO) -source $(HLS_SRC)/vivado_bd.tcl

# ─────────────────────────────────────────────────────────────────────
# Testing
# ─────────────────────────────────────────────────────────────────────

test: ## Run all tests
	$(PYTHON) -m pytest tests/ -v

test-quantization: ## Run quantization tests
	$(PYTHON) -m pytest tests/test_quantization.py -v

test-pipeline: ## Run data pipeline tests
	$(PYTHON) -m pytest tests/test_data_pipeline.py -v

# ─────────────────────────────────────────────────────────────────────
# Benchmarks
# ─────────────────────────────────────────────────────────────────────

benchmark: ## Run all benchmarks
	$(PYTHON) scripts/benchmark_all.py

# ─────────────────────────────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────────────────────────────

clean: ## Clean build artifacts
	rm -rf $(HLS_SRC)/cnn_accelerator/
	rm -rf $(HLS_SRC)/*.log $(HLS_SRC)/*.jou
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Clean complete."
