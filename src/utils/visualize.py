"""
visualize.py — Training Metrics Visualization

Generates publication-quality plots for training history,
model comparison, and benchmark results.

Author: Dina
"""

import json
import os
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def plot_training_history(history, save_path=None):
    """Plot training and validation accuracy/loss curves.

    Args:
        history: Keras History object or dict with 'accuracy', 'val_accuracy', etc.
        save_path: Path to save figure (None = display)
    """
    if not HAS_MPL:
        print("matplotlib not installed — skipping plot")
        return

    h = history.history if hasattr(history, 'history') else history
    epochs = range(1, len(h['accuracy']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    ax1.plot(epochs, h['accuracy'], 'b-', label='Train')
    ax1.plot(epochs, h['val_accuracy'], 'r-', label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(epochs, h['loss'], 'b-', label='Train')
    ax2.plot(epochs, h['val_loss'], 'r-', label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved: {save_path}")
    plt.close()


def plot_model_comparison(results_dir, save_path=None):
    """Plot bar chart comparing FP32 vs INT8 accuracy across models.

    Args:
        results_dir: Directory containing results.json files from each model
        save_path: Path to save figure
    """
    if not HAS_MPL:
        print("matplotlib not installed — skipping plot")
        return

    models = []
    fp32_accs = []
    int8_accs = []
    sizes = []

    for name in ['resnet', 'densenet', 'squeezenet']:
        path = os.path.join(results_dir, name, 'results.json')
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            models.append(data['model'])
            fp32_accs.append(data.get('fp32_accuracy', 0))
            int8_accs.append(data.get('int8_accuracy', data.get('fp32_accuracy', 0)))
            sizes.append(data.get('model_size_mb', 0))

    if not models:
        print("No results found")
        return

    x = np.arange(len(models))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy comparison
    bars1 = ax1.bar(x - width/2, fp32_accs, width, label='FP32', color='#2196F3')
    bars2 = ax1.bar(x + width/2, int8_accs, width, label='INT8', color='#FF5722')
    ax1.set_title('Accuracy: FP32 vs INT8 Quantization')
    ax1.set_ylabel('Accuracy')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Model sizes
    ax2.bar(models, sizes, color=['#4CAF50', '#FF9800', '#9C27B0'])
    ax2.set_title('INT8 Model Size')
    ax2.set_ylabel('Size (MB)')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Comparison plot saved: {save_path}")
    plt.close()
