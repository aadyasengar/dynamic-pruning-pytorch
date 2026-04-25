# Dynamic Weight Pruning with Learnable Gating in PyTorch

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A professional implementation of **Self-Pruning Neural Networks** for CIFAR-10 classification. This project uses learnable gating mechanisms and L1 regularization to dynamically remove redundant connections during training, optimizing for both accuracy and model sparsity.

---

## 🚀 Overview

This repository demonstrates **Dynamic Weight Pruning**, where a network learns which weights are essential for the task and "turns off" the rest. Unlike post-training pruning, this method integrates pruning into the optimization loop, allowing the model to adapt its architecture in real-time.

### Key Features
- **Custom Pruning Layers**: Implementation of `PrunableLinear` with learnable gate scores.
- **End-to-End Pipeline**: Full training, validation, and visualization suite for CIFAR-10.
- **Sparsity Analysis**: Automated generation of histograms and trend plots.
- **Comparative Experiments**: Pre-configured experiments ranging from baseline (no pruning) to aggressive sparsity.

---

## 🧠 Core Mechanism

### 1. The PrunableLinear Layer
Each linear layer is wrapped with a gating tensor $S_{gate}$ of the same shape as the weights. The active weight used in the forward pass is:
$$ W_{active} = W \odot \sigma(S_{gate}) $$
Where $\sigma$ is the sigmoid function. This makes the "existence" of a connection a differentiable parameter.

### 2. Regularized Loss Function
To force the network to prune, we penalize the magnitude of the gates using an L1 penalty:
$$ \text{Total Loss} = \mathcal{L}_{CrossEntropy} + \lambda \sum_{i,j} |\sigma(S_{gate, ij})| $$
- **$\lambda = 0$**: Standard Dense Network.
- **Low $\lambda$**: Removes noise and redundant paths (often improves generalization).
- **High $\lambda$**: Forces extreme sparsity for compressed model deployment.

---

## 📊 Results Summary

| Lambda ($\lambda$) | Max Test Accuracy | Final Sparsity (%) | Description |
| :--- | :--- | :--- | :--- |
| **0.0** | ~53% | 0.00% | Baseline |
| **1e-2** | ~52% | ~15% | Efficient (Slightly Pruned) |
| **5e-1** | ~45% | ~85% | Ultra-Compressed |

---

## 🛠️ Getting Started

### Prerequisites
- Python 3.8+
- PyTorch
- Matplotlib, tqdm

### Installation
```bash
git clone https://github.com/aadyasengar/dynamic-pruning-pytorch.git
cd dynamic-pruning-pytorch
pip install torch torchvision matplotlib tqdm
```

### Running Experiments
Execute the main suite to run all pre-configured experiments and generate plots:
```bash
python main.py
```

---

## 📁 Repository Structure

```text
├── dataset.py      # CIFAR-10 loading and augmentation
├── engine.py       # Training and validation loops
├── layers.py       # Custom PrunableLinear implementation
├── model.py        # MLP architecture using prunable layers
├── visualize.py    # Plotting utilities for sparsity and trends
├── main.py         # Experiment runner and entry point
└── plots/          # Generated visualizations (created after run)
```

---

## 📈 Visualizations
The script automatically generates several plots in the `plots/` directory:
- `trends_lambda_X.png`: Accuracy and Loss trends over time.
- `gate_dist_lambda_X.png`: Histogram showing the distribution of gate values (tending towards 0 or 1).
- `acc_vs_sparsity_final.png`: A final comparison of all experiments.

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
