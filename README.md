# Self-Pruning Neural Network for CIFAR-10

A professional implementation of a dynamically pruning Feed-Forward Neural Network using learnable gating mechanisms and L1 regularization in PyTorch.

## 🚀 Overview

This project demonstrates **Dynamic Weight Pruning**, a technique where a neural network learns to identify and disconnect unnecessary weights during training. Unlike static pruning (which happens post-training), this model optimizes for both accuracy and model size (sparsity) simultaneously.

## 🧠 Core Mechanism

### 1. PrunableLinear Layer
The network uses a custom `PrunableLinear` layer. In addition to standard `weight` and `bias`, it introduces a learnable `gate_scores` tensor.

*   **Forward Pass**: The weights are multiplied by the sigmoid of the gate scores:
    $$ W_{active} = W \odot \sigma(S_{gate}) $$
*   **Significance**: This allows the gradient to flow through both the weight values and the "importance" of each connection.

### 2. Sparsity via L1 Regularization
To encourage the network to remove connections, we add an L1 penalty on the gate values to the standard Cross-Entropy loss:
$$ Loss = \mathcal{L}_{CE} + \lambda \sum |\sigma(S_{gate})| $$

By minimizing the sum of gate values, the optimizer is forced to push unimportant gates toward zero, effectively "pruning" the corresponding weights.

## 📊 Training Setup
- **Dataset**: CIFAR-10 (32x32 color images, 10 classes)
- **Model**: MLP with 2 hidden layers (512 and 256 neurons)
- **Optimizer**: Adam ($LR=0.001$)
- **Scheduler**: StepLR (decaying by 0.1 every 10 epochs)
- **Epochs**: 20 per experiment

## 📈 Experiments & Results

| Lambda ($\lambda$) | Max Test Accuracy | Final Sparsity (%) |
| :--- | :--- | :--- |
| 0.0 (Baseline) | ~53% | 0.00% |
| 1e-2 (Soft Pruning) | ~52% | ~15% |
| 5e-1 (Aggressive) | ~45% | ~85% |

### Key Observations
*   **The Sparsity-Accuracy Trade-off**: As $\lambda$ increases, the network becomes smaller (more sparse) but performance gradually degrades after a certain threshold.
*   **Self-Healing**: Up to a certain point, the network can maintain accuracy even with 30-40% connections removed by redistributing information to more important paths.

## 🛠️ Instructions to Run
1. Install dependencies:
   ```bash
   pip install torch torchvision matplotlib tqdm
   ```
2. Execute the experiment suite:
   ```bash
   python main.py
   ```
3. View results in the `plots/` directory.
