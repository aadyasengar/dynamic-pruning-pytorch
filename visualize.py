import matplotlib.pyplot as plt
import torch

def plot_gate_histogram(model, lambda_val, save_path):
    gates = model.get_all_gates().detach().cpu().numpy()
    plt.figure(figsize=(10, 6))
    plt.hist(gates, bins=50, color='#3498db', edgecolor='black', alpha=0.7)
    plt.title(f'Gate Distribution (Lambda={lambda_val})', fontsize=14)
    plt.xlabel('Gate Value (Sigmoid)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_training_trends(history, lambda_val, save_path):
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss Plot
    ax1.plot(epochs, history['train_loss'], 'r-o', label='Train Loss')
    ax1.set_title(f'Loss Trend (Lambda={lambda_val})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Accuracy & Sparsity
    ax2.plot(epochs, history['test_acc'], 'g-s', label='Test Acc (%)')
    ax2.plot(epochs, history['sparsity'], 'b--d', label='Sparsity (%)')
    ax2.set_title(f'Performance Trend (Lambda={lambda_val})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Percentage')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_accuracy_vs_sparsity(results, save_path):
    lambdas = [str(r['lambda']) for r in results]
    accuracies = [r['test_acc'] for r in results]
    sparsities = [r['sparsity'] for r in results]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = '#e74c3c'
    ax1.set_xlabel('Lambda (Regularization Strength)')
    ax1.set_ylabel('Test Accuracy (%)', color=color, fontweight='bold')
    ax1.bar(lambdas, accuracies, color=color, alpha=0.4, label='Accuracy')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    color = '#2980b9'
    ax2.set_ylabel('Sparsity (%)', color=color, fontweight='bold')
    ax2.plot(lambdas, sparsities, marker='D', markersize=8, color=color, linewidth=2, label='Sparsity')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Final Accuracy vs. Sparsity Trade-off', fontsize=14)
    fig.tight_layout()
    plt.savefig(save_path)
    plt.close()
