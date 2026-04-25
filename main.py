import torch
import torch.nn as nn
import torch.optim as optim
import os

from dataset import get_cifar10_loaders
from model import PruningMLP
from engine import train_epoch, validate
from visualize import plot_gate_histogram, plot_training_trends, plot_accuracy_vs_sparsity

def run_experiment(lambda_val, epochs=20, device='cpu'):
    print(f"\n>>> Running Experiment with Lambda = {lambda_val}")
    
    train_loader, test_loader = get_cifar10_loaders(batch_size=128)
    model = PruningMLP(hidden_dims=[512, 256]).to(device)
    
    # Optimizer & Scheduler for LR stability
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'test_acc': [], 'sparsity': []}
    
    for epoch in range(1, epochs + 1):
        train_loss, train_acc, _ = train_epoch(
            model, train_loader, optimizer, criterion, lambda_val, device
        )
        test_loss, test_acc, test_sparsity = validate(model, test_loader, criterion, device)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['test_acc'].append(test_acc)
        history['sparsity'].append(test_sparsity)
        
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {train_loss:.3f} | "
              f"Test Acc: {test_acc:.2f}% | Sparsity: {test_sparsity:.2f}%")
        
    # Visualizations
    os.makedirs('plots', exist_ok=True)
    plot_training_trends(history, lambda_val, f'plots/trends_lambda_{lambda_val}.png')
    plot_gate_histogram(model, lambda_val, f'plots/gate_dist_lambda_{lambda_val}.png')
    
    return {
        'lambda': lambda_val,
        'test_acc': max(history['test_acc']),
        'sparsity': history['sparsity'][-1]
    }

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Improved Lambdas for mean-based regularization
    # 0.0: Baseline
    # 1e-3: Light pruning
    # 5e-2: Aggressive pruning
    lambdas = [0.0, 1e-2, 5e-1] 
    
    results = []
    for l in lambdas:
        res = run_experiment(l, epochs=20, device=device)
        results.append(res)
        
    print("\n" + "="*45)
    print("FINAL PERFORMANCE SUMMARY")
    print("="*45)
    print(f"{'Lambda':<10} | {'Max Test Acc':<15} | {'Final Sparsity':<15}")
    for r in results:
        print(f"{r['lambda']:<10.1e} | {r['test_acc']:<15.2f}% | {r['sparsity']:<15.2f}%")
        
    plot_accuracy_vs_sparsity(results, 'plots/acc_vs_sparsity_final.png')
    print("\nAll results and trends saved in 'plots/' directory.")
