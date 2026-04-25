import torch
import torch.nn as nn
from tqdm import tqdm

def train_epoch(model, loader, optimizer, criterion, lambda_reg, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in tqdm(loader, desc="Training", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        
        # Classification Loss
        ce_loss = criterion(outputs, targets)
        
        # Sparsity Regularization (L1 on gates)
        # Using MEAN instead of SUM for better numerical stability across architectures
        all_gates = model.get_all_gates()
        reg_loss = lambda_reg * torch.mean(all_gates)
        
        loss = ce_loss + reg_loss
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    sparsity = model.get_sparsity()
    
    return avg_loss, accuracy, sparsity

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    sparsity = model.get_sparsity()
    
    return avg_loss, accuracy, sparsity
