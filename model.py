import torch
import torch.nn as nn
from layers import PrunableLinear

class PruningMLP(nn.Module):
    def __init__(self, input_dim=3072, hidden_dims=[512, 256], num_classes=10):
        super(PruningMLP, self).__init__()
        
        layers = []
        curr_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.append(PrunableLinear(curr_dim, h_dim))
            layers.append(nn.ReLU())
            curr_dim = h_dim
            
        layers.append(PrunableLinear(curr_dim, num_classes))
        
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        # Flatten image
        x = x.view(x.size(0), -1)
        return self.model(x)

    def get_all_gates(self):
        """Collects gate values from all PrunableLinear layers."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().view(-1))
        return torch.cat(all_gates)

    def get_sparsity(self, threshold=1e-2):
        """Calculates the sparsity percentage (gates below threshold)."""
        gates = self.get_all_gates()
        if gates.numel() == 0:
            return 0.0
        pruned = (gates < threshold).float().sum()
        total = gates.numel()
        return (pruned / total).item() * 100.0
