import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Original weight and bias
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        # Learnable gating scores (same shape as weights)
        # Initialize with high values so sigmoid(gate_scores) starts near 1 (all weights active)
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        
        # Initialize gate scores so sigmoid(gate_scores) is high (e.g., ~0.95 at start)
        nn.init.constant_(self.gate_scores, 3.0)

    def forward(self, input):
        # Apply sigmoid to get gates between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # Apply gates to weights element-wise
        pruned_weights = self.weight * gates
        
        return F.linear(input, pruned_weights, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores)
