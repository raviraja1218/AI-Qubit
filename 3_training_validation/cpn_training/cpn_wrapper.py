#!/usr/bin/env python3
"""
CPN Wrapper Model - Wraps the CorrectedCPN model to work with PyG Batch objects
"""

import torch
import torch.nn as nn
import sys

# Import the CPN model from Phase 2
sys.path.append('../../2_model_development/cpn')

try:
    from model import CorrectedCPN
    
    class CPNWrapper(nn.Module):
        """Wrapper for CorrectedCPN that accepts PyG Batch objects"""
        
        def __init__(self):
            super().__init__()
            self.model = CorrectedCPN()
            
        def forward(self, data):
            """
            Forward pass with PyG Batch object
            
            Args:
                data: PyG Batch object with attributes:
                    - x: node features [num_nodes, feature_dim]
                    - edge_index: edge indices [2, num_edges]
                    - batch: batch indices [num_nodes]
                    - y: targets [batch_size * num_targets]
            
            Returns:
                predictions: [batch_size, 4]
            """
            # Extract data from batch
            x = data.x
            edge_index = data.edge_index
            batch = data.batch
            
            # Pass to original model
            return self.model(x, edge_index, batch)
    
    print("✅ Created CPNWrapper using CorrectedCPN from Phase 2")
    
except ImportError as e:
    print(f"Warning: Could not import CorrectedCPN: {e}")
    print("Creating a simplified CPN model for testing...")
    
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv, global_mean_pool
    
    class CPNWrapper(nn.Module):
        """Simplified CPN model for testing"""
        
        def __init__(self):
            super().__init__()
            
            # GNN layers
            self.conv1 = GCNConv(8, 64)
            self.conv2 = GCNConv(64, 128)
            
            # LSTM layer
            self.lstm = nn.LSTM(128, 128, num_layers=2, batch_first=True, dropout=0.2)
            
            # MLP layers
            self.fc1 = nn.Linear(128, 256)
            self.fc2 = nn.Linear(256, 128)
            self.fc3 = nn.Linear(128, 4)
            
            self.relu = nn.ReLU()
            self.sigmoid = nn.Sigmoid()
            
            print("Simplified CPN Model Initialized:")
            print("  GNN: 8 → 64 → 128")
            print("  LSTM: input=128, hidden=128, layers=2")
            print("  MLP: 128 → 256 → 128 → 4")
        
        def forward(self, data):
            x, edge_index, batch = data.x, data.edge_index, data.batch
            
            # GNN forward pass
            x = self.relu(self.conv1(x, edge_index))
            x = self.relu(self.conv2(x, edge_index))
            
            # Global pooling
            x = global_mean_pool(x, batch)  # [batch_size, 128]
            
            # Reshape for LSTM (add sequence dimension)
            x = x.unsqueeze(1)  # [batch_size, 1, 128]
            
            # LSTM forward pass
            lstm_out, _ = self.lstm(x)
            x = lstm_out.squeeze(1)  # [batch_size, 128]
            
            # MLP forward pass
            x = self.relu(self.fc1(x))
            x = self.relu(self.fc2(x))
            x = self.fc3(x)
            
            # Apply sigmoid to last two outputs (gap and topological)
            predictions = torch.cat([
                x[:, :2],  # T1, T2 (no sigmoid)
                self.sigmoid(x[:, 2:])  # gap, topological (with sigmoid)
            ], dim=1)
            
            return predictions

# Test the wrapper
if __name__ == "__main__":
    # Test with dummy data
    from torch_geometric.data import Data, Batch
    
    # Create dummy batch
    batch_size = 4
    num_nodes_per_graph = 5
    total_nodes = batch_size * num_nodes_per_graph
    
    # Create dummy features
    x = torch.randn(total_nodes, 8)
    
    # Create edges (fully connected within each graph)
    edge_list = []
    for b in range(batch_size):
        start_idx = b * num_nodes_per_graph
        for i in range(num_nodes_per_graph):
            for j in range(num_nodes_per_graph):
                if i != j:
                    edge_list.append([start_idx + i, start_idx + j])
    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    
    # Create batch indices
    batch = torch.arange(batch_size).repeat_interleave(num_nodes_per_graph)
    
    # Create batch object
    data = Data(x=x, edge_index=edge_index, batch=batch)
    batch_obj = Batch.from_data_list([data] * batch_size)
    
    # Test model
    model = CPNWrapper()
    print(f"\nModel created successfully")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    with torch.no_grad():
        output = model(batch_obj)
        print(f"\nForward pass test:")
        print(f"  Input shape: x={batch_obj.x.shape}, edge_index={batch_obj.edge_index.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
        
        # Check if outputs are reasonable
        assert output.shape == (batch_size, 4), f"Expected output shape ({batch_size}, 4), got {output.shape}"
        print("\n✅ CPN wrapper test passed!")
