"""
Corrected CPN Model: GNN + LSTM Hybrid
Maintains original paper architecture for temporal dependency capture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

class CorrectedCPN(nn.Module):
    """
    Coherence Prediction Network with GNN + LSTM architecture
    Input: [batch_size, num_nodes=5, node_features=8] 
           Graph representation of heterostructure (5 material layers)
    Output: [batch_size, 4] (T1, T2, gap, topological_prob)
    """
    
    def __init__(self, num_node_features=8, lstm_hidden=128, lstm_layers=2):
        super(CorrectedCPN, self).__init__()
        
        # GNN layers for spatial encoding
        self.gcn1 = GCNConv(num_node_features, 64)
        self.gcn2 = GCNConv(64, 128)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        
        # LSTM for temporal/magnetic field dependencies
        self.lstm = nn.LSTM(
            input_size=128,  # GNN output features
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=False,
            dropout=0.2 if lstm_layers > 1 else 0
        )
        
        # Prediction head
        self.fc1 = nn.Linear(lstm_hidden, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 4)  # T1, T2, gap, topological
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)
        
        print(f"CPN Model Initialized:")
        print(f"  GNN: {num_node_features} → 64 → 128")
        print(f"  LSTM: input=128, hidden={lstm_hidden}, layers={lstm_layers}")
        print(f"  MLP: {lstm_hidden} → 256 → 128 → 4")
    
    def forward(self, x, edge_index, batch=None, sequence_length=1):
        """
        Forward pass for CPN
        
        Args:
            x: Node features [num_nodes, num_node_features]
            edge_index: Graph connectivity [2, num_edges]
            batch: Batch vector [num_nodes] (optional)
            sequence_length: For LSTM processing (magnetic field sequence)
        
        Returns:
            predictions: [batch_size, 4]
        """
        # GNN forward pass
        x = self.gcn1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.gcn2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Global pooling if batch provided
        if batch is not None:
            x = global_mean_pool(x, batch)  # [batch_size, 128]
        
        # Reshape for LSTM: [batch_size, seq_len=1, features=128]
        x = x.unsqueeze(1)  # Add sequence dimension
        
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        lstm_features = lstm_out[:, -1, :]  # Take last time step
        
        # MLP prediction head
        x = self.fc1(lstm_features)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        predictions = self.fc3(x)
        
        # Apply appropriate activations
        t1_t2_gap = torch.sigmoid(predictions[:, :3])  # [0,1] range for normalized outputs
        topological = torch.sigmoid(predictions[:, 3:])  # Probability [0,1]
        
        # Concatenate final outputs
        final_output = torch.cat([t1_t2_gap, topological], dim=1)
        
        return final_output

def count_parameters(model):
    """Count total trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test the model
    model = CorrectedCPN()
    print(f"\nTotal parameters: {count_parameters(model):,}")
    
    # Create dummy graph data
    num_nodes = 25  # 5 devices × 5 layers each
    num_node_features = 8
    batch_size = 5
    
    x = torch.randn(num_nodes, num_node_features)
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2))
    batch = torch.cat([torch.full((5,), i) for i in range(batch_size)])
    
    print(f"\nInput shapes:")
    print(f"  x: {x.shape}")
    print(f"  edge_index: {edge_index.shape}")
    print(f"  batch: {batch.shape}")
    
    # Forward pass
    output = model(x, edge_index, batch)
    print(f"\nOutput shape: {output.shape}")
    print(f"Output range check: {output.min().item():.3f} to {output.max().item():.3f}")
    
    # Test backward pass
    dummy_loss = output.sum()
    dummy_loss.backward()
    print("Backward pass successful!")
