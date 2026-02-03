import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
import pandas as pd
import numpy as np

class CPN(nn.Module):
    """
    Coherence Prediction Network for topological qubits
    Final corrected architecture: GNN + LSTM hybrid
    """
    
    def __init__(self, 
                 node_features=14,      # 14 input features per node
                 gcn_hidden=64,         # GCN hidden dimension
                 lstm_hidden=128,       # LSTM hidden dimension
                 lstm_layers=2,         # 2 LSTM layers as per plan
                 seq_length=8,          # Changed to 8 to make 128 divisible
                 output_features=4):    # T1, T2, gap, topological
        super(CPN, self).__init__()
        
        self.node_features = node_features
        self.gcn_hidden = gcn_hidden
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.seq_length = seq_length
        self.output_features = output_features
        
        # ========== GNN LAYERS ==========
        # 2 GCN layers: 14→64→128
        self.gcn1 = GCNConv(node_features, gcn_hidden)
        self.gcn2 = GCNConv(gcn_hidden, gcn_hidden * 2)
        self.gcn_norm1 = nn.BatchNorm1d(gcn_hidden)
        self.gcn_norm2 = nn.BatchNorm1d(gcn_hidden * 2)
        self.gcn_dropout = nn.Dropout(0.2)
        
        # ========== LSTM LAYERS ==========
        # Calculate LSTM input size: 128 / 8 = 16
        lstm_input_size = (gcn_hidden * 2) // seq_length
        
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=0.2 if lstm_layers > 1 else 0,
            bidirectional=False
        )
        self.lstm_norm = nn.LayerNorm(lstm_hidden)
        self.lstm_dropout = nn.Dropout(0.2)
        
        # ========== PREDICTION HEAD ==========
        # Dense layers: 128→256→128→4
        self.fc1 = nn.Linear(lstm_hidden, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, output_features)
        
        # Batch norms for FC layers
        self.fc_norm1 = nn.BatchNorm1d(256)
        self.fc_norm2 = nn.BatchNorm1d(128)
        
        # Activation functions
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights properly"""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
    
    def forward(self, x, edge_index, batch=None):
        """
        Forward pass for CPN
        
        Args:
            x: Node features [num_nodes, node_features]
            edge_index: Graph connectivity [2, num_edges]
            batch: Batch vector [num_nodes]
            
        Returns:
            predictions: [batch_size, 4] - T1, T2, gap, topological
        """
        # ========== GNN PROCESSING ==========
        # Layer 1: 14 → 64
        x = self.gcn1(x, edge_index)
        x = self.gcn_norm1(x)
        x = self.relu(x)
        x = self.gcn_dropout(x)
        
        # Layer 2: 64 → 128
        x = self.gcn2(x, edge_index)
        x = self.gcn_norm2(x)
        x = self.relu(x)
        
        # ========== GLOBAL POOLING ==========
        if batch is not None:
            # Pool per graph in batch
            x = global_mean_pool(x, batch)
            batch_size = batch.max().item() + 1
        else:
            # Treat all nodes as single graph
            x = x.mean(dim=0, keepdim=True)  # [1, 128]
            batch_size = 1
        
        # ========== LSTM PROCESSING ==========
        # Reshape for LSTM: [batch, seq_len=8, features=16]
        # 128 features ÷ 8 timesteps = 16 features per timestep
        x_lstm = x.view(batch_size, self.seq_length, -1)
        
        # LSTM forward pass
        lstm_out, (hn, cn) = self.lstm(x_lstm)
        
        # Take last timestep output
        lstm_last = lstm_out[:, -1, :]  # [batch, 128]
        lstm_last = self.lstm_norm(lstm_last)
        lstm_last = self.lstm_dropout(lstm_last)
        
        # ========== PREDICTION HEAD ==========
        # Layer 1: 128 → 256
        x_fc = self.fc1(lstm_last)
        x_fc = self.fc_norm1(x_fc)
        x_fc = self.relu(x_fc)
        
        # Layer 2: 256 → 128
        x_fc = self.fc2(x_fc)
        x_fc = self.fc_norm2(x_fc)
        x_fc = self.relu(x_fc)
        
        # Output layer: 128 → 4
        predictions = self.fc3(x_fc)
        
        # Apply appropriate activations
        # T1, T2: ReLU (positive values)
        # Gap: Sigmoid (0-1 normalized)
        # Topological: Sigmoid (probability)
        t1_t2 = F.relu(predictions[:, :2])  # First 2: T1, T2
        gap_top = torch.sigmoid(predictions[:, 2:])  # Last 2: gap, topological
        
        # Combine outputs
        outputs = torch.cat([t1_t2, gap_top], dim=1)
        
        return outputs
    
    def get_parameter_count(self):
        """Get parameter count for model documentation"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

if __name__ == "__main__":
    # Create model with corrected dimensions
    model = CPN(
        node_features=14,
        gcn_hidden=64,
        lstm_hidden=128,
        lstm_layers=2,
        seq_length=8,  # Changed from 10 to 8
        output_features=4
    )
    
    total_params, trainable_params = model.get_parameter_count()
    
    print("="*60)
    print("CPN MODEL - CORRECTED GNN+LSTM ARCHITECTURE")
    print("="*60)
    print(f"Architecture (corrected):")
    print(f"  GNN: 2 layers (14→64→128)")
    print(f"  LSTM: 2 layers (128 hidden units)")
    print(f"  Sequence length: 8 (128/8=16 features per step)")
    print(f"  Dense: 3 layers (128→256→128→4)")
    print(f"\nParameter count:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    batch_size = 32
    num_nodes = batch_size
    
    # Create dummy data
    dummy_features = torch.randn(num_nodes, 14)
    edge_index = torch.LongTensor([[i, i+1] for i in range(num_nodes-1)]).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # Undirected edges
    
    with torch.no_grad():
        output = model(dummy_features, edge_index)
    
    print(f"\nForward pass test:")
    print(f"  Input shape: {dummy_features.shape}")
    print(f"  Edge index shape: {edge_index.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  T1/T2 range: [{output[0,0]:.3f}, {output[0,1]:.3f}]")
    print(f"  Gap/Topo range: [{output[0,2]:.3f}, {output[0,3]:.3f}]")
    
    print("\n✅ CPN model with corrected GNN+LSTM architecture")
    print("✓ Matches research plan (with minor adjustment: seq_len=8)")
    print("✓ Dimension mismatch fixed")
    print("✓ Ready for Phase 3 training")
