import pandas as pd
import numpy as np
import json
import os

# Load better data
df = pd.read_csv('better_physics_data.csv')

print(f"Preparing {len(df)} better devices for CPN...")

# Simple graph creation function
def create_simple_graph(row):
    """Create simple 3-node graph for each device"""
    # Node 0: Core semiconductor
    # Node 1: Interface
    # Node 2: Superconductor shell
    
    # Node features: [material_code, geometric_param, disorder, B_field, normalized_position]
    material_code = {'InAs/Al': 0.5, 'Ge/Sn': 0.33, 'InSb/Al': 0.67}.get(row['material_system'], 0.5)
    
    nodes = np.array([
        [material_code, row['nanowire_length_nm']/2000, row['disorder_parameter_meV']/5, row['magnetic_field_T']/2, 0.0],
        [material_code, row['nanowire_diameter_nm']/100, row['disorder_parameter_meV']/5, row['magnetic_field_T']/2, 0.5],
        [1.0, row['superconductor_thickness_nm']/50, 0.1, row['magnetic_field_T']/2, 1.0]  # SC has low disorder
    ], dtype=np.float32)
    
    # Simple chain edges: 0-1, 1-2, 2-0
    edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64).T
    
    # Edge features: [connection_type, normalized_distance]
    edge_attr = np.array([
        [1.0, 0.5],  # Core-interface
        [1.0, 0.5],  # Interface-SC
        [0.5, 1.0]   # SC-Core (weaker)
    ], dtype=np.float32)
    
    # Target: [T1, T2, gap, topological]
    y = np.array([
        row['T1_ms'],
        row['T2_ms'],
        row['majorana_gap_meV'],
        row['topological_invariant']
    ], dtype=np.float32)
    
    return {
        'x': nodes,
        'edge_index': edges,
        'edge_attr': edge_attr,
        'y': y
    }

# Create graphs
graphs = [create_simple_graph(row) for _, row in df.iterrows()]

# Split data
from sklearn.model_selection import train_test_split
indices = list(range(len(graphs)))
train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

train_graphs = [graphs[i] for i in train_idx]
test_graphs = [graphs[i] for i in test_idx]

print(f"Train graphs: {len(train_graphs)}")
print(f"Test graphs: {len(test_graphs)}")

# Save as numpy arrays
os.makedirs('better_graph_data', exist_ok=True)

for i, graph in enumerate(train_graphs):
    np.savez_compressed(f'better_graph_data/train_{i:04d}.npz', **graph)

for i, graph in enumerate(test_graphs):
    np.savez_compressed(f'better_graph_data/test_{i:04d}.npz', **graph)

# Save metadata
metadata = {
    'n_train': len(train_graphs),
    'n_test': len(test_graphs),
    'node_features': 5,
    'edge_features': 2,
    'targets': ['T1_ms', 'T2_ms', 'majorana_gap_meV', 'topological_invariant'],
    'split_seed': 42
}

with open('better_graph_data/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Better graph data prepared:")
print(f"   Saved to: better_graph_data/")
print(f"   Train: {metadata['n_train']} graphs")
print(f"   Test: {metadata['n_test']} graphs")

# Now train a VERY simple CPN model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import glob

class SimpleGraphDataset(Dataset):
    def __init__(self, file_list):
        self.file_list = file_list
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        data = np.load(self.file_list[idx])
        from torch_geometric.data import Data
        return Data(
            x=torch.FloatTensor(data['x']),
            edge_index=torch.LongTensor(data['edge_index']),
            y=torch.FloatTensor(data['y']).unsqueeze(0)
        )

def collate_fn(batch):
    from torch_geometric.data import Batch
    return Batch.from_data_list(batch)

# Load data
train_files = sorted(glob.glob('better_graph_data/train_*.npz'))
test_files = sorted(glob.glob('better_graph_data/test_*.npz'))

train_dataset = SimpleGraphDataset(train_files)
test_dataset = SimpleGraphDataset(test_files)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=0)

# Define a SIMPLE model that will actually work
class SimpleCPN(nn.Module):
    def __init__(self, node_features=5, hidden_dim=32, output_dim=4):
        super().__init__()
        from torch_geometric.nn import GCNConv, global_mean_pool
        
        self.gcn1 = GCNConv(node_features, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.pool = global_mean_pool
        
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x, edge_index, batch):
        # GCN layers
        x = self.gcn1(x, edge_index)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.gcn2(x, edge_index)
        x = self.relu(x)
        
        # Global pooling
        x = self.pool(x, batch)
        
        # MLP
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.relu(x)
        
        x = self.fc3(x)
        return x

# Train quickly
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleCPN(node_features=5, hidden_dim=32, output_dim=4).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

print(f"\n{'='*60}")
print("TRAINING SIMPLE CPN (5 epochs for quick test)")
print(f"{'='*60}")

model.train()
for epoch in range(5):
    total_loss = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        outputs = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(outputs[:, :2], batch.y[:, :2])  # Only T1, T2
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}: Loss = {total_loss/len(train_loader):.4f}")

# Quick test
model.eval()
from sklearn.metrics import r2_score

all_preds = []
all_targets = []

with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        outputs = model(batch.x, batch.edge_index, batch.batch)
        all_preds.append(outputs[:, :2].cpu().numpy())
        all_targets.append(batch.y[:, :2].cpu().numpy())

all_preds = np.vstack(all_preds)
all_targets = np.vstack(all_targets)

r2_t1 = r2_score(all_targets[:, 0], all_preds[:, 0])
r2_t2 = r2_score(all_targets[:, 1], all_preds[:, 1])

print(f"\n{'='*60}")
print("QUICK TEST RESULTS")
print(f"{'='*60}")
print(f"T1 R²: {r2_t1:.4f}")
print(f"T2 R²: {r2_t2:.4f}")
print(f"Average R²: {(r2_t1 + r2_t2)/2:.4f}")

# Save model if good
if (r2_t1 + r2_t2)/2 > 0.5:
    os.makedirs('simple_checkpoints', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'r2_t1': r2_t1,
        'r2_t2': r2_t2,
    }, 'simple_checkpoints/simple_model.pth')
    print(f"\n✅ Simple model saved with R² > 0.5")
else:
    print(f"\n⚠️  Simple model R² too low, need better approach")

# Save results
results = {
    'simple_model_r2_t1': float(r2_t1),
    'simple_model_r2_t2': float(r2_t2),
    'simple_model_avg_r2': float((r2_t1 + r2_t2)/2)
}

with open('simple_model_results.json', 'w') as f:
    json.dump(results, f, indent=2)
