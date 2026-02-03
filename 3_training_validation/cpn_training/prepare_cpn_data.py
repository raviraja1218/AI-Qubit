import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json

# Load physics-based data
df = pd.read_csv('physics_based_data.csv')

print(f"Preparing {len(df)} devices for CPN training...")

# Create graph representation
# Each device = graph with 5 nodes (material layers)
def create_graph_representation(row):
    """Convert device parameters to graph representation"""
    # Node features: [material_type, thickness, disorder, ...]
    # For simplicity, create 5 nodes with different features
    nodes = []
    
    # Node 0: Semiconductor core
    nodes.append([
        {'InAs/Al': 0.5, 'Ge/Sn': 0.33, 'InSb/Al': 0.67}.get(row['material_system'], 0.5),
        row['nanowire_diameter_nm'] / 100.0,  # Normalized
        row['disorder_parameter_meV'] / 5.0,   # Normalized
        row['magnetic_field_T'] / 2.0,         # Normalized
        0, 0, 0, 1  # Position encoding
    ])
    
    # Node 1-3: Intermediate layers
    for i in range(1, 4):
        nodes.append([
            {'InAs/Al': 0.5, 'Ge/Sn': 0.33, 'InSb/Al': 0.67}.get(row['material_system'], 0.5),
            row['nanowire_diameter_nm'] / 100.0 + 0.1*i,
            row['disorder_parameter_meV'] / 5.0 * (1 + 0.1*i),
            row['magnetic_field_T'] / 2.0,
            0, 0, 0, 1 + i
        ])
    
    # Node 4: Superconductor shell
    nodes.append([
        1.0,  # Superconductor
        row['superconductor_thickness_nm'] / 50.0,  # Normalized
        0.1,  # Low disorder in superconductor
        row['magnetic_field_T'] / 2.0,
        0, 0, 0, 5
    ])
    
    # Edges: fully connected for simplicity
    edges = []
    edge_features = []
    for i in range(5):
        for j in range(5):
            if i != j:
                edges.append([i, j])
                # Edge feature: distance based on node types
                edge_features.append([1.0 if abs(i-j)==1 else 0.5, 0, 0])
    
    return {
        'x': np.array(nodes, dtype=np.float32),
        'edge_index': np.array(edges, dtype=np.int64).T,
        'edge_attr': np.array(edge_features, dtype=np.float32),
        'y': np.array([
            row['T1_ms'],
            row['T2_ms'], 
            row['majorana_gap_meV'],
            row['topological_invariant']
        ], dtype=np.float32)
    }

# Create graph dataset
graphs = []
for idx, row in df.iterrows():
    graphs.append(create_graph_representation(row))

# Split data
train_idx, test_idx = train_test_split(
    range(len(graphs)), test_size=0.2, random_state=42
)

train_graphs = [graphs[i] for i in train_idx]
test_graphs = [graphs[i] for i in test_idx]

print(f"Train graphs: {len(train_graphs)}")
print(f"Test graphs: {len(test_graphs)}")

# Save as numpy arrays for efficient loading
import os
os.makedirs('cpn_graph_data', exist_ok=True)

for i, graph in enumerate(train_graphs):
    np.savez_compressed(f'cpn_graph_data/train_{i:04d}.npz', **graph)

for i, graph in enumerate(test_graphs):
    np.savez_compressed(f'cpn_graph_data/test_{i:04d}.npz', **graph)

# Create metadata
metadata = {
    'n_train': len(train_graphs),
    'n_test': len(test_graphs),
    'node_features': 8,
    'edge_features': 3,
    'targets': ['T1_ms', 'T2_ms', 'majorana_gap_meV', 'topological_invariant'],
    'split_seed': 42
}

with open('cpn_graph_data/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Graph data prepared:")
print(f"   Saved to: cpn_graph_data/")
print(f"   Train: {metadata['n_train']} graphs")
print(f"   Test: {metadata['n_test']} graphs")
print(f"   Node features: {metadata['node_features']}")
print(f"   Edge features: {metadata['edge_features']}")

# Also save simplified CSV for reference
df_train = df.iloc[train_idx].copy()
df_test = df.iloc[test_idx].copy()

df_train.to_csv('cpn_training_data.csv', index=False)
df_test.to_csv('cpn_test_data.csv', index=False)

print(f"\nCSV files saved for reference:")
print(f"  Training: cpn_training_data.csv ({len(df_train)} samples)")
print(f"  Test: cpn_test_data.csv ({len(df_test)} samples)")
