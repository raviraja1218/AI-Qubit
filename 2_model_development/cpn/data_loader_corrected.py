"""
Corrected Data Loader for CPN with graph structure
Converts tabular data to graph representation for GNN+LSTM
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch

class TopologicalQubitGraphDataset(Dataset):
    """
    Dataset that converts topological qubit parameters to graph representation
    Each device is a graph with 5 nodes (material layers) and edges between layers
    """
    
    def __init__(self, csv_path, normalize=True):
        self.data = pd.read_csv(csv_path)
        self.normalize = normalize
        
        # Define the 5 material layers for each device
        self.layer_names = ['semiconductor', 'interface1', 'superconductor', 'interface2', 'substrate']
        
        # Normalize features if requested
        if normalize:
            self._normalize_data()
        
        print(f"Loaded {len(self.data)} devices from {csv_path}")
        print(f"Features available: {list(self.data.columns)}")
    
    def _normalize_data(self):
        """Normalize numerical features to [0,1] range"""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        # Skip ID columns and targets
        skip_cols = ['device_id', 'simulation_id', 'T1_ms', 'T2_ms', 'majorana_gap_meV', 'topological_invariant']
        numeric_cols = [col for col in numeric_cols if col not in skip_cols]
        
        for col in numeric_cols:
            if self.data[col].max() > self.data[col].min():  # Avoid division by zero
                self.data[col] = (self.data[col] - self.data[col].min()) / (self.data[col].max() - self.data[col].min())
    
    def _create_graph_for_device(self, idx):
        """Create graph representation for a single device"""
        device_data = self.data.iloc[idx]
        
        # Extract parameters for each layer
        # Semiconductor layer features
        semiconductor_features = [
            device_data.get('nanowire_length_nm', 0.5),
            device_data.get('nanowire_diameter_nm', 0.5),
            device_data.get('spin_orbit_coupling_meV_nm', 0.5),
            device_data.get('material_system_code', 0),  # Encoded material
            0, 0, 0, 0  # Placeholder
        ]
        
        # Interface 1 features
        interface1_features = [
            device_data.get('disorder_parameter_meV', 0.5),
            1.0,  # Interface marker
            device_data.get('interface_roughness', 0.5),
            0, 0, 0, 0, 0
        ]
        
        # Superconductor layer features
        superconductor_features = [
            device_data.get('superconductor_thickness_nm', 0.5),
            device_data.get('proximity_gap_meV', 0.5),
            device_data.get('coherence_length_nm', 0.5),
            2.0,  # Superconductor marker
            0, 0, 0, 0
        ]
        
        # Interface 2 features
        interface2_features = [
            device_data.get('disorder_parameter_meV', 0.5),
            1.0,  # Interface marker
            device_data.get('interface_roughness', 0.5),
            0, 0, 0, 0, 0
        ]
        
        # Substrate features
        substrate_features = [
            device_data.get('substrate_dielectric', 0.5),
            device_data.get('gate_coupling', 0.5),
            3.0,  # Substrate marker
            0, 0, 0, 0, 0
        ]
        
        # Stack all node features
        node_features = np.array([
            semiconductor_features,
            interface1_features,
            superconductor_features,
            interface2_features,
            substrate_features
        ], dtype=np.float32)
        
        # Create edges: linear chain topology (each layer connected to next)
        edge_index = np.array([
            [0, 1, 2, 3],  # From nodes
            [1, 2, 3, 4]   # To nodes
        ], dtype=np.int64)
        
        # Create bidirectional edges
        edge_index = np.concatenate([edge_index, edge_index[[1,0]]], axis=1)
        
        # Targets (normalized if needed)
        targets = np.array([
            device_data.get('T1_ms', 0.5),
            device_data.get('T2_ms', 0.5),
            device_data.get('majorana_gap_meV', 0.5),
            device_data.get('topological_invariant', 0.5)
        ], dtype=np.float32)
        
        # Create PyG Data object
        data = Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            y=torch.tensor(targets, dtype=torch.float)
        )
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self._create_graph_for_device(idx)

def create_graph_data_loader(dataset, batch_size=32, shuffle=True):
    """Create a DataLoader that batches PyG Data objects"""
    def collate_fn(batch):
        return Batch.from_data_list(batch)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn
    )

# Test function
def test_data_loader():
    """Test the graph data loader"""
    dataset = TopologicalQubitGraphDataset('data/synthetic_devices.csv')
    loader = create_graph_data_loader(dataset, batch_size=4)
    
    for batch in loader:
        print(f"Batch size (graphs): {batch.num_graphs}")
        print(f"Node features shape: {batch.x.shape}")
        print(f"Edge index shape: {batch.edge_index.shape}")
        print(f"Batch vector: {batch.batch.shape}")
        print(f"Targets shape: {batch.y.shape}")
        
        # Verify targets
        print(f"\nTarget ranges:")
        print(f"  T1: {batch.y[:, 0].min():.3f} to {batch.y[:, 0].max():.3f}")
        print(f"  T2: {batch.y[:, 1].min():.3f} to {batch.y[:, 1].max():.3f}")
        print(f"  Gap: {batch.y[:, 2].min():.3f} to {batch.y[:, 2].max():.3f}")
        print(f"  Topological: {batch.y[:, 3].min():.3f} to {batch.y[:, 3].max():.3f}")
        break

if __name__ == "__main__":
    test_data_loader()
