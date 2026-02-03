"""
Corrected Data Loader for CPN with graph structure - FIXED PATHS
"""

import os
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
    
    def __init__(self, csv_path=None, normalize=True):
        # Handle path resolution
        if csv_path is None:
            # Try multiple possible paths
            possible_paths = [
                "data/synthetic_devices.csv",
                "../data/synthetic_devices.csv",
                "../../data/synthetic_devices.csv",
                "/home/raviraja/ai_topology_ml/data/synthetic_devices.csv"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    csv_path = path
                    break
            
            if csv_path is None:
                raise FileNotFoundError("Could not find synthetic_devices.csv in any expected location")
        
        print(f"Loading data from: {csv_path}")
        
        # Read the data
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"File not found: {csv_path}")
        
        self.data = pd.read_csv(csv_path)
        self.normalize = normalize
        
        # Define the 5 material layers for each device
        self.layer_names = ['semiconductor', 'interface1', 'superconductor', 'interface2', 'substrate']
        
        # Normalize features if requested
        if normalize:
            self._normalize_data()
        
        print(f"Loaded {len(self.data)} devices from {csv_path}")
        print(f"Sample columns: {list(self.data.columns)[:10]}...")
    
    def _normalize_data(self):
        """Normalize numerical features to [0,1] range"""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        # Skip ID columns and targets
        skip_cols = ['device_id', 'simulation_id', 'T1_ms', 'T2_ms', 'majorana_gap_meV', 'topological_invariant']
        numeric_cols = [col for col in numeric_cols if col not in skip_cols]
        
        for col in numeric_cols:
            if col in self.data.columns:
                col_data = self.data[col]
                if col_data.max() > col_data.min():  # Avoid division by zero
                    self.data[col] = (col_data - col_data.min()) / (col_data.max() - col_data.min())
    
    def _create_graph_for_device(self, idx):
        """Create graph representation for a single device"""
        device_data = self.data.iloc[idx]
        
        # Extract available parameters with defaults
        def get_param(name, default=0.5):
            return device_data.get(name, default) if name in device_data else default
        
        # Semiconductor layer features (8 features)
        semiconductor_features = [
            get_param('nanowire_length_nm', 0.5),
            get_param('nanowire_diameter_nm', 0.5),
            get_param('spin_orbit_coupling_meV_nm', 0.5),
            self._encode_material(get_param('material_system', 'InAs/Al')),
            get_param('magnetic_field_T', 0.5),
            get_param('gate_voltage_V', 0.5),
            get_param('disorder_parameter_meV', 0.5),
            get_param('temperature_K', 0.5) if 'temperature_K' in device_data else 0.5
        ]
        
        # Interface 1 features
        interface1_features = [
            get_param('interface_disorder', 0.3),
            1.0,  # Interface marker
            get_param('interface_roughness', 0.2),
            get_param('lattice_mismatch', 0.1),
            0.0, 0.0, 0.0, 0.0  # Padding
        ]
        
        # Superconductor layer features
        superconductor_features = [
            get_param('superconductor_thickness_nm', 0.5),
            get_param('proximity_gap_meV', 0.5),
            get_param('coherence_length_nm', 40.0),
            2.0,  # Superconductor marker
            get_param('critical_temperature_K', 1.0),
            0.0, 0.0, 0.0  # Padding
        ]
        
        # Interface 2 features
        interface2_features = [
            get_param('interface_disorder', 0.3),
            1.0,  # Interface marker
            get_param('interface_roughness', 0.2),
            get_param('lattice_mismatch', 0.1),
            0.0, 0.0, 0.0, 0.0  # Padding
        ]
        
        # Substrate features
        substrate_features = [
            get_param('substrate_dielectric', 10.0),
            get_param('gate_coupling', 0.5),
            3.0,  # Substrate marker
            get_param('substrate_thickness_nm', 200.0),
            0.0, 0.0, 0.0, 0.0  # Padding
        ]
        
        # Ensure all features are exactly length 8
        def ensure_length(features, length=8):
            if len(features) < length:
                features = features + [0.0] * (length - len(features))
            return features[:length]
        
        semiconductor_features = ensure_length(semiconductor_features)
        interface1_features = ensure_length(interface1_features)
        superconductor_features = ensure_length(superconductor_features)
        interface2_features = ensure_length(interface2_features)
        substrate_features = ensure_length(substrate_features)
        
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
        
        # Targets (use available targets or defaults)
        targets = np.array([
            get_param('T1_ms', 0.5),
            get_param('T2_ms', 0.5),
            get_param('majorana_gap_meV', 0.5),
            get_param('topological_invariant', 0.5)
        ], dtype=np.float32)
        
        # Create PyG Data object
        data = Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            y=torch.tensor(targets, dtype=torch.float)
        )
        
        return data
    
    def _encode_material(self, material_str):
        """Simple material encoding"""
        material_codes = {
            'InAs/Al': 0.0,
            'Ge/Sn': 0.2,
            'InSb/Al': 0.4,
            'Ge/Al': 0.6,
            'InAs/Pb': 0.8,
            'Ge/Pb': 1.0
        }
        return material_codes.get(material_str, 0.5)
    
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
    try:
        dataset = TopologicalQubitGraphDataset()
        print(f"\n✓ Dataset created successfully with {len(dataset)} samples")
        
        loader = create_graph_data_loader(dataset, batch_size=4)
        
        for batch in loader:
            print(f"\nBatch statistics:")
            print(f"  Batch size (graphs): {batch.num_graphs}")
            print(f"  Total nodes: {batch.num_nodes}")
            print(f"  Node features shape: {batch.x.shape} (expected: [nodes, 8])")
            print(f"  Edge index shape: {batch.edge_index.shape}")
            print(f"  Batch vector shape: {batch.batch.shape}")
            print(f"  Targets shape: {batch.y.shape} (expected: [batch_size, 4])")
            
            # Verify targets
            print(f"\nTarget ranges:")
            print(f"  T1: {batch.y[:, 0].min():.3f} to {batch.y[:, 0].max():.3f}")
            print(f"  T2: {batch.y[:, 1].min():.3f} to {batch.y[:, 1].max():.3f}")
            print(f"  Gap: {batch.y[:, 2].min():.3f} to {batch.y[:, 2].max():.3f}")
            print(f"  Topological: {batch.y[:, 3].min():.3f} to {batch.y[:, 3].max():.3f}")
            
            # Check if output matches model expectations
            if batch.y.shape[1] == 4 and batch.num_graphs == batch.y.shape[0]:
                print("\n✓ Data shapes compatible with CPN model")
            else:
                print(f"\n✗ Shape mismatch: {batch.num_graphs} graphs but {batch.y.shape[0]} targets")
            
            break
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error in data loader: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_data_loader()
    if success:
        print("\n✅ DATA LOADER TEST PASSED")
    else:
        print("\n❌ DATA LOADER TEST FAILED")
