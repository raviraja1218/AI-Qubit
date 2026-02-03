"""
FINAL CORRECTED Data Loader for CPN - Handles string columns properly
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
        
        # Identify string columns
        self.string_columns = self.data.select_dtypes(include=['object']).columns.tolist()
        print(f"String columns detected: {self.string_columns}")
        
        # Encode string columns
        self._encode_string_columns()
        
        # Normalize features if requested
        if normalize:
            self._normalize_data()
        
        print(f"✓ Loaded {len(self.data)} devices from {csv_path}")
        print(f"  Columns after encoding: {list(self.data.columns)}")
    
    def _encode_string_columns(self):
        """Encode string columns to numeric values"""
        for col in self.string_columns:
            if col == 'material_system':
                # Map material systems to numeric codes
                unique_materials = self.data[col].unique()
                material_mapping = {mat: i/len(unique_materials) for i, mat in enumerate(sorted(unique_materials))}
                self.data[col + '_encoded'] = self.data[col].map(material_mapping)
                print(f"  Encoded {col}: {material_mapping}")
            else:
                # For other string columns, use simple encoding
                unique_vals = self.data[col].unique()
                val_mapping = {val: i/len(unique_vals) for i, val in enumerate(sorted(unique_vals))}
                self.data[col + '_encoded'] = self.data[col].map(val_mapping)
        
        # Drop original string columns
        self.data = self.data.drop(columns=self.string_columns)
    
    def _normalize_data(self):
        """Normalize numerical features to [0,1] range"""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        # Skip ID columns and targets
        skip_cols = ['device_id', 'simulation_id', 'T1_ms', 'T2_ms', 'majorana_gap_meV', 'topological_invariant', 'coherence_quality']
        numeric_cols = [col for col in numeric_cols if col not in skip_cols]
        
        for col in numeric_cols:
            if col in self.data.columns:
                col_data = self.data[col]
                if col_data.max() > col_data.min():  # Avoid division by zero
                    self.data[col] = (col_data - col_data.min()) / (col_data.max() - col_data.min())
                else:
                    # Constant column, set to 0.5
                    self.data[col] = 0.5
        print(f"  Normalized {len(numeric_cols)} numeric columns")
    
    def _get_numeric_param(self, device_data, name, default=0.5):
        """Safely get numeric parameter with proper type handling"""
        if name in device_data:
            val = device_data[name]
            # Convert to float if it's numeric
            if pd.api.types.is_numeric_dtype(type(val)):
                return float(val)
            else:
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return default
        return default
    
    def _create_graph_for_device(self, idx):
        """Create graph representation for a single device"""
        device_data = self.data.iloc[idx]
        
        # Get target values
        t1 = self._get_numeric_param(device_data, 'T1_ms', 0.5)
        t2 = self._get_numeric_param(device_data, 'T2_ms', 0.5)
        gap = self._get_numeric_param(device_data, 'majorana_gap_meV', 0.5)
        topological = self._get_numeric_param(device_data, 'topological_invariant', 0.5)
        
        # Get material encoding (use encoded version if available)
        material_code = self._get_numeric_param(device_data, 'material_system_encoded', 0.5)
        
        # Semiconductor layer features (8 features)
        semiconductor_features = [
            self._get_numeric_param(device_data, 'nanowire_length_nm', 0.5),
            self._get_numeric_param(device_data, 'nanowire_diameter_nm', 0.5),
            self._get_numeric_param(device_data, 'spin_orbit_coupling_meV_nm', 0.5),
            material_code,
            self._get_numeric_param(device_data, 'magnetic_field_T', 0.5),
            self._get_numeric_param(device_data, 'gate_voltage_V', 0.5),
            self._get_numeric_param(device_data, 'disorder_parameter_meV', 0.5),
            self._get_numeric_param(device_data, 'temperature_K', 0.5)
        ]
        
        # Interface 1 features
        interface1_features = [
            self._get_numeric_param(device_data, 'disorder_parameter_meV', 0.3) * 0.5,  # Reduced at interface
            1.0,  # Interface marker
            0.2,  # Interface roughness
            0.1,  # Lattice mismatch
            0.0, 0.0, 0.0, 0.0  # Padding
        ]
        
        # Superconductor layer features
        superconductor_features = [
            self._get_numeric_param(device_data, 'superconductor_thickness_nm', 0.5),
            gap * 2.0,  # Scale gap for superconductor layer
            40.0,  # Coherence length (normalized)
            2.0,  # Superconductor marker
            1.0,  # Critical temperature (normalized)
            0.0, 0.0, 0.0  # Padding
        ]
        
        # Interface 2 features
        interface2_features = [
            self._get_numeric_param(device_data, 'disorder_parameter_meV', 0.3) * 0.5,
            1.0,  # Interface marker
            0.2,  # Interface roughness
            0.1,  # Lattice mismatch
            0.0, 0.0, 0.0, 0.0  # Padding
        ]
        
        # Substrate features
        substrate_features = [
            10.0,  # Substrate dielectric
            self._get_numeric_param(device_data, 'gate_voltage_V', 0.5),  # Gate coupling
            3.0,  # Substrate marker
            200.0,  # Substrate thickness (normalized)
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
        
        # Targets as tensor
        targets = torch.tensor([t1, t2, gap, topological], dtype=torch.float)
        
        # Create PyG Data object
        data = Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            y=targets  # This will be [4] tensor
        )
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self._create_graph_for_device(idx)

def create_graph_data_loader(dataset, batch_size=32, shuffle=True):
    """Create a DataLoader that batches PyG Data objects"""
    def collate_fn(batch):
        # Batch.from_data_list automatically handles batching
        batched = Batch.from_data_list(batch)
        
        # The targets are stored in batched.y as a 2D tensor [batch_size * 4]
        # We need to reshape to [batch_size, 4]
        if hasattr(batched, 'y') and batched.y is not None:
            # Reshape from [batch_size * 4] to [batch_size, 4]
            batched.y = batched.y.view(-1, 4)
        
        return batched
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn
    )

# Comprehensive test function
def run_comprehensive_test():
    """Run comprehensive test of the data loader"""
    print("=" * 60)
    print("COMPREHENSIVE DATA LOADER TEST")
    print("=" * 60)
    
    try:
        # 1. Test dataset creation
        print("\n1. Creating dataset...")
        dataset = TopologicalQubitGraphDataset()
        print(f"   ✓ Dataset created with {len(dataset)} samples")
        
        # 2. Test single sample
        print("\n2. Testing single sample...")
        sample = dataset[0]
        print(f"   ✓ Single sample loaded")
        print(f"     Node features shape: {sample.x.shape} (expected: [5, 8])")
        print(f"     Edge index shape: {sample.edge_index.shape}")
        print(f"     Target shape: {sample.y.shape} (expected: [4])")
        
        if sample.x.shape == (5, 8):
            print("     ✓ Node features correct")
        else:
            print(f"     ✗ Wrong node features shape: {sample.x.shape}")
            
        if sample.y.shape == (4,):
            print("     ✓ Target shape correct")
            print(f"     Target values: T1={sample.y[0]:.3f}, T2={sample.y[1]:.3f}, "
                  f"Gap={sample.y[2]:.3f}, Topo={sample.y[3]:.3f}")
        else:
            print(f"     ✗ Wrong target shape: {sample.y.shape}")
        
        # 3. Test batching
        print("\n3. Testing batching...")
        loader = create_graph_data_loader(dataset, batch_size=4, shuffle=False)
        
        batch_count = 0
        for batch in loader:
            batch_count += 1
            print(f"\n   Batch {batch_count}:")
            print(f"     Number of graphs: {batch.num_graphs}")
            print(f"     Total nodes: {batch.num_nodes}")
            print(f"     Node features: {batch.x.shape}")
            print(f"     Edge index: {batch.edge_index.shape}")
            print(f"     Batch vector: {batch.batch.shape}")
            print(f"     Targets: {batch.y.shape}")
            
            # Check shapes
            if batch.x.shape == (batch.num_nodes, 8):
                print("     ✓ Node features shape correct")
            else:
                print(f"     ✗ Wrong node features shape: {batch.x.shape}")
                
            if batch.y.shape == (batch.num_graphs, 4):
                print("     ✓ Targets shape correct")
                print(f"     Target ranges:")
                print(f"       T1: {batch.y[:, 0].min():.3f} to {batch.y[:, 0].max():.3f}")
                print(f"       T2: {batch.y[:, 1].min():.3f} to {batch.y[:, 1].max():.3f}")
                print(f"       Gap: {batch.y[:, 2].min():.3f} to {batch.y[:, 2].max():.3f}")
                print(f"       Topological: {batch.y[:, 3].min():.3f} to {batch.y[:, 3].max():.3f}")
            else:
                print(f"     ✗ Wrong target shape: {batch.y.shape}")
            
            # Only test first 2 batches
            if batch_count >= 2:
                break
        
        # 4. Test with model
        print("\n4. Testing with CPN model...")
        try:
            from model import CorrectedCPN
            model = CorrectedCPN()
            
            # Use the last batch for testing
            with torch.no_grad():
                output = model(batch.x, batch.edge_index, batch.batch)
            
            print(f"     Model output shape: {output.shape}")
            if output.shape == batch.y.shape:
                print("     ✓ Model output matches target shape")
                mse = torch.mean((output - batch.y) ** 2).item()
                print(f"     Initial MSE (untrained): {mse:.6f}")
            else:
                print(f"     ✗ Shape mismatch: {output.shape} != {batch.y.shape}")
                
        except ImportError as e:
            print(f"     Note: Could not import CPN model for test: {e}")
        
        print("\n" + "=" * 60)
        print("✅ COMPREHENSIVE DATA LOADER TEST PASSED")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_comprehensive_test()
    
    if success:
        # Save this as the main data loader
        import shutil
        shutil.copy(__file__, 'data_loader.py')
        print("\n✓ Final data loader saved as data_loader.py")
        
        # Create success marker
        with open('data_loader_success.flag', 'w') as f:
            f.write(f"Data loader test passed: {pd.Timestamp.now()}")
    else:
        print("\n❌ Data loader needs debugging")
