#!/usr/bin/env python3
"""
Data Loader for Phase 3 - CPN Training
Loads topological qubit data and creates graph representations
"""

import torch
from torch_geometric.data import Data, Dataset
import pandas as pd
import numpy as np
import os
from typing import Optional, List

class TopologicalQubitDataset(Dataset):
    """Dataset for topological qubit coherence prediction"""
    
    def __init__(self, csv_path: str, root: str = None, transform=None, pre_transform=None):
        """
        Args:
            csv_path: Path to CSV file with device data
            root: Root directory where the dataset should be saved
            transform: A function/transform that takes in a Data object and returns a transformed version
            pre_transform: A function/transform that takes in a Data object and returns a transformed version
        """
        self.csv_path = csv_path
        self.data = self.load_and_preprocess_data()
        
        if root is None:
            root = os.path.dirname(csv_path)
        
        super().__init__(root, transform, pre_transform)
    
    def load_and_preprocess_data(self) -> pd.DataFrame:
        """Load and preprocess the data from CSV"""
        print(f"Loading data from: {self.csv_path}")
        
        if not os.path.exists(self.csv_path):
            # Try alternative paths
            alt_paths = [
                self.csv_path,
                os.path.join('..', self.csv_path),
                os.path.join('../../data', os.path.basename(self.csv_path)),
                os.path.join('../../../data', os.path.basename(self.csv_path))
            ]
            
            for path in alt_paths:
                if os.path.exists(path):
                    self.csv_path = path
                    print(f"Found data at: {path}")
                    break
            else:
                raise FileNotFoundError(f"Could not find data file: {self.csv_path}")
        
        df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(df)} samples")
        
        # Clean column names (strip whitespace)
        df.columns = df.columns.str.strip()
        
        # Define required columns
        required_columns = [
            'nanowire_length_nm', 'nanowire_diameter_nm', 'superconductor_thickness_nm',
            'magnetic_field_T', 'gate_voltage_V', 'disorder_parameter_meV'
        ]
        
        # Check which columns are available
        available_columns = [col for col in required_columns if col in df.columns]
        print(f"Available feature columns: {available_columns}")
        
        # Define target columns
        target_columns = ['T1_ms', 'T2_ms', 'majorana_gap_meV']
        
        # Check for topological invariant
        if 'topological_invariant' in df.columns:
            target_columns.append('topological_invariant')
        else:
            # Create synthetic topological flag based on gap
            print("Creating synthetic topological invariant based on gap > 0.1 meV")
            df['topological_invariant'] = (df['majorana_gap_meV'] > 0.1).astype(float)
        
        print(f"Target columns: {target_columns}")
        
        # Handle missing values
        for col in available_columns + target_columns:
            if col in df.columns:
                if df[col].isnull().any():
                    print(f"Filling missing values in {col}")
                    df[col].fillna(df[col].median(), inplace=True)
        
        # Normalize features (optional, can be done in model)
        for col in available_columns:
            if col in df.columns:
                df[f'{col}_norm'] = (df[col] - df[col].mean()) / (df[col].std() + 1e-8)
        
        return df
    
    def len(self) -> int:
        """Return the number of samples in the dataset"""
        return len(self.data)
    
    def get(self, idx: int) -> Data:
        """Get a single data sample"""
        row = self.data.iloc[idx]
        
        # Create node features for 5-layer heterostructure
        # Each node represents a different part of the device
        # Node 0: Substrate
        # Node 1: Semiconductor nanowire
        # Node 2: Interface
        # Node 3: Superconductor shell
        # Node 4: Environment
        
        node_features = []
        
        # Extract features
        length = row.get('nanowire_length_nm', 1000)
        diameter = row.get('nanowire_diameter_nm', 50)
        thickness = row.get('superconductor_thickness_nm', 30)
        b_field = row.get('magnetic_field_T', 1.0)
        gate_v = row.get('gate_voltage_V', 0.0)
        disorder = row.get('disorder_parameter_meV', 2.0)
        
        # Node 0: Substrate (fixed properties)
        node0 = [
            0.0,  # node type: substrate
            length * 0.1,  # influence of length
            diameter * 0.1,  # influence of diameter
            b_field * 0.5,  # magnetic field coupling
            gate_v * 0.2,  # gate voltage coupling
            disorder * 0.3,  # disorder coupling
            0.0,  # topological contribution
            1.0   # constant
        ]
        
        # Node 1: Semiconductor nanowire
        node1 = [
            1.0,  # node type: semiconductor
            length,  # nanowire length
            diameter,  # nanowire diameter
            b_field,  # magnetic field
            gate_v,  # gate voltage
            disorder,  # disorder
            1.0,  # topological contribution
            0.0   # constant
        ]
        
        # Node 2: Interface
        node2 = [
            2.0,  # node type: interface
            length * 0.5,  # interface length scaling
            diameter * 0.8,  # interface diameter scaling
            thickness * 0.5,  # superconductor thickness influence
            disorder * 2.0,  # interface disorder
            b_field * 0.3,  # magnetic field at interface
            0.5,  # topological interface contribution
            0.0   # constant
        ]
        
        # Node 3: Superconductor shell
        node3 = [
            3.0,  # node type: superconductor
            thickness,  # superconductor thickness
            diameter + thickness * 2,  # total diameter
            b_field * 0.8,  # magnetic field in superconductor
            disorder * 0.2,  # disorder in superconductor
            length * 0.2,  # length influence
            0.3,  # proximity-induced topology
            0.0   # constant
        ]
        
        # Node 4: Environment
        node4 = [
            4.0,  # node type: environment
            b_field * 0.1,  # environmental magnetic field
            disorder * 0.5,  # environmental disorder
            gate_v * 0.1,  # environmental gate coupling
            length * 0.05,  # environmental length coupling
            diameter * 0.05,  # environmental diameter coupling
            0.0,  # environmental topological coupling
            1.0   # constant
        ]
        
        # Combine node features
        x = torch.tensor([node0, node1, node2, node3, node4], dtype=torch.float)
        
        # Create edges (fully connected graph)
        num_nodes = 5
        edge_index = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:  # No self-loops
                    edge_index.append([i, j])
        
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        
        # Target values
        t1 = row.get('T1_ms', 50.0)
        t2 = row.get('T2_ms', 25.0)
        gap = row.get('majorana_gap_meV', 0.15)
        topological = row.get('topological_invariant', 0.5)
        
        y = torch.tensor([t1, t2, gap, topological], dtype=torch.float)
        
        # Create data object
        data = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            device_id=idx,  # Store original index
            num_nodes=num_nodes
        )
        
        return data
    
    def __getitem__(self, idx):
        """Get item for DataLoader"""
        return self.get(idx)

def collate_fn(batch):
    """Custom collate function for PyTorch Geometric"""
    from torch_geometric.data import Batch
    
    # Use PyG's built-in batching
    return Batch.from_data_list(batch)

# Test the dataset
if __name__ == "__main__":
    # Test with synthetic data
    test_csv = "../../data/synthetic_devices.csv"
    
    if os.path.exists(test_csv):
        print("Testing data loader...")
        dataset = TopologicalQubitDataset(test_csv)
        print(f"Dataset length: {len(dataset)}")
        
        # Get first sample
        sample = dataset[0]
        print(f"Sample features shape: {sample.x.shape}")
        print(f"Sample edge index shape: {sample.edge_index.shape}")
        print(f"Sample target: {sample.y}")
        print(f"Number of nodes: {sample.num_nodes}")
        
        print("\n✅ Data loader test passed!")
    else:
        print(f"Test file not found: {test_csv}")
        print("Creating a test dataset...")
        
        # Create test data
        test_data = pd.DataFrame({
            'nanowire_length_nm': [1000, 1500, 2000],
            'nanowire_diameter_nm': [50, 60, 70],
            'superconductor_thickness_nm': [30, 35, 40],
            'magnetic_field_T': [1.0, 1.5, 2.0],
            'gate_voltage_V': [0.0, 0.5, 1.0],
            'disorder_parameter_meV': [2.0, 3.0, 4.0],
            'T1_ms': [50.0, 75.0, 100.0],
            'T2_ms': [25.0, 37.5, 50.0],
            'majorana_gap_meV': [0.15, 0.18, 0.20],
            'topological_invariant': [1.0, 1.0, 0.0]
        })
        
        test_path = "test_data.csv"
        test_data.to_csv(test_path, index=False)
        
        dataset = TopologicalQubitDataset(test_path)
        print(f"Created test dataset with {len(dataset)} samples")
