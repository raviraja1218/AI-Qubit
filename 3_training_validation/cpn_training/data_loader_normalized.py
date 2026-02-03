#!/usr/bin/env python3
"""
Normalized Data Loader for Phase 3 - CPN Training
Loads and normalizes topological qubit data
"""

import torch
from torch_geometric.data import Data, Dataset
import pandas as pd
import numpy as np
import os
import json
from typing import Optional, List

class NormalizedTopologicalQubitDataset(Dataset):
    """Dataset for topological qubit coherence prediction with normalization"""
    
    def __init__(self, csv_path: str, stats_path: str = "normalization_stats.json", 
                 root: str = None, transform=None, pre_transform=None):
        """
        Args:
            csv_path: Path to CSV file with device data
            stats_path: Path to normalization statistics JSON file
            root: Root directory where the dataset should be saved
            transform: A function/transform that takes in a Data object and returns a transformed version
            pre_transform: A function/transform that takes in a Data object and returns a transformed version
        """
        self.csv_path = csv_path
        self.stats_path = stats_path
        self.normalization_stats = self.load_normalization_stats()
        self.data = self.load_and_normalize_data()
        
        if root is None:
            root = os.path.dirname(csv_path)
        
        super().__init__(root, transform, pre_transform)
    
    def load_normalization_stats(self) -> dict:
        """Load normalization statistics from JSON file"""
        if os.path.exists(self.stats_path):
            with open(self.stats_path, 'r') as f:
                return json.load(f)
        else:
            print(f"Warning: Normalization stats not found at {self.stats_path}")
            return {}
    
    def normalize_column(self, values: np.ndarray, col_name: str) -> np.ndarray:
        """Normalize a column using z-score normalization"""
        if col_name in self.normalization_stats:
            stats = self.normalization_stats[col_name]
            mean = stats['mean']
            std = stats['std']
            if std > 0:
                return (values - mean) / std
        # If no stats or std=0, return original values
        return values
    
    def load_and_normalize_data(self) -> pd.DataFrame:
        """Load and normalize the data from CSV"""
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
        
        # Define feature columns to normalize
        feature_columns = [
            'nanowire_length_nm', 'nanowire_diameter_nm', 'superconductor_thickness_nm',
            'magnetic_field_T', 'gate_voltage_V', 'disorder_parameter_meV'
        ]
        
        # Define target columns to normalize
        target_columns = ['T1_ms', 'T2_ms', 'majorana_gap_meV']
        
        # Check for topological invariant
        if 'topological_invariant' in df.columns:
            target_columns.append('topological_invariant')
        else:
            # Create synthetic topological flag based on gap > 0.1 meV
            print("Creating synthetic topological invariant based on gap > 0.1 meV")
            df['topological_invariant'] = (df['majorana_gap_meV'] > 0.1).astype(float)
        
        # Handle missing values
        for col in feature_columns + target_columns:
            if col in df.columns:
                if df[col].isnull().any():
                    print(f"Filling missing values in {col}")
                    df[col].fillna(df[col].median(), inplace=True)
        
        # Apply normalization
        for col in feature_columns:
            if col in df.columns:
                df[f'{col}_norm'] = self.normalize_column(df[col].values, col)
        
        # Normalize targets (but keep original for reference)
        for col in target_columns:
            if col in df.columns and col != 'topological_invariant':
                df[f'{col}_norm'] = self.normalize_column(df[col].values, col)
        
        print(f"Feature columns (normalized): {[c for c in df.columns if '_norm' in c]}")
        print(f"Target columns: {target_columns}")
        
        return df
    
    def len(self) -> int:
        """Return the number of samples in the dataset"""
        return len(self.data)
    
    def get(self, idx: int) -> Data:
        """Get a single data sample with normalized features"""
        row = self.data.iloc[idx]
        
        # Extract normalized features
        length_norm = row.get('nanowire_length_nm_norm', 0)
        diameter_norm = row.get('nanowire_diameter_nm_norm', 0)
        thickness_norm = row.get('superconductor_thickness_nm_norm', 0)
        b_field_norm = row.get('magnetic_field_T_norm', 0)
        gate_v_norm = row.get('gate_voltage_V_norm', 0)
        disorder_norm = row.get('disorder_parameter_meV_norm', 0)
        
        # Create node features for 5-layer heterostructure using NORMALIZED values
        # Node 0: Substrate
        node0 = [
            0.0,  # node type: substrate
            length_norm * 0.1,
            diameter_norm * 0.1,
            b_field_norm * 0.5,
            gate_v_norm * 0.2,
            disorder_norm * 0.3,
            0.0,  # topological contribution
            1.0   # constant
        ]
        
        # Node 1: Semiconductor nanowire
        node1 = [
            1.0,  # node type: semiconductor
            length_norm,
            diameter_norm,
            b_field_norm,
            gate_v_norm,
            disorder_norm,
            1.0,  # topological contribution
            0.0   # constant
        ]
        
        # Node 2: Interface
        node2 = [
            2.0,  # node type: interface
            length_norm * 0.5,
            diameter_norm * 0.8,
            thickness_norm * 0.5,
            disorder_norm * 2.0,
            b_field_norm * 0.3,
            0.5,  # topological interface contribution
            0.0   # constant
        ]
        
        # Node 3: Superconductor shell
        node3 = [
            3.0,  # node type: superconductor
            thickness_norm,
            diameter_norm + thickness_norm * 2,
            b_field_norm * 0.8,
            disorder_norm * 0.2,
            length_norm * 0.2,
            0.3,  # proximity-induced topology
            0.0   # constant
        ]
        
        # Node 4: Environment
        node4 = [
            4.0,  # node type: environment
            b_field_norm * 0.1,
            disorder_norm * 0.5,
            gate_v_norm * 0.1,
            length_norm * 0.05,
            diameter_norm * 0.05,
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
        
        # Target values (NORMALIZED for training)
        t1_norm = row.get('T1_ms_norm', 0.0)
        t2_norm = row.get('T2_ms_norm', 0.0)
        gap_norm = row.get('majorana_gap_meV_norm', 0.0)
        topological = row.get('topological_invariant', 0.5)
        
        y = torch.tensor([t1_norm, t2_norm, gap_norm, topological], dtype=torch.float)
        
        # Store original values for denormalization
        original_values = torch.tensor([
            row.get('T1_ms', 0.0),
            row.get('T2_ms', 0.0),
            row.get('majorana_gap_meV', 0.0),
            topological
        ], dtype=torch.float)
        
        # Create data object
        data = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            device_id=idx,
            num_nodes=num_nodes,
            original_targets=original_values
        )
        
        return data
    
    def __getitem__(self, idx):
        """Get item for DataLoader"""
        return self.get(idx)

def collate_fn_normalized(batch):
    """Custom collate function for normalized dataset"""
    from torch_geometric.data import Batch
    
    # Use PyG's built-in batching
    return Batch.from_data_list(batch)

# Test the dataset
if __name__ == "__main__":
    # Test with preprocessed data
    test_csv = "../../data/synthetic_devices.csv"
    
    if os.path.exists(test_csv):
        print("Testing normalized data loader...")
        dataset = NormalizedTopologicalQubitDataset(test_csv)
        print(f"Dataset length: {len(dataset)}")
        
        # Get first sample
        sample = dataset[0]
        print(f"Sample features shape: {sample.x.shape}")
        print(f"Sample edge index shape: {sample.edge_index.shape}")
        print(f"Sample normalized target: {sample.y}")
        print(f"Sample original targets: {sample.original_targets}")
        print(f"Number of nodes: {sample.num_nodes}")
        
        # Check normalization
        print("\nChecking normalization:")
        print(f"Features mean: {sample.x.mean():.4f}, std: {sample.x.std():.4f}")
        print(f"Targets mean: {sample.y[:2].mean():.4f}, std: {sample.y[:2].std():.4f}")
        
        print("\n✅ Normalized data loader test passed!")
    else:
        print(f"Test file not found: {test_csv}")
