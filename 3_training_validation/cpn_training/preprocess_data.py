#!/usr/bin/env python3
"""
Data Preprocessing Script - Fixes unit issues in the synthetic data
"""

import pandas as pd
import numpy as np
import os

def preprocess_synthetic_data():
    """Fix synthetic data units and scale"""
    
    # Load synthetic data
    input_path = "../../data/synthetic_devices.csv"
    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}")
        return
    
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} synthetic samples")
    
    # Check current values
    print("\nBEFORE PREPROCESSING:")
    print(f"T1 range: [{df['T1_ms'].min():.6f}, {df['T1_ms'].max():.6f}] ms")
    print(f"T2 range: [{df['T2_ms'].min():.6f}, {df['T2_ms'].max():.6f}] ms")
    
    # ISSUE: Synthetic T1/T2 are in SECONDS (e.g., 0.00007 = 70μs)
    # Need to convert to milliseconds
    print("\nConverting from seconds to milliseconds...")
    
    # Convert seconds to milliseconds (×1000)
    df['T1_ms'] = df['T1_ms'] * 1000
    df['T2_ms'] = df['T2_ms'] * 1000
    
    print("\nAFTER CONVERSION TO MILLISECONDS:")
    print(f"T1 range: [{df['T1_ms'].min():.2f}, {df['T1_ms'].max():.2f}] ms")
    print(f"T2 range: [{df['T2_ms'].min():.2f}, {df['T2_ms'].max():.2f}] ms")
    
    # Check if we need to scale to match published data range
    # Published data: T1 ~ 30-150 ms, T2 ~ 15-85 ms
    
    # Add small noise to prevent identical values
    np.random.seed(42)
    df['T1_ms'] += np.random.normal(0, 0.1, len(df))
    df['T2_ms'] += np.random.normal(0, 0.05, len(df))
    
    # Ensure T2 ≤ T1 (physical constraint)
    df['T2_ms'] = np.minimum(df['T2_ms'], df['T1_ms'] * 0.9)
    
    # Clip to realistic ranges
    df['T1_ms'] = df['T1_ms'].clip(20, 200)
    df['T2_ms'] = df['T2_ms'].clip(10, 100)
    
    print("\nAFTER CLIPPING TO REALISTIC RANGES:")
    print(f"T1 range: [{df['T1_ms'].min():.2f}, {df['T1_ms'].max():.2f}] ms")
    print(f"T2 range: [{df['T2_ms'].min():.2f}, {df['T2_ms'].max():.2f}] ms")
    print(f"T1 mean: {df['T1_ms'].mean():.2f} ± {df['T1_ms'].std():.2f} ms")
    print(f"T2 mean: {df['T2_ms'].mean():.2f} ± {df['T2_ms'].std():.2f} ms")
    
    # Save preprocessed data
    output_path = "preprocessed_synthetic_data.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Preprocessed data saved to: {output_path}")
    
    # Also create a backup of original
    backup_path = "../../data/synthetic_devices_original.csv"
    if not os.path.exists(backup_path):
        pd.read_csv(input_path).to_csv(backup_path, index=False)
        print(f"Original data backed up to: {backup_path}")
    
    # Replace the original with preprocessed
    df.to_csv(input_path, index=False)
    print(f"Original file updated with preprocessed data")
    
    return df

def check_published_data():
    """Check published data statistics"""
    
    input_path = "../../data/published_devices.csv"
    if not os.path.exists(input_path):
        print(f"Published data not found: {input_path}")
        return
    
    df = pd.read_csv(input_path)
    
    print("\nPUBLISHED DATA STATISTICS:")
    print(f"Samples: {len(df)}")
    
    # Check for missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"Missing values: {missing[missing > 0].to_dict()}")
    
    print(f"T1 range: [{df['T1_ms'].min():.2f}, {df['T1_ms'].max():.2f}] ms")
    print(f"T2 range: [{df['T2_ms'].min():.2f}, {df['T2_ms'].max():.2f}] ms")
    print(f"T1 mean: {df['T1_ms'].mean():.2f} ± {df['T1_ms'].std():.2f} ms")
    print(f"T2 mean: {df['T2_ms'].mean():.2f} ± {df['T2_ms'].std():.2f} ms")
    
    # Check Majorana gap
    if 'majorana_gap_meV' in df.columns:
        print(f"Majorana gap range: [{df['majorana_gap_meV'].min():.3f}, {df['majorana_gap_meV'].max():.3f}] meV")
    
    return df

def create_normalized_dataset():
    """Create normalized version for training"""
    
    # Load both datasets
    synth_path = "../../data/synthetic_devices.csv"
    pub_path = "../../data/published_devices.csv"
    
    if not os.path.exists(synth_path) or not os.path.exists(pub_path):
        print("Data files not found")
        return
    
    synth_df = pd.read_csv(synth_path)
    pub_df = pd.read_csv(pub_path)
    
    # Combine for normalization statistics
    combined = pd.concat([synth_df, pub_df], ignore_index=True)
    
    # Columns to normalize
    feature_cols = [
        'nanowire_length_nm', 'nanowire_diameter_nm', 
        'superconductor_thickness_nm', 'magnetic_field_T',
        'gate_voltage_V', 'disorder_parameter_meV'
    ]
    
    target_cols = ['T1_ms', 'T2_ms', 'majorana_gap_meV']
    
    # Calculate normalization statistics
    stats = {}
    for col in feature_cols + target_cols:
        if col in combined.columns:
            stats[col] = {
                'mean': combined[col].mean(),
                'std': combined[col].std()
            }
    
    print("\nNORMALIZATION STATISTICS:")
    for col, stat in stats.items():
        print(f"{col:30s}: mean={stat['mean']:8.3f}, std={stat['std']:8.3f}")
    
    # Save normalization stats
    import json
    stats_path = "normalization_stats.json"
    with open(stats_path, 'w') as f:
        # Convert numpy types to Python types
        serializable_stats = {}
        for col, stat in stats.items():
            serializable_stats[col] = {
                'mean': float(stat['mean']),
                'std': float(stat['std'])
            }
        json.dump(serializable_stats, f, indent=2)
    
    print(f"\n✅ Normalization statistics saved to: {stats_path}")
    
    return stats

if __name__ == "__main__":
    print("="*60)
    print("DATA PREPROCESSING")
    print("="*60)
    
    # Preprocess synthetic data
    synth_df = preprocess_synthetic_data()
    
    # Check published data
    pub_df = check_published_data()
    
    # Create normalization statistics
    stats = create_normalized_dataset()
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)
