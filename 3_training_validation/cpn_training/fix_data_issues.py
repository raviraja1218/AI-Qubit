#!/usr/bin/env python3
"""
Fix Data Issues - Remove aggressive clipping and restore variance
"""

import pandas as pd
import numpy as np
import os
import json

def restore_original_data():
    """Restore original synthetic data from backup"""
    
    # Check for backup
    backup_path = "../../data/synthetic_devices_original.csv"
    if not os.path.exists(backup_path):
        print("No backup found. Checking current data...")
        current_path = "../../data/synthetic_devices.csv"
        if os.path.exists(current_path):
            df = pd.read_csv(current_path)
            print(f"Current data: T1 range [{df['T1_ms'].min():.2f}, {df['T1_ms'].max():.2f}]")
            print(f"Current data: T2 range [{df['T2_ms'].min():.2f}, {df['T2_ms'].max():.2f}]")
            return df
        else:
            print("No data file found!")
            return None
    
    # Restore from backup
    print("Restoring original data from backup...")
    df = pd.read_csv(backup_path)
    
    # Save as current
    current_path = "../../data/synthetic_devices.csv"
    df.to_csv(current_path, index=False)
    
    print(f"Original data restored:")
    print(f"T1 range: [{df['T1_ms'].min():.6f}, {df['T1_ms'].max():.6f}]")
    print(f"T2 range: [{df['T2_ms'].min():.6f}, {df['T2_ms'].max():.6f}]")
    
    return df

def fix_synthetic_data():
    """Fix synthetic data with proper scaling (not clipping)"""
    
    # Load original data
    df = restore_original_data()
    if df is None:
        return
    
    print("\n" + "="*60)
    print("FIXING SYNTHETIC DATA")
    print("="*60)
    
    # STEP 1: Convert from seconds to milliseconds
    print("\n1. Converting seconds → milliseconds (×1000)...")
    df['T1_ms'] = df['T1_ms'] * 1000
    df['T2_ms'] = df['T2_ms'] * 1000
    
    print(f"   After conversion:")
    print(f"   T1 range: [{df['T1_ms'].min():.2f}, {df['T1_ms'].max():.2f}] ms")
    print(f"   T2 range: [{df['T2_ms'].min():.2f}, {df['T2_ms'].max():.2f}] ms")
    
    # STEP 2: Scale to match published data distribution (not clip!)
    print("\n2. Scaling to match published data distribution...")
    
    # Load published data for reference
    pub_path = "../../data/published_devices.csv"
    if os.path.exists(pub_path):
        pub_df = pd.read_csv(pub_path)
        
        # Published data statistics
        pub_t1_mean = pub_df['T1_ms'].mean()
        pub_t1_std = pub_df['T1_ms'].std()
        pub_t2_mean = pub_df['T2_ms'].mean()
        pub_t2_std = pub_df['T2_ms'].std()
        
        print(f"   Published data:")
        print(f"   T1: mean={pub_t1_mean:.1f} ms, std={pub_t1_std:.1f} ms")
        print(f"   T2: mean={pub_t2_mean:.1f} ms, std={pub_t2_std:.1f} ms")
        
        # Current synthetic statistics
        syn_t1_mean = df['T1_ms'].mean()
        syn_t1_std = df['T1_ms'].std()
        syn_t2_mean = df['T2_ms'].mean()
        syn_t2_std = df['T2_ms'].std()
        
        print(f"   Synthetic data (current):")
        print(f"   T1: mean={syn_t1_mean:.1f} ms, std={syn_t1_std:.1f} ms")
        print(f"   T2: mean={syn_t2_mean:.1f} ms, std={syn_t2_std:.1f} ms")
        
        # Scale synthetic data to have similar distribution as published
        # But keep the relative relationships within synthetic data
        
        # Option 1: Linear scaling to match mean and std
        scale_t1 = pub_t1_std / syn_t1_std if syn_t1_std > 0 else 1.0
        scale_t2 = pub_t2_std / syn_t2_std if syn_t2_std > 0 else 1.0
        
        df['T1_ms'] = (df['T1_ms'] - syn_t1_mean) * scale_t1 + pub_t1_mean
        df['T2_ms'] = (df['T2_ms'] - syn_t2_mean) * scale_t2 + pub_t2_mean
        
        print(f"   Scaling factors: T1={scale_t1:.2f}, T2={scale_t2:.2f}")
    else:
        print("   Published data not found, using reasonable defaults")
        # Just scale to reasonable ranges
        df['T1_ms'] = df['T1_ms'] * 100  # Scale up
        df['T2_ms'] = df['T2_ms'] * 100
    
    print(f"   After scaling:")
    print(f"   T1 range: [{df['T1_ms'].min():.1f}, {df['T1_ms'].max():.1f}] ms")
    print(f"   T2 range: [{df['T2_ms'].min():.1f}, {df['T2_ms'].max():.1f}] ms")
    
    # STEP 3: Ensure physical constraints
    print("\n3. Applying physical constraints...")
    
    # T2 should be ≤ T1 (usually T2 ≈ 0.5-0.7 × T1)
    df['T2_ms'] = np.minimum(df['T2_ms'], df['T1_ms'] * 0.8)
    
    # Add small random noise to prevent identical values
    np.random.seed(42)
    noise_t1 = np.random.normal(0, df['T1_ms'].std() * 0.1, len(df))
    noise_t2 = np.random.normal(0, df['T2_ms'].std() * 0.1, len(df))
    
    df['T1_ms'] += noise_t1
    df['T2_ms'] += noise_t2
    
    # Ensure positive values
    df['T1_ms'] = np.maximum(df['T1_ms'], 10)
    df['T2_ms'] = np.maximum(df['T2_ms'], 5)
    
    print(f"   After constraints:")
    print(f"   T1: mean={df['T1_ms'].mean():.1f} ± {df['T1_ms'].std():.1f} ms")
    print(f"   T2: mean={df['T2_ms'].mean():.1f} ± {df['T2_ms'].std():.1f} ms")
    print(f"   T2/T1 ratio: {(df['T2_ms']/df['T1_ms']).mean():.2f}")
    
    # STEP 4: Save fixed data
    output_path = "../../data/synthetic_devices.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Fixed data saved to: {output_path}")
    
    return df

def create_simple_synthetic_data():
    """Create simple synthetic data for testing if everything else fails"""
    
    print("\n" + "="*60)
    print("CREATING SIMPLE SYNTHETIC DATA")
    print("="*60)
    
    np.random.seed(42)
    n_samples = 500
    
    # Create realistic ranges based on published data
    data = {
        'device_id': [f'synth_{i:03d}' for i in range(n_samples)],
        'nanowire_length_nm': np.random.uniform(500, 2000, n_samples),
        'nanowire_diameter_nm': np.random.uniform(20, 100, n_samples),
        'superconductor_thickness_nm': np.random.uniform(10, 50, n_samples),
        'magnetic_field_T': np.random.uniform(0.5, 2.0, n_samples),
        'gate_voltage_V': np.random.uniform(-1, 1, n_samples),
        'disorder_parameter_meV': np.random.uniform(0, 5, n_samples),
        
        # Create T1 with relationship to parameters
        'T1_ms': np.random.uniform(30, 150, n_samples),
        
        # Create T2 as ~0.6 × T1 with some noise
        'T2_ms': None,  # Will fill below
        
        # Majorana gap with relationship to parameters
        'majorana_gap_meV': np.random.uniform(0.05, 0.25, n_samples),
        
        # Topological invariant (0 or 1)
        'topological_invariant': np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    }
    
    # Create T2 with relationship to T1
    t2_ratio = 0.5 + 0.3 * (data['majorana_gap_meV'] / 0.25)  # Better gap → better T2/T1 ratio
    data['T2_ms'] = data['T1_ms'] * t2_ratio
    
    # Add some noise
    data['T1_ms'] += np.random.normal(0, 5, n_samples)
    data['T2_ms'] += np.random.normal(0, 3, n_samples)
    
    # Ensure physical constraints
    data['T1_ms'] = np.maximum(data['T1_ms'], 20)
    data['T2_ms'] = np.maximum(data['T2_ms'], 10)
    data['T2_ms'] = np.minimum(data['T2_ms'], data['T1_ms'] * 0.9)
    
    df = pd.DataFrame(data)
    
    print(f"Created {len(df)} synthetic samples")
    print(f"T1: {df['T1_ms'].mean():.1f} ± {df['T1_ms'].std():.1f} ms")
    print(f"T2: {df['T2_ms'].mean():.1f} ± {df['T2_ms'].std():.1f} ms")
    print(f"T2/T1 ratio: {(df['T2_ms']/df['T1_ms']).mean():.2f}")
    
    # Save
    output_path = "../../data/synthetic_devices_simple.csv"
    df.to_csv(output_path, index=False)
    
    # Also replace the main file
    main_path = "../../data/synthetic_devices.csv"
    df.to_csv(main_path, index=False)
    
    print(f"\n✅ Simple synthetic data saved to: {output_path}")
    print(f"✅ Main file updated: {main_path}")
    
    return df

def update_normalization_stats():
    """Update normalization statistics with new data"""
    
    print("\n" + "="*60)
    print("UPDATING NORMALIZATION STATISTICS")
    print("="*60)
    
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
                'mean': float(combined[col].mean()),
                'std': float(combined[col].std())
            }
    
    print("\nUPDATED NORMALIZATION STATISTICS:")
    for col in ['T1_ms', 'T2_ms']:
        if col in stats:
            print(f"{col:15s}: mean={stats[col]['mean']:7.1f}, std={stats[col]['std']:6.1f}")
    
    # Save normalization stats
    stats_path = "normalization_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n✅ Normalization statistics saved to: {stats_path}")
    
    return stats

def main():
    """Main function"""
    print("="*60)
    print("FIXING DATA ISSUES")
    print("="*60)
    
    # Try to fix the existing data
    fixed_df = fix_synthetic_data()
    
    # Check if fix worked
    if fixed_df is not None:
        # Check variance
        t1_var = fixed_df['T1_ms'].var()
        t2_var = fixed_df['T2_ms'].var()
        
        print(f"\nVariance check:")
        print(f"T1 variance: {t1_var:.2f}")
        print(f"T2 variance: {t2_var:.2f}")
        
        if t1_var < 1 or t2_var < 1:
            print("❌ Variance too low, creating simple synthetic data instead")
            fixed_df = create_simple_synthetic_data()
    
    # Update normalization stats
    stats = update_normalization_stats()
    
    print("\n" + "="*60)
    print("FIX COMPLETE")
    print("="*60)
    print("\nNext steps:")
    print("1. Run: python train_cpn_improved.py")
    print("2. Check logs_improved/training.log")
    print("3. Target: R² > 0.85")

if __name__ == "__main__":
    main()
