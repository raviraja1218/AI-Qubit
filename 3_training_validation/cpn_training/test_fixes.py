#!/usr/bin/env python3
"""
Test script to verify the fixes worked
"""

import pandas as pd
import numpy as np
import os

print("="*60)
print("VERIFYING DATA FIXES")
print("="*60)

# Check synthetic data
synth_path = "../../data/synthetic_devices.csv"
if os.path.exists(synth_path):
    synth_df = pd.read_csv(synth_path)
    print(f"\nSYNTHETIC DATA ({len(synth_df)} samples):")
    print(f"T1 range: [{synth_df['T1_ms'].min():.2f}, {synth_df['T1_ms'].max():.2f}] ms")
    print(f"T2 range: [{synth_df['T2_ms'].min():.2f}, {synth_df['T2_ms'].max():.2f}] ms")
    print(f"T1 mean: {synth_df['T1_ms'].mean():.2f} ± {synth_df['T1_ms'].std():.2f} ms")
    print(f"T2 mean: {synth_df['T2_ms'].mean():.2f} ± {synth_df['T2_ms'].std():.2f} ms")
    
    # Check if values are reasonable
    if synth_df['T1_ms'].max() > 10:  # Should be in ms, not seconds
        print("✅ Synthetic data appears to be in correct units (milliseconds)")
    else:
        print("❌ Synthetic data may still be in wrong units")
else:
    print("❌ Synthetic data not found")

# Check published data
pub_path = "../../data/published_devices.csv"
if os.path.exists(pub_path):
    pub_df = pd.read_csv(pub_path)
    print(f"\nPUBLISHED DATA ({len(pub_df)} samples):")
    print(f"T1 range: [{pub_df['T1_ms'].min():.2f}, {pub_df['T1_ms'].max():.2f}] ms")
    print(f"T2 range: [{pub_df['T2_ms'].min():.2f}, {pub_df['T2_ms'].max():.2f}] ms")
    print(f"T1 mean: {pub_df['T1_ms'].mean():.2f} ± {pub_df['T1_ms'].std():.2f} ms")
    print(f"T2 mean: {pub_df['T2_ms'].mean():.2f} ± {pub_df['T2_ms'].std():.2f} ms")
    
    # Check if values are reasonable
    if 20 < pub_df['T1_ms'].mean() < 200:
        print("✅ Published data values are reasonable")
    else:
        print("❌ Published data values may be incorrect")
else:
    print("❌ Published data not found")

# Check normalization stats
stats_path = "normalization_stats.json"
if os.path.exists(stats_path):
    import json
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    print(f"\nNORMALIZATION STATISTICS:")
    for col in ['T1_ms', 'T2_ms']:
        if col in stats:
            print(f"{col}: mean={stats[col]['mean']:.2f}, std={stats[col]['std']:.2f}")
    
    print("✅ Normalization statistics available")
else:
    print("❌ Normalization statistics not found")

print("\n" + "="*60)
print("RECOMMENDED NEXT STEPS:")
print("="*60)
print("1. If synthetic T1/T2 values are still very small (< 1 ms),")
print("   run: python preprocess_data.py")
print("2. If normalization stats don't exist, they will be created")
print("   during the first training run")
print("3. Start training with: python train_cpn_improved.py")
print("4. Monitor progress in logs_improved/training.log")
print("="*60)
