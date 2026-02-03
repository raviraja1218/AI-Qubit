#!/usr/bin/env python3
"""
Test Simple Model - Quick test to verify data is working
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
from sklearn.metrics import r2_score

# Simple linear model for testing
class SimpleCPN(nn.Module):
    def __init__(self, input_dim=40, output_dim=4):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_dim)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

def load_and_prepare_data():
    """Load and prepare data for simple model"""
    
    # Load data
    synth_path = "../../data/synthetic_devices.csv"
    pub_path = "../../data/published_devices.csv"
    
    synth_df = pd.read_csv(synth_path)
    pub_df = pd.read_csv(pub_path)
    
    print(f"Synthetic data: {len(synth_df)} samples")
    print(f"Published data: {len(pub_df)} samples")
    
    # Check data
    print(f"\nSynthetic T1: {synth_df['T1_ms'].mean():.1f} ± {synth_df['T1_ms'].std():.1f} ms")
    print(f"Synthetic T2: {synth_df['T2_ms'].mean():.1f} ± {synth_df['T2_ms'].std():.1f} ms")
    print(f"Published T1: {pub_df['T1_ms'].mean():.1f} ± {pub_df['T1_ms'].std():.1f} ms")
    print(f"Published T2: {pub_df['T2_ms'].mean():.1f} ± {pub_df['T2_ms'].std():.1f} ms")
    
    # Prepare features
    feature_cols = [
        'nanowire_length_nm', 'nanowire_diameter_nm',
        'superconductor_thickness_nm', 'magnetic_field_T',
        'gate_voltage_V', 'disorder_parameter_meV'
    ]
    
    # Create synthetic features and targets
    X_synth = synth_df[feature_cols].values
    y_synth = synth_df[['T1_ms', 'T2_ms']].values
    
    # Create published features and targets
    X_pub = pub_df[feature_cols].values
    y_pub = pub_df[['T1_ms', 'T2_ms']].values
    
    # Normalize
    X_mean = X_synth.mean(axis=0)
    X_std = X_synth.std(axis=0) + 1e-8
    
    X_synth_norm = (X_synth - X_mean) / X_std
    X_pub_norm = (X_pub - X_mean) / X_std
    
    y_mean = y_synth.mean(axis=0)
    y_std = y_synth.std(axis=0) + 1e-8
    
    y_synth_norm = (y_synth - y_mean) / y_std
    y_pub_norm = (y_pub - y_mean) / y_std
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_synth_norm[:400])  # First 400 for training
    y_train = torch.FloatTensor(y_synth_norm[:400])
    
    X_val = torch.FloatTensor(X_synth_norm[400:])  # Last 100 for validation
    y_val = torch.FloatTensor(y_synth_norm[400:])
    
    X_test = torch.FloatTensor(X_pub_norm)  # Published for testing
    y_test = torch.FloatTensor(y_pub_norm)
    
    return X_train, y_train, X_val, y_val, X_test, y_test, y_mean, y_std

def train_simple_model():
    """Train and test simple model"""
    
    print("="*60)
    print("TRAINING SIMPLE MODEL (Sanity Check)")
    print("="*60)
    
    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test, y_mean, y_std = load_and_prepare_data()
    
    # Create model
    input_dim = X_train.shape[1]
    model = SimpleCPN(input_dim=input_dim, output_dim=2)  # Only T1 and T2
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training
    print("\nTraining...")
    n_epochs = 50
    batch_size = 32
    
    for epoch in range(n_epochs):
        model.train()
        
        # Mini-batch training
        indices = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch_size):
            batch_indices = indices[i:i+batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]
            
            # Forward pass
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val)
            
            # Calculate R²
            val_pred_np = val_pred.numpy()
            val_true_np = y_val.numpy()
            
            # Denormalize for R² calculation
            val_pred_denorm = val_pred_np * y_std[:2] + y_mean[:2]
            val_true_denorm = val_true_np * y_std[:2] + y_mean[:2]
            
            r2_t1 = r2_score(val_true_denorm[:, 0], val_pred_denorm[:, 0])
            r2_t2 = r2_score(val_true_denorm[:, 1], val_pred_denorm[:, 1])
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs}: Loss = {loss.item():.4f}, "
                  f"Val Loss = {val_loss.item():.4f}, "
                  f"R²(T1) = {r2_t1:.4f}, R²(T2) = {r2_t2:.4f}")
    
    # Final test
    print("\n" + "="*60)
    print("FINAL TEST ON PUBLISHED DATA")
    print("="*60)
    
    model.eval()
    with torch.no_grad():
        test_pred = model(X_test)
        test_loss = criterion(test_pred, y_test)
        
        # Denormalize
        test_pred_np = test_pred.numpy()
        test_true_np = y_test.numpy()
        
        test_pred_denorm = test_pred_np * y_std[:2] + y_mean[:2]
        test_true_denorm = test_true_np * y_std[:2] + y_mean[:2]
        
        # Calculate metrics
        r2_t1 = r2_score(test_true_denorm[:, 0], test_pred_denorm[:, 0])
        r2_t2 = r2_score(test_true_denorm[:, 1], test_pred_denorm[:, 1])
        rmse_t1 = np.sqrt(np.mean((test_true_denorm[:, 0] - test_pred_denorm[:, 0]) ** 2))
        rmse_t2 = np.sqrt(np.mean((test_true_denorm[:, 1] - test_pred_denorm[:, 1]) ** 2))
        
        print(f"Test Loss: {test_loss.item():.4f}")
        print(f"T1 R²: {r2_t1:.4f}, RMSE: {rmse_t1:.2f} ms")
        print(f"T2 R²: {r2_t2:.4f}, RMSE: {rmse_t2:.2f} ms")
        print(f"Average R²: {(r2_t1 + r2_t2)/2:.4f}")
        
        # Check target achievement
        print("\n" + "="*60)
        print("TARGET CHECK")
        print("="*60)
        
        avg_r2 = (r2_t1 + r2_t2) / 2
        if avg_r2 > 0.85:
            print(f"✅ TARGET ACHIEVED: R² = {avg_r2:.4f} > 0.85")
        elif avg_r2 > 0.50:
            print(f"⚠️ MODERATE: R² = {avg_r2:.4f} (target: > 0.85)")
        elif avg_r2 > 0.20:
            print(f"❌ POOR: R² = {avg_r2:.4f} (target: > 0.85)")
        else:
            print(f"❌ VERY POOR: R² = {avg_r2:.4f} (target: > 0.85)")
            print("Data may still have issues.")
    
    return avg_r2

if __name__ == "__main__":
    avg_r2 = train_simple_model()
    
    print("\n" + "="*60)
    print("RECOMMENDATIONS:")
    print("="*60)
    
    if avg_r2 > 0.50:
        print("✅ Data seems okay. Run full CPN training:")
        print("   python train_cpn_improved.py")
    else:
        print("❌ Data still has issues. Try:")
        print("   1. Check if synthetic data has variance")
        print("   2. Run: python fix_data_issues.py")
        print("   3. If still issues, data may be too noisy")
