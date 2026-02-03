#!/usr/bin/env python3
"""
CPN Evaluation Script - Generates predictions and calculates metrics
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Add Phase 2 model directory to path
sys.path.append('../../2_model_development/cpn')
from model import CorrectedCPN
from data_loader_final_corrected import TopologicalQubitDataset

def load_model(checkpoint_path):
    """Load trained model from checkpoint"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize model
    model = CorrectedCPN().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"Validation R²: {checkpoint['val_r2_avg']:.4f}")
    
    return model, device

def generate_predictions(model, dataloader, device):
    """Generate predictions for all data"""
    model.eval()
    all_predictions = []
    all_targets = []
    all_device_ids = []
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            
            # Get predictions
            predictions = model(batch)
            
            # Reshape targets
            targets = batch.y.view(-1, 4)
            
            # Store results
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            
            # Store device IDs (if available)
            if hasattr(batch, 'device_id'):
                all_device_ids.extend(batch.device_id.cpu().numpy())
    
    # Concatenate all batches
    predictions_array = np.vstack(all_predictions)
    targets_array = np.vstack(all_targets)
    
    return predictions_array, targets_array, all_device_ids

def calculate_metrics(predictions, targets):
    """Calculate comprehensive metrics"""
    metrics = {}
    
    # Column indices: 0=T1, 1=T2, 2=gap, 3=topological
    for i, name in enumerate(['T1', 'T2', 'gap', 'topological']):
        pred = predictions[:, i]
        true = targets[:, i]
        
        if name in ['T1', 'T2', 'gap']:  # Regression metrics
            metrics[f'{name}_r2'] = r2_score(true, pred)
            metrics[f'{name}_rmse'] = np.sqrt(mean_squared_error(true, pred))
            metrics[f'{name}_mae'] = mean_absolute_error(true, pred)
            metrics[f'{name}_mape'] = np.mean(np.abs((true - pred) / (true + 1e-8))) * 100
        else:  # Classification metrics (topological)
            pred_binary = (pred > 0.5).astype(int)
            true_binary = (true > 0.5).astype(int)
            accuracy = np.mean(pred_binary == true_binary)
            metrics[f'{name}_accuracy'] = accuracy
    
    return metrics

def create_coherence_scatter_plot(predictions, targets, output_path):
    """Create Figure 4: Coherence prediction scatter plot"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # T1 scatter plot
    ax1 = axes[0]
    t1_pred = predictions[:, 0]
    t1_true = targets[:, 0]
    
    ax1.scatter(t1_true, t1_pred, alpha=0.6, s=30)
    
    # Add perfect prediction line
    max_val = max(t1_true.max(), t1_pred.max())
    min_val = min(t1_true.min(), t1_pred.min())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7)
    
    # Calculate R²
    r2_t1 = r2_score(t1_true, t1_pred)
    
    ax1.set_xlabel('Actual T1 (ms)', fontsize=12)
    ax1.set_ylabel('Predicted T1 (ms)', fontsize=12)
    ax1.set_title(f'T1 Coherence Prediction\nR² = {r2_t1:.3f}', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # T2 scatter plot
    ax2 = axes[1]
    t2_pred = predictions[:, 1]
    t2_true = targets[:, 1]
    
    ax2.scatter(t2_true, t2_pred, alpha=0.6, s=30, color='green')
    
    # Add perfect prediction line
    max_val = max(t2_true.max(), t2_pred.max())
    min_val = min(t2_true.min(), t2_pred.min())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7)
    
    # Calculate R²
    r2_t2 = r2_score(t2_true, t2_pred)
    
    ax2.set_xlabel('Actual T2 (ms)', fontsize=12)
    ax2.set_ylabel('Predicted T2 (ms)', fontsize=12)
    ax2.set_title(f'T2 Coherence Prediction\nR² = {r2_t2:.3f}', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Figure saved to: {output_path}")
    return r2_t1, r2_t2

def main():
    # Configuration
    checkpoint_path = "checkpoints/best_model.pth"
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading trained model...")
    model, device = load_model(checkpoint_path)
    
    # Load all data
    print("\nLoading data...")
    
    # Try multiple paths
    data_paths = [
        "../../data/synthetic_devices.csv",
        "data/synthetic_devices.csv",
        "../data/synthetic_devices.csv"
    ]
    
    for path in data_paths:
        if os.path.exists(path):
            print(f"Found data at: {path}")
            synthetic_data = pd.read_csv(path)
            break
    
    published_paths = [
        "../../data/published_devices.csv",
        "data/published_devices.csv",
        "../data/published_devices.csv"
    ]
    
    for path in published_paths:
        if os.path.exists(path):
            print(f"Found published data at: {path}")
            published_data = pd.read_csv(path)
            break
    
    # Create datasets
    synthetic_dataset = TopologicalQubitDataset(synthetic_data)
    published_dataset = TopologicalQubitDataset(published_data)
    
    # Create data loaders
    synthetic_loader = DataLoader(synthetic_dataset, batch_size=32, shuffle=False)
    published_loader = DataLoader(published_dataset, batch_size=32, shuffle=False)
    
    # Generate predictions
    print("\nGenerating predictions...")
    
    # Synthetic data predictions
    synth_pred, synth_true, _ = generate_predictions(model, synthetic_loader, device)
    
    # Published data predictions
    pub_pred, pub_true, _ = generate_predictions(model, published_loader, device)
    
    # Calculate metrics
    print("\nCalculating metrics...")
    synth_metrics = calculate_metrics(synth_pred, synth_true)
    pub_metrics = calculate_metrics(pub_pred, pub_true)
    
    # Print results
    print("\n" + "="*50)
    print("SYNTHETIC DATA METRICS")
    print("="*50)
    for key, value in synth_metrics.items():
        print(f"{key:20s}: {value:.4f}")
    
    print("\n" + "="*50)
    print("PUBLISHED DATA METRICS")
    print("="*50)
    for key, value in pub_metrics.items():
        print(f"{key:20s}: {value:.4f}")
    
    # Create Figure 4: Coherence scatter plot
    print("\nCreating coherence scatter plot...")
    figure_path = "../../results/figures/fig4_coherence_scatter.png"
    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    
    r2_t1, r2_t2 = create_coherence_scatter_plot(pub_pred, pub_true, figure_path)
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'Dataset': ['Synthetic', 'Published'],
        'T1_R2': [synth_metrics['T1_r2'], pub_metrics['T1_r2']],
        'T2_R2': [synth_metrics['T2_r2'], pub_metrics['T2_r2']],
        'T1_RMSE': [synth_metrics['T1_rmse'], pub_metrics['T1_rmse']],
        'T2_RMSE': [synth_metrics['T2_rmse'], pub_metrics['T2_rmse']],
        'Topological_Accuracy': [synth_metrics['topological_accuracy'], pub_metrics['topological_accuracy']]
    })
    
    metrics_path = os.path.join(output_dir, "cpn_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to: {metrics_path}")
    
    # Save predictions for analysis
    predictions_df = pd.DataFrame({
        'T1_true': pub_true[:, 0],
        'T1_pred': pub_pred[:, 0],
        'T2_true': pub_true[:, 1],
        'T2_pred': pub_pred[:, 1],
        'gap_true': pub_true[:, 2],
        'gap_pred': pub_pred[:, 2],
        'topological_true': pub_true[:, 3],
        'topological_pred': pub_pred[:, 3]
    })
    
    predictions_path = os.path.join(output_dir, "predictions.csv")
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Predictions saved to: {predictions_path}")
    
    # Check if targets achieved
    print("\n" + "="*50)
    print("TARGET ACHIEVEMENT CHECK")
    print("="*50)
    
    targets_met = True
    if pub_metrics['T1_r2'] > 0.85:
        print(f"✅ T1 R²: {pub_metrics['T1_r2']:.4f} > 0.85")
    else:
        print(f"❌ T1 R²: {pub_metrics['T1_r2']:.4f} < 0.85")
        targets_met = False
    
    if pub_metrics['T2_r2'] > 0.85:
        print(f"✅ T2 R²: {pub_metrics['T2_r2']:.4f} > 0.85")
    else:
        print(f"❌ T2 R²: {pub_metrics['T2_r2']:.4f} < 0.85")
        targets_met = False
    
    if pub_metrics['topological_accuracy'] > 0.90:
        print(f"✅ Topological accuracy: {pub_metrics['topological_accuracy']:.4f} > 0.90")
    else:
        print(f"❌ Topological accuracy: {pub_metrics['topological_accuracy']:.4f} < 0.90")
        targets_met = False
    
    if targets_met:
        print("\n✅ ALL TARGETS ACHIEVED!")
    else:
        print("\n❌ SOME TARGETS NOT ACHIEVED")

if __name__ == "__main__":
    main()
