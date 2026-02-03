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

# Import the corrected data loader
from data_loader_phase3 import TopologicalQubitDataset, collate_fn

# Import the CPN model from Phase 2
sys.path.append('../../2_model_development/cpn')
from model import CorrectedCPN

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
            
            # Store device IDs
            all_device_ids.extend(range(len(targets)))
    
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
            
            # Avoid division by zero in MAPE
            mask = true != 0
            if np.any(mask):
                metrics[f'{name}_mape'] = np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100
            else:
                metrics[f'{name}_mape'] = 0.0
        else:  # Classification metrics (topological)
            pred_binary = (pred > 0.5).astype(int)
            true_binary = (true > 0.5).astype(int)
            accuracy = np.mean(pred_binary == true_binary)
            metrics[f'{name}_accuracy'] = accuracy
    
    return metrics

def create_coherence_scatter_plot(predictions, targets, output_path):
    """Create Figure 4: Coherence prediction scatter plot"""
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # T1 scatter plot
    ax1 = axes[0]
    t1_pred = predictions[:, 0]
    t1_true = targets[:, 0]
    
    scatter1 = ax1.scatter(t1_true, t1_pred, alpha=0.6, s=30, c=t1_true, cmap='viridis')
    
    # Add perfect prediction line
    max_val = max(t1_true.max(), t1_pred.max())
    min_val = min(t1_true.min(), t1_pred.min())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=2)
    
    # Calculate R²
    r2_t1 = r2_score(t1_true, t1_pred)
    
    ax1.set_xlabel('Actual T1 (ms)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Predicted T1 (ms)', fontsize=12, fontweight='bold')
    ax1.set_title(f'T1 Coherence Prediction\nR² = {r2_t1:.3f}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add colorbar
    plt.colorbar(scatter1, ax=ax1, label='T1 Value (ms)')
    
    # T2 scatter plot
    ax2 = axes[1]
    t2_pred = predictions[:, 1]
    t2_true = targets[:, 1]
    
    scatter2 = ax2.scatter(t2_true, t2_pred, alpha=0.6, s=30, c=t2_true, cmap='plasma')
    
    # Add perfect prediction line
    max_val = max(t2_true.max(), t2_pred.max())
    min_val = min(t2_true.min(), t2_pred.min())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=2)
    
    # Calculate R²
    r2_t2 = r2_score(t2_true, t2_pred)
    
    ax2.set_xlabel('Actual T2 (ms)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Predicted T2 (ms)', fontsize=12, fontweight='bold')
    ax2.set_title(f'T2 Coherence Prediction\nR² = {r2_t2:.3f}', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add colorbar
    plt.colorbar(scatter2, ax=ax2, label='T2 Value (ms)')
    
    plt.tight_layout()
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Figure saved to: {output_path}")
    return r2_t1, r2_t2

def main():
    # Configuration
    checkpoint_path = "checkpoints/best_model.pth"
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        print("Please run training first.")
        return
    
    # Load model
    print("Loading trained model...")
    model, device = load_model(checkpoint_path)
    
    # Load test data (published devices)
    print("\nLoading test data...")
    
    # Try multiple paths
    pub_paths = [
        "../../data/published_devices.csv",
        "../data/published_devices.csv",
        "data/published_devices.csv",
        "../../../data/published_devices.csv"
    ]
    
    pub_data_path = None
    for path in pub_paths:
        if os.path.exists(path):
            pub_data_path = path
            print(f"Found published data at: {path}")
            break
    
    if pub_data_path is None:
        print("Published data not found, using synthetic data for evaluation")
        # Try synthetic data
        synth_paths = [
            "../../data/synthetic_devices.csv",
            "../data/synthetic_devices.csv",
            "data/synthetic_devices.csv"
        ]
        
        for path in synth_paths:
            if os.path.exists(path):
                pub_data_path = path
                print(f"Using synthetic data at: {path}")
                break
    
    if pub_data_path is None:
        raise FileNotFoundError("Could not find any test data")
    
    # Create dataset
    test_dataset = TopologicalQubitDataset(pub_data_path)
    
    # Create data loader
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)
    
    # Generate predictions
    print("\nGenerating predictions...")
    preds, targets, device_ids = generate_predictions(model, test_loader, device)
    
    # Calculate metrics
    print("\nCalculating metrics...")
    metrics = calculate_metrics(preds, targets)
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION METRICS")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key:20s}: {value:.4f}")
    
    # Create Figure 4: Coherence scatter plot
    print("\nCreating coherence scatter plot...")
    figure_dir = "../../results/figures"
    os.makedirs(figure_dir, exist_ok=True)
    
    figure_path = os.path.join(figure_dir, "fig4_coherence_scatter.png")
    
    r2_t1, r2_t2 = create_coherence_scatter_plot(preds, targets, figure_path)
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame([{
        'Dataset': os.path.basename(pub_data_path).replace('.csv', ''),
        'T1_R2': metrics['T1_r2'],
        'T2_R2': metrics['T2_r2'],
        'T1_RMSE': metrics['T1_rmse'],
        'T2_RMSE': metrics['T2_rmse'],
        'Gap_R2': metrics['gap_r2'],
        'Topological_Accuracy': metrics['topological_accuracy'],
        'Num_Samples': len(preds)
    }])
    
    metrics_path = os.path.join(output_dir, "cpn_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to: {metrics_path}")
    
    # Save predictions for analysis
    predictions_df = pd.DataFrame({
        'device_id': device_ids,
        'T1_true': targets[:, 0],
        'T1_pred': preds[:, 0],
        'T2_true': targets[:, 1],
        'T2_pred': preds[:, 1],
        'gap_true': targets[:, 2],
        'gap_pred': preds[:, 2],
        'topological_true': targets[:, 3],
        'topological_pred': preds[:, 3]
    })
    
    predictions_path = os.path.join(output_dir, "predictions.csv")
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Predictions saved to: {predictions_path}")
    
    # Check if targets achieved
    print("\n" + "="*50)
    print("TARGET ACHIEVEMENT CHECK")
    print("="*50)
    
    targets_met = True
    if metrics['T1_r2'] > 0.85:
        print(f"✅ T1 R²: {metrics['T1_r2']:.4f} > 0.85")
    else:
        print(f"❌ T1 R²: {metrics['T1_r2']:.4f} < 0.85")
        targets_met = False
    
    if metrics['T2_r2'] > 0.85:
        print(f"✅ T2 R²: {metrics['T2_r2']:.4f} > 0.85")
    else:
        print(f"❌ T2 R²: {metrics['T2_r2']:.4f} < 0.85")
        targets_met = False
    
    if metrics['topological_accuracy'] > 0.90:
        print(f"✅ Topological accuracy: {metrics['topological_accuracy']:.4f} > 0.90")
    else:
        print(f"❌ Topological accuracy: {metrics['topological_accuracy']:.4f} < 0.90")
        targets_met = False
    
    if targets_met:
        print("\n✅ ALL TARGETS ACHIEVED!")
    else:
        print("\n❌ SOME TARGETS NOT ACHIEVED")
    
    return metrics

if __name__ == "__main__":
    main()
