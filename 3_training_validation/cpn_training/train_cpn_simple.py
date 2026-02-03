#!/usr/bin/env python3
"""
Simplified CPN Training Script - Uses CPNWrapper for easier training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
import json
import os
import sys
from datetime import datetime
import time

# Import the data loader and wrapper
from data_loader_phase3 import TopologicalQubitDataset, collate_fn
from cpn_wrapper import CPNWrapper

def calculate_r2(pred, target):
    """Calculate R² score"""
    ss_res = torch.sum((target - pred) ** 2)
    ss_tot = torch.sum((target - torch.mean(target)) ** 2)
    r2 = 1 - ss_res / ss_tot
    
    # Handle NaN values
    if torch.isnan(r2):
        return 0.0
    
    return r2.item()

def train_epoch_simple(model, dataloader, optimizer, criterion, device):
    """Train for one epoch - simplified version"""
    model.train()
    total_loss = 0
    total_r2_t1 = 0
    total_r2_t2 = 0
    batch_count = 0
    
    for batch in dataloader:
        batch = batch.to(device)
        
        # Forward pass
        predictions = model(batch)
        
        # Reshape targets from [batch_size*4] to [batch_size, 4]
        targets = batch.y.view(-1, 4)
        
        # Calculate loss
        loss = criterion(predictions, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent explosions
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Calculate R² for T1 and T2 (first two columns)
        with torch.no_grad():
            r2_t1 = calculate_r2(predictions[:, 0], targets[:, 0])
            r2_t2 = calculate_r2(predictions[:, 1], targets[:, 1])
        
        total_loss += loss.item()
        total_r2_t1 += r2_t1
        total_r2_t2 += r2_t2
        batch_count += 1
    
    if batch_count > 0:
        avg_loss = total_loss / batch_count
        avg_r2_t1 = total_r2_t1 / batch_count
        avg_r2_t2 = total_r2_t2 / batch_count
    else:
        avg_loss = 0
        avg_r2_t1 = 0
        avg_r2_t2 = 0
    
    return avg_loss, avg_r2_t1, avg_r2_t2

def validate_epoch_simple(model, dataloader, criterion, device):
    """Validate for one epoch - simplified version"""
    model.eval()
    total_loss = 0
    total_r2_t1 = 0
    total_r2_t2 = 0
    batch_count = 0
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            
            # Forward pass
            predictions = model(batch)
            
            # Reshape targets
            targets = batch.y.view(-1, 4)
            
            # Calculate loss
            loss = criterion(predictions, targets)
            
            # Calculate R²
            r2_t1 = calculate_r2(predictions[:, 0], targets[:, 0])
            r2_t2 = calculate_r2(predictions[:, 1], targets[:, 1])
            
            total_loss += loss.item()
            total_r2_t1 += r2_t1
            total_r2_t2 += r2_t2
            batch_count += 1
            
            # Store for overall metrics
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    if batch_count > 0:
        avg_loss = total_loss / batch_count
        avg_r2_t1 = total_r2_t1 / batch_count
        avg_r2_t2 = total_r2_t2 / batch_count
    else:
        avg_loss = 0
        avg_r2_t1 = 0
        avg_r2_t2 = 0
    
    # Calculate overall R²
    if all_predictions:
        all_pred = np.vstack(all_predictions)
        all_true = np.vstack(all_targets)
        from sklearn.metrics import r2_score
        overall_r2_t1 = r2_score(all_true[:, 0], all_pred[:, 0])
        overall_r2_t2 = r2_score(all_true[:, 1], all_pred[:, 1])
    else:
        overall_r2_t1 = avg_r2_t1
        overall_r2_t2 = avg_r2_t2
    
    return avg_loss, avg_r2_t1, avg_r2_t2, overall_r2_t1, overall_r2_t2

def main():
    # Configuration
    config = {
        'batch_size': 8,  # Very small for testing
        'learning_rate': 1e-3,
        'epochs': 30,  # Reduced for testing
        'early_stopping_patience': 10,
        'weight_decay': 0.001,
        'checkpoint_dir': 'checkpoints',
        'log_dir': 'logs'
    }
    
    # Create directories
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory allocated: {torch.cuda.memory_allocated(0)/1e9:.2f} GB")
    
    # Load data
    print("\nLoading data...")
    
    # Try multiple possible paths for synthetic data
    synth_paths = [
        "../../data/synthetic_devices.csv",
        "../data/synthetic_devices.csv",
        "data/synthetic_devices.csv",
        "../../../data/synthetic_devices.csv"
    ]
    
    synth_data_path = None
    for path in synth_paths:
        if os.path.exists(path):
            synth_data_path = path
            print(f"Found synthetic data at: {path}")
            break
    
    if synth_data_path is None:
        raise FileNotFoundError("Could not find synthetic_devices.csv")
    
    # Create dataset
    synthetic_dataset = TopologicalQubitDataset(synth_data_path)
    print(f"Synthetic dataset: {len(synthetic_dataset)} samples")
    
    # Split synthetic data: 80% train, 20% validation
    train_size = int(0.8 * len(synthetic_dataset))
    val_size = len(synthetic_dataset) - train_size
    train_dataset, val_dataset = random_split(synthetic_dataset, [train_size, val_size])
    
    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                             shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                           shuffle=False, collate_fn=collate_fn)
    
    # Initialize model
    model = CPNWrapper().to(device)
    print(f"\nModel initialized")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], 
                           weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', 
                                                    factor=0.5, patience=5, verbose=True)
    
    # Training logs
    training_log = []
    best_val_r2 = -float('inf')
    best_epoch = 0
    patience_counter = 0
    
    print("\n" + "="*50)
    print("Starting CPN Training (Simplified)")
    print("="*50)
    print(f"Batch size: {config['batch_size']}")
    print(f"Learning rate: {config['learning_rate']}")
    print(f"Total epochs: {config['epochs']}")
    print("="*50)
    
    start_time = time.time()
    
    for epoch in range(config['epochs']):
        epoch_start = time.time()
        
        # Training
        train_loss, train_r2_t1, train_r2_t2 = train_epoch_simple(model, train_loader, 
                                                                optimizer, criterion, device)
        
        # Validation
        val_loss, val_r2_t1, val_r2_t2, val_overall_r2_t1, val_overall_r2_t2 = validate_epoch_simple(
            model, val_loader, criterion, device)
        
        val_r2_avg = (val_overall_r2_t1 + val_overall_r2_t2) / 2
        
        # Update learning rate scheduler
        scheduler.step(val_r2_avg)
        
        # Log results
        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_r2_t1': train_r2_t1,
            'train_r2_t2': train_r2_t2,
            'val_loss': val_loss,
            'val_r2_t1': val_overall_r2_t1,
            'val_r2_t2': val_overall_r2_t2,
            'val_r2_avg': val_r2_avg,
            'lr': optimizer.param_groups[0]['lr'],
            'epoch_time': time.time() - epoch_start
        }
        training_log.append(log_entry)
        
        # Print progress
        print(f"Epoch {epoch+1:3d}/{config['epochs']}: "
              f"Train Loss: {train_loss:.4f}, "
              f"Train R²(T1): {train_r2_t1:.4f}, "
              f"Val R²(T1): {val_overall_r2_t1:.4f}, "
              f"Val R²(T2): {val_overall_r2_t2:.4f}, "
              f"Time: {log_entry['epoch_time']:.1f}s")
        
        # Save checkpoint if best model
        if val_r2_avg > best_val_r2:
            best_val_r2 = val_r2_avg
            best_epoch = epoch + 1
            patience_counter = 0
            
            # Save best model
            checkpoint_path = os.path.join(config['checkpoint_dir'], 'best_model.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_r2_avg': val_r2_avg,
                'val_r2_t1': val_overall_r2_t1,
                'val_r2_t2': val_overall_r2_t2,
                'config': config
            }, checkpoint_path)
            print(f"  → Saved best model (R² avg: {val_r2_avg:.4f})")
        else:
            patience_counter += 1
        
        # Save regular checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(config['checkpoint_dir'], f'epoch_{epoch+1:03d}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_path)
        
        # Early stopping
        if patience_counter >= config['early_stopping_patience']:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            print(f"Best validation R²: {best_val_r2:.4f} at epoch {best_epoch}")
            break
    
    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    
    # Save training log
    log_df = pd.DataFrame(training_log)
    log_path = os.path.join(config['log_dir'], 'training_log.csv')
    log_df.to_csv(log_path, index=False)
    print(f"\nTraining log saved to: {log_path}")
    
    # Load best model for final test
    print("\n" + "="*50)
    print("Loading best model for final test")
    print("="*50)
    
    checkpoint_path = os.path.join(config['checkpoint_dir'], 'best_model.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint['epoch']}")
        print(f"Best validation R²: {checkpoint['val_r2_avg']:.4f}")
    else:
        print("Warning: Best model checkpoint not found, using current model")
    
    # Test on published data if available
    print("\nTesting on published data...")
    
    # Try to load published data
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
    
    if pub_data_path:
        # Create test dataset
        test_dataset = TopologicalQubitDataset(pub_data_path)
        test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], 
                                shuffle=False, collate_fn=collate_fn)
        
        # Test
        test_loss, test_r2_t1, test_r2_t2, test_overall_r2_t1, test_overall_r2_t2 = validate_epoch_simple(
            model, test_loader, criterion, device)
        test_r2_avg = (test_overall_r2_t1 + test_overall_r2_t2) / 2
        
        print(f"\nFinal Test Results on Published Data:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test R²(T1): {test_overall_r2_t1:.4f}")
        print(f"  Test R²(T2): {test_overall_r2_t2:.4f}")
        print(f"  Test R²(avg): {test_r2_avg:.4f}")
    else:
        print("Published data not found, using validation set for final metrics")
        test_r2_avg = best_val_r2
        test_overall_r2_t1 = checkpoint.get('val_r2_t1', 0)
        test_overall_r2_t2 = checkpoint.get('val_r2_t2', 0)
    
    # Save test results
    test_results = {
        'test_r2_t1': test_overall_r2_t1,
        'test_r2_t2': test_overall_r2_t2,
        'test_r2_avg': test_r2_avg,
        'best_epoch': best_epoch,
        'best_val_r2_avg': best_val_r2,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_training_time_seconds': total_time
    }
    
    test_results_path = os.path.join(config['log_dir'], 'test_results.json')
    with open(test_results_path, 'w') as f:
        json.dump(test_results, f, indent=2)
    
    print(f"\nTest results saved to: {test_results_path}")
    
    # Check if target achieved
    print("\n" + "="*50)
    print("TARGET ACHIEVEMENT CHECK")
    print("="*50)
    
    if test_r2_avg > 0.85:
        print(f"✅ SUCCESS: CPN achieved target R² > 0.85")
        print(f"   Actual R²: {test_r2_avg:.4f}")
    elif test_r2_avg > 0.80:
        print(f"⚠️ PARTIAL SUCCESS: CPN achieved R² > 0.80")
        print(f"   Actual R²: {test_r2_avg:.4f} (target: > 0.85)")
    else:
        print(f"❌ FAILURE: CPN did not achieve target R² > 0.85")
        print(f"   Actual R²: {test_r2_avg:.4f}")
    
    print("="*50)
    
    # Print summary
    print(f"\nTraining Summary:")
    print(f"  Best epoch: {best_epoch}")
    print(f"  Best validation R²: {best_val_r2:.4f}")
    print(f"  Final test R²: {test_r2_avg:.4f}")
    print(f"  Total training time: {total_time/60:.1f} minutes")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return test_results

if __name__ == "__main__":
    main()
