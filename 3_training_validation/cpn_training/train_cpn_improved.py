#!/usr/bin/env python3
"""
Improved CPN Training Script - With proper normalization and validation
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
from sklearn.metrics import r2_score, mean_squared_error

# Import the normalized data loader and wrapper
from data_loader_normalized import NormalizedTopologicalQubitDataset, collate_fn_normalized
from cpn_wrapper import CPNWrapper

class ImprovedCPNTrainer:
    """Improved trainer with better validation and logging"""
    
    def __init__(self, config=None):
        self.config = config or self.get_default_config()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.setup_directories()
        self.setup_logging()
        
    def get_default_config(self):
        """Get default configuration"""
        return {
            'batch_size': 16,
            'learning_rate': 1e-3,
            'epochs': 100,
            'early_stopping_patience': 20,
            'weight_decay': 0.001,
            'gradient_clip': 1.0,
            'checkpoint_dir': 'checkpoints_improved',
            'log_dir': 'logs_improved',
            'results_dir': 'results_improved'
        }
    
    def setup_directories(self):
        """Create necessary directories"""
        for dir_name in [self.config['checkpoint_dir'], self.config['log_dir'], self.config['results_dir']]:
            os.makedirs(dir_name, exist_ok=True)
    
    def setup_logging(self):
        """Setup logging"""
        self.log_file = os.path.join(self.config['log_dir'], 'training.log')
        self.metrics_file = os.path.join(self.config['log_dir'], 'metrics.csv')
        
        # Initialize metrics file
        pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'train_r2_t1', 'train_r2_t2',
                             'val_r2_t1', 'val_r2_t2', 'lr', 'epoch_time']).to_csv(self.metrics_file, index=False)
    
    def log(self, message):
        """Log message to file and console"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        
        with open(self.log_file, 'a') as f:
            f.write(log_message + '\n')
    
    def load_data(self):
        """Load and split data"""
        self.log("Loading data...")
        
        # Load synthetic data for training/validation
        synth_path = "../../data/synthetic_devices.csv"
        if not os.path.exists(synth_path):
            raise FileNotFoundError(f"Synthetic data not found: {synth_path}")
        
        # Load published data for testing
        pub_path = "../../data/published_devices.csv"
        if not os.path.exists(pub_path):
            self.log("Warning: Published data not found, will use validation split for testing")
            pub_path = None
        
        # Create datasets
        train_val_dataset = NormalizedTopologicalQubitDataset(synth_path)
        self.log(f"Synthetic dataset: {len(train_val_dataset)} samples")
        
        # Split: 70% train, 15% validation, 15% test (from synthetic)
        train_size = int(0.7 * len(train_val_dataset))
        val_size = int(0.15 * len(train_val_dataset))
        test_size = len(train_val_dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            train_val_dataset, [train_size, val_size, test_size]
        )
        
        self.log(f"Training set: {len(train_dataset)} samples")
        self.log(f"Validation set: {len(val_dataset)} samples")
        self.log(f"Test set (synthetic): {len(test_dataset)} samples")
        
        # Load published test data if available
        if pub_path:
            published_dataset = NormalizedTopologicalQubitDataset(pub_path)
            self.log(f"Published test set: {len(published_dataset)} samples")
            self.test_dataset = published_dataset
        else:
            self.test_dataset = test_dataset
        
        # Create data loaders
        self.train_loader = DataLoader(train_dataset, batch_size=self.config['batch_size'],
                                      shuffle=True, collate_fn=collate_fn_normalized)
        self.val_loader = DataLoader(val_dataset, batch_size=self.config['batch_size'],
                                    shuffle=False, collate_fn=collate_fn_normalized)
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.config['batch_size'],
                                     shuffle=False, collate_fn=collate_fn_normalized)
        
        return train_dataset, val_dataset, self.test_dataset
    
    def denormalize_predictions(self, predictions_norm, targets_norm=None):
        """Denormalize predictions back to original scale"""
        # This would use the normalization stats to convert back
        # For now, just return normalized values
        return predictions_norm
    
    def calculate_metrics(self, predictions, targets, prefix=""):
        """Calculate comprehensive metrics"""
        predictions_np = predictions.cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        metrics = {}
        
        # For each output dimension
        for i, name in enumerate(['T1', 'T2', 'gap', 'topological']):
            pred = predictions_np[:, i]
            true = targets_np[:, i]
            
            if name in ['T1', 'T2', 'gap']:  # Regression
                try:
                    metrics[f'{prefix}{name}_r2'] = r2_score(true, pred)
                    metrics[f'{prefix}{name}_rmse'] = np.sqrt(mean_squared_error(true, pred))
                    metrics[f'{prefix}{name}_mae'] = np.mean(np.abs(true - pred))
                except:
                    metrics[f'{prefix}{name}_r2'] = 0.0
                    metrics[f'{prefix}{name}_rmse'] = 0.0
                    metrics[f'{prefix}{name}_mae'] = 0.0
            else:  # Classification
                pred_binary = (pred > 0.5).astype(int)
                true_binary = (true > 0.5).astype(int)
                accuracy = np.mean(pred_binary == true_binary)
                metrics[f'{prefix}{name}_accuracy'] = accuracy
        
        return metrics
    
    def train_epoch(self, model, optimizer, criterion):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        batch_count = 0
        
        all_predictions = []
        all_targets = []
        
        for batch in self.train_loader:
            batch = batch.to(self.device)
            
            # Forward pass
            predictions = model(batch)
            targets = batch.y.view(-1, 4)
            
            # Calculate loss
            loss = criterion(predictions, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.config['gradient_clip'])
            
            optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
            
            # Store for metrics
            all_predictions.append(predictions.detach().cpu())
            all_targets.append(targets.detach().cpu())
        
        # Calculate epoch metrics
        avg_loss = total_loss / batch_count if batch_count > 0 else 0
        
        if all_predictions:
            all_pred = torch.cat(all_predictions, dim=0)
            all_targ = torch.cat(all_targets, dim=0)
            train_metrics = self.calculate_metrics(all_pred, all_targ, "train_")
        else:
            train_metrics = {}
        
        return avg_loss, train_metrics
    
    def validate(self, model, criterion, dataloader, prefix="val"):
        """Validate model"""
        model.eval()
        total_loss = 0
        batch_count = 0
        
        all_predictions = []
        all_targets = []
        all_original_targets = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                
                # Forward pass
                predictions = model(batch)
                targets = batch.y.view(-1, 4)
                
                # Calculate loss
                loss = criterion(predictions, targets)
                
                total_loss += loss.item()
                batch_count += 1
                
                # Store for metrics
                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())
                
                # Store original targets if available
                if hasattr(batch, 'original_targets'):
                    all_original_targets.append(batch.original_targets.cpu())
        
        # Calculate metrics
        avg_loss = total_loss / batch_count if batch_count > 0 else 0
        
        if all_predictions:
            all_pred = torch.cat(all_predictions, dim=0)
            all_targ = torch.cat(all_targets, dim=0)
            val_metrics = self.calculate_metrics(all_pred, all_targ, f"{prefix}_")
        else:
            val_metrics = {}
        
        return avg_loss, val_metrics, all_pred, all_targ
    
    def train(self):
        """Main training loop"""
        self.log("="*60)
        self.log("Starting Improved CPN Training")
        self.log("="*60)
        
        # Load data
        self.load_data()
        
        # Initialize model
        model = CPNWrapper().to(self.device)
        self.log(f"Model initialized on {self.device}")
        self.log(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(model.parameters(), lr=self.config['learning_rate'],
                              weight_decay=self.config['weight_decay'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                        factor=0.5, patience=5, verbose=True)
        
        # Training state
        best_val_r2 = -float('inf')
        best_epoch = 0
        patience_counter = 0
        
        # Training loop
        for epoch in range(self.config['epochs']):
            epoch_start = time.time()
            
            # Training
            train_loss, train_metrics = self.train_epoch(model, optimizer, criterion)
            
            # Validation
            val_loss, val_metrics, val_pred, val_targ = self.validate(model, criterion, self.val_loader)
            
            # Calculate combined R² (average of T1 and T2)
            val_r2_avg = (val_metrics.get('val_T1_r2', 0) + val_metrics.get('val_T2_r2', 0)) / 2
            
            # Update learning rate
            scheduler.step(val_r2_avg)
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start
            
            # Log progress
            self.log(f"Epoch {epoch+1:3d}/{self.config['epochs']}: "
                    f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                    f"Val R²(T1): {val_metrics.get('val_T1_r2', 0):.4f}, "
                    f"Val R²(T2): {val_metrics.get('val_T2_r2', 0):.4f}, "
                    f"Time: {epoch_time:.1f}s")
            
            # Save metrics
            metrics_row = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_r2_t1': train_metrics.get('train_T1_r2', 0),
                'train_r2_t2': train_metrics.get('train_T2_r2', 0),
                'val_r2_t1': val_metrics.get('val_T1_r2', 0),
                'val_r2_t2': val_metrics.get('val_T2_r2', 0),
                'lr': optimizer.param_groups[0]['lr'],
                'epoch_time': epoch_time
            }
            
            metrics_df = pd.DataFrame([metrics_row])
            metrics_df.to_csv(self.metrics_file, mode='a', header=False, index=False)
            
            # Save checkpoint if best model
            if val_r2_avg > best_val_r2:
                best_val_r2 = val_r2_avg
                best_epoch = epoch + 1
                patience_counter = 0
                
                checkpoint_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_r2_avg': val_r2_avg,
                    'val_r2_t1': val_metrics.get('val_T1_r2', 0),
                    'val_r2_t2': val_metrics.get('val_T2_r2', 0),
                    'config': self.config,
                    'metrics': val_metrics
                }, checkpoint_path)
                
                self.log(f"  → Saved best model (R² avg: {val_r2_avg:.4f})")
            else:
                patience_counter += 1
            
            # Save regular checkpoint
            if (epoch + 1) % 10 == 0:
                checkpoint_path = os.path.join(self.config['checkpoint_dir'], f'epoch_{epoch+1:03d}.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, checkpoint_path)
            
            # Early stopping
            if patience_counter >= self.config['early_stopping_patience']:
                self.log(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        # Final test
        self.log("\n" + "="*60)
        self.log("Final Testing")
        self.log("="*60)
        
        # Load best model
        best_checkpoint = torch.load(os.path.join(self.config['checkpoint_dir'], 'best_model.pth'),
                                    map_location=self.device)
        model.load_state_dict(best_checkpoint['model_state_dict'])
        
        # Test on test set
        test_loss, test_metrics, test_pred, test_targ = self.validate(model, criterion, self.test_loader, "test_")
        test_r2_avg = (test_metrics.get('test_T1_r2', 0) + test_metrics.get('test_T2_r2', 0)) / 2
        
        self.log(f"Test Loss: {test_loss:.4f}")
        self.log(f"Test R²(T1): {test_metrics.get('test_T1_r2', 0):.4f}")
        self.log(f"Test R²(T2): {test_metrics.get('test_T2_r2', 0):.4f}")
        self.log(f"Test R²(avg): {test_r2_avg:.4f}")
        
        # Save final results
        results = {
            'best_epoch': best_epoch,
            'best_val_r2_avg': best_val_r2,
            'test_r2_avg': test_r2_avg,
            'test_r2_t1': test_metrics.get('test_T1_r2', 0),
            'test_r2_t2': test_metrics.get('test_T2_r2', 0),
            'test_loss': test_loss,
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'training_completed': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        results_path = os.path.join(self.config['results_dir'], 'final_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.log(f"\nResults saved to: {results_path}")
        
        # Create visualization
        self.create_visualization(test_pred, test_targ, best_checkpoint)
        
        # Final assessment
        self.log("\n" + "="*60)
        self.log("FINAL ASSESSMENT")
        self.log("="*60)
        
        if test_r2_avg > 0.85:
            self.log(f"✅ EXCELLENT: Target R² > 0.85 achieved!")
            self.log(f"   Actual R²: {test_r2_avg:.4f}")
        elif test_r2_avg > 0.70:
            self.log(f"⚠️ GOOD: R² > 0.70 achieved")
            self.log(f"   Actual R²: {test_r2_avg:.4f} (target: > 0.85)")
        elif test_r2_avg > 0.50:
            self.log(f"⚠️ MODERATE: R² > 0.50 achieved")
            self.log(f"   Actual R²: {test_r2_avg:.4f} (target: > 0.85)")
        else:
            self.log(f"❌ POOR: R² = {test_r2_avg:.4f} (target: > 0.85)")
        
        return results
    
    def create_visualization(self, predictions, targets, checkpoint):
        """Create visualization of results"""
        try:
            import matplotlib.pyplot as plt
            
            pred_np = predictions.numpy()
            targ_np = targets.numpy()
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # T1 scatter
            axes[0, 0].scatter(targ_np[:, 0], pred_np[:, 0], alpha=0.6, s=20)
            axes[0, 0].plot([targ_np[:, 0].min(), targ_np[:, 0].max()],
                           [targ_np[:, 0].min(), targ_np[:, 0].max()], 'r--')
            axes[0, 0].set_xlabel('Actual T1 (normalized)')
            axes[0, 0].set_ylabel('Predicted T1 (normalized)')
            axes[0, 0].set_title(f'T1 Prediction (R² = {checkpoint.get("val_r2_t1", 0):.3f})')
            axes[0, 0].grid(True, alpha=0.3)
            
            # T2 scatter
            axes[0, 1].scatter(targ_np[:, 1], pred_np[:, 1], alpha=0.6, s=20, color='green')
            axes[0, 1].plot([targ_np[:, 1].min(), targ_np[:, 1].max()],
                           [targ_np[:, 1].min(), targ_np[:, 1].max()], 'r--')
            axes[0, 1].set_xlabel('Actual T2 (normalized)')
            axes[0, 1].set_ylabel('Predicted T2 (normalized)')
            axes[0, 1].set_title(f'T2 Prediction (R² = {checkpoint.get("val_r2_t2", 0):.3f})')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Loss history
            metrics_df = pd.read_csv(self.metrics_file)
            axes[1, 0].plot(metrics_df['epoch'], metrics_df['train_loss'], label='Train Loss')
            axes[1, 0].plot(metrics_df['epoch'], metrics_df['val_loss'], label='Val Loss')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title('Training History')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # R² history
            axes[1, 1].plot(metrics_df['epoch'], metrics_df['val_r2_t1'], label='T1 R²')
            axes[1, 1].plot(metrics_df['epoch'], metrics_df['val_r2_t2'], label='T2 R²')
            axes[1, 1].axhline(y=0.85, color='r', linestyle='--', alpha=0.5, label='Target (0.85)')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('R² Score')
            axes[1, 1].set_title('R² History')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save figure
            fig_path = os.path.join(self.config['results_dir'], 'training_results.png')
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            self.log(f"Visualization saved to: {fig_path}")
            
            # Also save to paper results directory
            paper_fig_path = "../../results/figures/fig4_coherence_scatter.png"
            os.makedirs(os.path.dirname(paper_fig_path), exist_ok=True)
            
            # Create paper-quality figure
            fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # T1 for paper
            ax1.scatter(targ_np[:, 0], pred_np[:, 0], alpha=0.7, s=30, 
                       c=np.abs(targ_np[:, 0] - pred_np[:, 0]), cmap='viridis')
            ax1.plot([targ_np[:, 0].min(), targ_np[:, 0].max()],
                    [targ_np[:, 0].min(), targ_np[:, 0].max()], 'r--', linewidth=2)
            ax1.set_xlabel('Actual T1 (normalized)', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Predicted T1 (normalized)', fontsize=12, fontweight='bold')
            ax1.set_title(f'T1 Coherence Prediction\nR² = {checkpoint.get("val_r2_t1", 0):.3f}', 
                         fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            # T2 for paper
            scatter = ax2.scatter(targ_np[:, 1], pred_np[:, 1], alpha=0.7, s=30,
                                 c=np.abs(targ_np[:, 1] - pred_np[:, 1]), cmap='plasma')
            ax2.plot([targ_np[:, 1].min(), targ_np[:, 1].max()],
                    [targ_np[:, 1].min(), targ_np[:, 1].max()], 'r--', linewidth=2)
            ax2.set_xlabel('Actual T2 (normalized)', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Predicted T2 (normalized)', fontsize=12, fontweight='bold')
            ax2.set_title(f'T2 Coherence Prediction\nR² = {checkpoint.get("val_r2_t2", 0):.3f}', 
                         fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            plt.colorbar(scatter, ax=ax2, label='Absolute Error')
            plt.tight_layout()
            plt.savefig(paper_fig_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.log(f"Paper figure saved to: {paper_fig_path}")
            
        except Exception as e:
            self.log(f"Warning: Could not create visualization: {e}")

def main():
    """Main function"""
    config = {
        'batch_size': 16,
        'learning_rate': 3e-4,
        'epochs': 100,
        'early_stopping_patience': 15,
        'weight_decay': 0.01,
        'gradient_clip': 1.0,
        'checkpoint_dir': 'checkpoints_improved',
        'log_dir': 'logs_improved',
        'results_dir': 'results_improved'
    }
    
    trainer = ImprovedCPNTrainer(config)
    results = trainer.train()
    
    return results

if __name__ == "__main__":
    main()
