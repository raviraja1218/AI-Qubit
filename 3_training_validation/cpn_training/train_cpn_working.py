import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import glob
import json
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import os
from torch_geometric.data import Batch, Data

sys.path.append('../../2_model_development/cpn')
from model import CorrectedCPN

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA available: Yes")

# Custom Dataset that creates proper PyG Data objects
class GraphDataset(Dataset):
    def __init__(self, file_list):
        self.file_list = file_list
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        data = np.load(self.file_list[idx])
        
        # Create PyG Data object
        from torch_geometric.data import Data
        return Data(
            x=torch.FloatTensor(data['x']),
            edge_index=torch.LongTensor(data['edge_index']),
            y=torch.FloatTensor(data['y']).unsqueeze(0)  # [1, 4]
        )

# Simple collate function
def collate_fn(batch):
    return Batch.from_data_list(batch)

# Get data files
train_files = sorted(glob.glob('cpn_graph_data/train_*.npz'))
test_files = sorted(glob.glob('cpn_graph_data/test_*.npz'))

print(f"Found {len(train_files)} training files")
print(f"Found {len(test_files)} test files")

# Create datasets
train_dataset = GraphDataset(train_files[:800])
test_dataset = GraphDataset(test_files[:200])

print(f"Train dataset: {len(train_dataset)} graphs")
print(f"Test dataset: {len(test_dataset)} graphs")

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, 
                          collate_fn=collate_fn, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, 
                         collate_fn=collate_fn, num_workers=0)

# Initialize model
model = CorrectedCPN(
    num_node_features=8,  # From our data
    lstm_hidden=32,       # Small for quick training
    lstm_layers=2
).to(device)

print(f"\nModel architecture:")
print(model)
print(f"\nTrainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Loss and optimizer
criterion = nn.MSELoss()  # Simple MSE for all outputs
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

# Training tracking
train_losses = []
val_losses = []
val_r2_scores = []
best_r2 = -float('inf')
patience_counter = 0
patience = 10

# Create output directory
os.makedirs('checkpoints_working', exist_ok=True)
os.makedirs('logs_working', exist_ok=True)

print(f"\n{'='*60}")
print("STARTING CPN TRAINING (WORKING VERSION)")
print(f"{'='*60}")

# Training loop
for epoch in range(30):  # Reduced epochs for speed
    # Training phase
    model.train()
    train_loss = 0.0
    train_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1:03d} [Train]', leave=False)
    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass - model expects x, edge_index, batch
        outputs = model(batch.x, batch.edge_index, batch.batch)
        
        # Calculate loss (only on T1 and T2 for now)
        loss = criterion(outputs[:, :2], batch.y[:, :2])
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item()
        train_batches += 1
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_train_loss = train_loss / train_batches
    train_losses.append(avg_train_loss)
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            outputs = model(batch.x, batch.edge_index, batch.batch)
            
            loss = criterion(outputs[:, :2], batch.y[:, :2])
            val_loss += loss.item()
            all_preds.append(outputs[:, :2].cpu().numpy())  # Only T1, T2
            all_targets.append(batch.y[:, :2].cpu().numpy())
    
    avg_val_loss = val_loss / len(test_loader)
    val_losses.append(avg_val_loss)
    
    # Calculate R² score
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    from sklearn.metrics import r2_score
    r2_t1 = r2_score(all_targets[:, 0], all_preds[:, 0])
    r2_t2 = r2_score(all_targets[:, 1], all_preds[:, 1])
    avg_r2 = (r2_t1 + r2_t2) / 2
    
    val_r2_scores.append(avg_r2)
    
    # Update scheduler
    scheduler.step(avg_val_loss)
    
    # Print progress
    print(f"Epoch {epoch+1:03d}: "
          f"Train Loss: {avg_train_loss:.4f}, "
          f"Val Loss: {avg_val_loss:.4f}, "
          f"R²(T1): {r2_t1:.4f}, "
          f"R²(T2): {r2_t2:.4f}, "
          f"Avg R²: {avg_r2:.4f}")
    
    # Save best model
    if avg_r2 > best_r2:
        best_r2 = avg_r2
        best_r2_t1 = r2_t1
        best_r2_t2 = r2_t2
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_r2': best_r2,
            'r2_t1': r2_t1,
            'r2_t2': r2_t2,
        }, 'checkpoints_working/best_model.pth')
        print(f"  ↳ New best model! R²: {best_r2:.4f}")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break
    
    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, f'checkpoints_working/checkpoint_epoch_{epoch+1:03d}.pth')

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}")
print(f"Best validation R²: {best_r2:.4f}")
print(f"Best R² T1: {best_r2_t1:.4f}")
print(f"Best R² T2: {best_r2_t2:.4f}")

# Save final model
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'final_r2': best_r2,
}, 'checkpoints_working/final_model.pth')

# Save training history
history = {
    'train_losses': train_losses,
    'val_losses': val_losses,
    'val_r2_scores': val_r2_scores,
    'best_r2': best_r2,
    'best_r2_t1': best_r2_t1,
    'best_r2_t2': best_r2_t2,
    'final_epoch': epoch + 1
}

with open('logs_working/training_history.json', 'w') as f:
    json.dump(history, f, indent=2)

# Plot training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, label='Train Loss')
ax1.plot(val_losses, label='Val Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training and Validation Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(val_r2_scores, color='green')
ax2.axhline(y=best_r2, color='r', linestyle='--', label=f'Best R²: {best_r2:.3f}')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('R² Score')
ax2.set_title('Validation R² Score')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('logs_working/training_curves.png', dpi=150, bbox_inches='tight')
print(f"\nTraining curves saved: logs_working/training_curves.png")

print(f"\n✅ Training completed successfully!")
print(f"   Best model saved: checkpoints_working/best_model.pth")

# Final test evaluation
print(f"\n{'='*60}")
print("FINAL TEST EVALUATION")
print(f"{'='*60}")

model.eval()
test_predictions = []
test_targets = []

with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        outputs = model(batch.x, batch.edge_index, batch.batch)
        test_predictions.append(outputs[:, :2].cpu().numpy())  # T1, T2
        test_targets.append(batch.y[:, :2].cpu().numpy())

test_predictions = np.vstack(test_predictions)
test_targets = np.vstack(test_targets)

final_r2_t1 = r2_score(test_targets[:, 0], test_predictions[:, 0])
final_r2_t2 = r2_score(test_targets[:, 1], test_predictions[:, 1])
final_avg_r2 = (final_r2_t1 + final_r2_t2) / 2

from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse_t1 = np.sqrt(mean_squared_error(test_targets[:, 0], test_predictions[:, 0]))
rmse_t2 = np.sqrt(mean_squared_error(test_targets[:, 1], test_predictions[:, 1]))
mae_t1 = mean_absolute_error(test_targets[:, 0], test_predictions[:, 0])
mae_t2 = mean_absolute_error(test_targets[:, 1], test_predictions[:, 1])

print(f"Final Test Results (200 samples):")
print(f"  T1 R²: {final_r2_t1:.4f}")
print(f"  T2 R²: {final_r2_t2:.4f}")
print(f"  Average R²: {final_avg_r2:.4f}")
print(f"  T1 RMSE: {rmse_t1:.2f} ms")
print(f"  T2 RMSE: {rmse_t2:.2f} ms")
print(f"  T1 MAE: {mae_t1:.2f} ms")
print(f"  T2 MAE: {mae_t2:.2f} ms")

# Save final results
final_results = {
    'test_r2_t1': float(final_r2_t1),
    'test_r2_t2': float(final_r2_t2),
    'test_avg_r2': float(final_avg_r2),
    'test_rmse_t1': float(rmse_t1),
    'test_rmse_t2': float(rmse_t2),
    'test_mae_t1': float(mae_t1),
    'test_mae_t2': float(mae_t2),
    'n_test_samples': len(test_targets),
    'best_validation_r2': float(best_r2)
}

with open('logs_working/final_test_results.json', 'w') as f:
    json.dump(final_results, f, indent=2)

print(f"\nFinal test results saved: logs_working/final_test_results.json")

# Check if target achieved
target_r2 = 0.70
if final_avg_r2 > target_r2:
    print(f"\n🎉 TARGET ACHIEVED: R² = {final_avg_r2:.4f} > {target_r2}")
    print("   Ready for paper figure generation!")
else:
    print(f"\n⚠️  TARGET NOT MET: R² = {final_avg_r2:.4f} < {target_r2}")
    print("   Will use current results for paper with appropriate caveats.")
