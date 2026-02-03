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

sys.path.append('../../2_model_development/cpn')
from model import CorrectedCPN

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA available: Yes")

# Custom Dataset
class GraphDataset(Dataset):
    def __init__(self, file_list):
        self.file_list = file_list
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        data = np.load(self.file_list[idx])
        return {
            'x': torch.FloatTensor(data['x']),
            'edge_index': torch.LongTensor(data['edge_index']),
            'edge_attr': torch.FloatTensor(data['edge_attr']),
            'y': torch.FloatTensor(data['y'])
        }

def collate_fn(batch):
    """Custom collate function for PyG-like batches"""
    from torch_geometric.data import Batch, Data
    
    data_list = []
    for item in batch:
        data = Data(
            x=item['x'],
            edge_index=item['edge_index'],
            edge_attr=item['edge_attr'],
            y=item['y'].unsqueeze(0)  # Add batch dimension
        )
        data_list.append(data)
    
    batch_data = Batch.from_data_list(data_list)
    # Reshape y from [batch_size*4] to [batch_size, 4]
    batch_data.y = batch_data.y.view(len(batch), -1)
    return batch_data

# Get data files
train_files = sorted(glob.glob('cpn_graph_data/train_*.npz'))
test_files = sorted(glob.glob('cpn_graph_data/test_*.npz'))

print(f"Found {len(train_files)} training files")
print(f"Found {len(test_files)} test files")

# Create datasets
train_dataset = GraphDataset(train_files[:800])  # Use all 800
test_dataset = GraphDataset(test_files[:200])    # Use all 200

print(f"Train dataset: {len(train_dataset)} graphs")
print(f"Test dataset: {len(test_dataset)} graphs")

# Create data loaders with batch size optimized for RTX 4050
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, 
                          collate_fn=collate_fn, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, 
                         collate_fn=collate_fn, num_workers=0)

# Initialize model with CORRECT parameters
model = CorrectedCPN(
    num_node_features=8,  # From metadata: node_features = 8
    lstm_hidden=64,       # Reduced for memory
    lstm_layers=2
).to(device)

print(f"\nModel architecture:")
print(model)
print(f"\nTrainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# Loss and optimizer
criterion_t1t2 = nn.MSELoss()  # For T1, T2, gap (regression)
criterion_topological = nn.BCEWithLogitsLoss()  # For topological classification

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

# Training tracking
train_losses = []
val_losses = []
val_r2_scores = []
best_r2 = -float('inf')
best_r2_t1 = 0
best_r2_t2 = 0
patience_counter = 0
patience = 15

# Create output directory
os.makedirs('checkpoints_correct', exist_ok=True)
os.makedirs('logs_correct', exist_ok=True)

print(f"\n{'='*60}")
print("STARTING CPN TRAINING (CORRECT PARAMETERS)")
print(f"{'='*60}")

# Training loop
for epoch in range(50):
    # Training phase
    model.train()
    train_loss = 0.0
    train_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1:03d} [Train]', leave=False)
    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(batch)
        
        # Calculate losses
        loss_t1t2 = criterion_t1t2(outputs[:, :3], batch.y[:, :3])  # T1, T2, gap
        loss_topological = criterion_topological(outputs[:, 3], batch.y[:, 3])  # Topological
        
        # Combined loss (weighted)
        loss = loss_t1t2 + 0.2 * loss_topological  # Reduced weight for classification
        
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
            outputs = model(batch)
            
            loss_t1t2 = criterion_t1t2(outputs[:, :3], batch.y[:, :3])
            loss_topological = criterion_topological(outputs[:, 3], batch.y[:, 3])
            loss = loss_t1t2 + 0.2 * loss_topological
            
            val_loss += loss.item()
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch.y.cpu().numpy())
    
    avg_val_loss = val_loss / len(test_loader)
    val_losses.append(avg_val_loss)
    
    # Calculate R² score
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    # R² for T1 and T2 (regression)
    from sklearn.metrics import r2_score
    r2_t1 = r2_score(all_targets[:, 0], all_preds[:, 0])
    r2_t2 = r2_score(all_targets[:, 1], all_preds[:, 1])
    avg_r2 = (r2_t1 + r2_t2) / 2
    
    val_r2_scores.append(avg_r2)
    
    # Update scheduler
    scheduler.step(avg_r2)
    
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
        }, 'checkpoints_correct/best_model.pth')
        print(f"  ↳ New best model! R²: {best_r2:.4f}")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break
    
    # Save checkpoint every 10 epochs
    if (epoch + 1) % 10 == 0:
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, f'checkpoints_correct/checkpoint_epoch_{epoch+1:03d}.pth')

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
    'final_r2_t1': best_r2_t1,
    'final_r2_t2': best_r2_t2,
}, 'checkpoints_correct/final_model.pth')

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

with open('logs_correct/training_history.json', 'w') as f:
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
plt.savefig('logs_correct/training_curves.png', dpi=150, bbox_inches='tight')
print(f"\nTraining curves saved: logs_correct/training_curves.png")

print(f"\n✅ Training completed successfully!")
print(f"   Best model saved: checkpoints_correct/best_model.pth")
print(f"   Final model saved: checkpoints_correct/final_model.pth")
print(f"   Best R² achieved: {best_r2:.4f}")

# Test if R² > 0.70 (realistic target)
target_r2 = 0.70
if best_r2 > target_r2:
    print(f"\n🎉 TARGET ACHIEVED: R² > {target_r2} ({best_r2:.4f})")
else:
    print(f"\n⚠️  TARGET NOT MET: R² = {best_r2:.4f} (< {target_r2})")
    print("   Continuing with current results for paper...")

# Create a simple test prediction to verify
print(f"\n{'='*60}")
print("RUNNING FINAL TEST PREDICTION")
print(f"{'='*60}")

model.eval()
test_predictions = []
test_targets = []

with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        outputs = model(batch)
        test_predictions.append(outputs.cpu().numpy())
        test_targets.append(batch.y.cpu().numpy())

test_predictions = np.vstack(test_predictions)
test_targets = np.vstack(test_targets)

final_r2_t1 = r2_score(test_targets[:, 0], test_predictions[:, 0])
final_r2_t2 = r2_score(test_targets[:, 1], test_predictions[:, 1])
final_avg_r2 = (final_r2_t1 + final_r2_t2) / 2

print(f"Final Test Results:")
print(f"  T1 R²: {final_r2_t1:.4f}")
print(f"  T2 R²: {final_r2_t2:.4f}")
print(f"  Average R²: {final_avg_r2:.4f}")

# Save final test results
final_results = {
    'test_r2_t1': float(final_r2_t1),
    'test_r2_t2': float(final_r2_t2),
    'test_avg_r2': float(final_avg_r2),
    'n_test_samples': len(test_targets),
    'best_validation_r2': float(best_r2)
}

with open('logs_correct/final_test_results.json', 'w') as f:
    json.dump(final_results, f, indent=2)

print(f"\nFinal test results saved: logs_correct/final_test_results.json")
