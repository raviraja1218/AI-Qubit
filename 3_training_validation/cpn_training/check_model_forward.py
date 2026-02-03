import sys
sys.path.append('../../2_model_development/cpn')
from model import CorrectedCPN
import inspect

print("Checking CorrectedCPN forward method signature...")
print(inspect.signature(CorrectedCPN.forward))

# Try to instantiate and see what it expects
model = CorrectedCPN(num_node_features=8, lstm_hidden=64, lstm_layers=2)
print(f"\nModel forward signature:")
try:
    import torch
    import torch_geometric
    
    # Create dummy data
    x = torch.randn(10, 8)  # 10 nodes, 8 features each
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])  # edges
    batch = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # batch indices
    
    print(f"Testing forward pass with:")
    print(f"  x shape: {x.shape}")
    print(f"  edge_index shape: {edge_index.shape}")
    print(f"  batch shape: {batch.shape}")
    
    output = model(x, edge_index, batch)
    print(f"Output shape: {output.shape}")
    print("✅ Forward pass works!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print(f"Error type: {type(e).__name__}")
