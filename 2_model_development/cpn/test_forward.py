import torch
import torch.nn as nn
from model import CPN
from data_loader import TopologicalQubitDataset

def test_cpn_forward_backward():
    """Test CPN forward and backward passes"""
    print("Testing CPN forward and backward passes...")
    
    # Create model
    model = CPN(input_features=14, output_features=4)
    
    # Create test dataset
    dataset = TopologicalQubitDataset()
    
    # Get a batch with graph structure
    features, targets, edge_index = dataset.get_batch_with_graph(batch_size=32)
    
    # Test forward pass
    print(f"Input features shape: {features.shape}")
    print(f"Edge index shape: {edge_index.shape}")
    
    outputs = model(features, edge_index, seq_length=10)
    print(f"Output shape: {outputs.shape}")
    
    # Check output dimensions
    assert outputs.shape == (32, 4), f"Expected output shape (32, 4), got {outputs.shape}"
    
    # Test backward pass
    criterion = nn.MSELoss()
    loss = criterion(outputs, targets)
    loss.backward()
    
    # Check gradients
    has_gradients = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_gradients = True
            break
    
    print("\n" + "="*50)
    print("FORWARD PASS TEST RESULTS:")
    print("="*50)
    print(f"✓ Model forward pass works")
    print(f"✓ Output shape correct: {outputs.shape}")
    print(f"✓ Loss computed: {loss.item():.4f}")
    print(f"✓ Gradients computed: {has_gradients}")
    print("="*50)
    
    if outputs.shape == (32, 4) and has_gradients:
        print("\n✅ CPN FORWARD/BACKWARD TEST: PASSED")
        return True
    else:
        print("\n❌ CPN FORWARD/BACKWARD TEST: FAILED")
        return False

def test_model_parameters():
    """Test model parameter counts"""
    model = CPN()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Parameter Count:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Expected: ~2.1M parameters
    if 1_900_000 < total_params < 2_300_000:
        print("✅ Parameter count within expected range (≈2.1M)")
        return True
    else:
        print(f"⚠️ Parameter count {total_params:,} outside expected range")
        return False

if __name__ == "__main__":
    print("="*60)
    print("CPN MODEL TEST SUITE")
    print("="*60)
    
    # Run tests
    forward_test = test_cpn_forward_backward()
    param_test = test_model_parameters()
    
    print("\n" + "="*60)
    print("FINAL TEST SUMMARY")
    print("="*60)
    
    if forward_test and param_test:
        print("✅ ALL TESTS PASSED - CPN ready for training")
        # Create success marker
        with open("forward_test_passed.flag", "w") as f:
            f.write("CPN forward/backward test passed successfully\n")
    else:
        print("❌ SOME TESTS FAILED - Check implementation")
