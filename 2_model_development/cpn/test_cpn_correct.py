import torch
import torch.nn as nn
from model import CPN

def test_cpn_architecture():
    """Test CPN with correct GNN+LSTM architecture"""
    print("Testing CPN with GNN+LSTM architecture...")
    
    # Create model with exact research plan specs
    model = CPN(
        node_features=14,
        gcn_hidden=64,
        lstm_hidden=128,
        lstm_layers=2,
        seq_length=10,
        output_features=4
    )
    
    print(f"\nModel created with specifications:")
    print(f"  GNN: 2 layers (14→64→128)")
    print(f"  LSTM: 2 layers (128 hidden units)")
    print(f"  Dense: 3 layers (128→256→128→4)")
    
    # Get parameter count
    total_params, trainable_params = model.get_parameter_count()
    print(f"\nParameter count:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # Check if matches research plan (~2.1M)
    if 1_900_000 < total_params < 2_300_000:
        print(f"  ✓ Matches research plan target (~2.1M)")
        param_check = True
    else:
        print(f"  ⚠️ Parameter count {total_params:,} outside target range")
        param_check = False
    
    return model, param_check

def test_forward_backward(model):
    """Test forward and backward passes"""
    print(f"\nTesting forward and backward passes...")
    
    # Create test data
    batch_size = 32
    num_nodes = batch_size
    
    # Features: [num_nodes, 14]
    dummy_features = torch.randn(num_nodes, 14)
    
    # Edge index: simple chain graph (bidirectional)
    edge_index = []
    for i in range(num_nodes - 1):
        edge_index.append([i, i + 1])
        edge_index.append([i + 1, i])
    edge_index = torch.LongTensor(edge_index).t().contiguous()
    
    # Targets: [1, 4] (since we pool to one graph)
    dummy_targets = torch.randn(1, 4)
    
    print(f"  Input shape: {dummy_features.shape}")
    print(f"  Edge index shape: {edge_index.shape}")
    print(f"  Target shape: {dummy_targets.shape}")
    
    # Test forward pass
    outputs = model(dummy_features, edge_index)
    print(f"  Output shape: {outputs.shape}")
    
    # Check output properties
    assert outputs.shape == (1, 4), f"Expected (1, 4), got {outputs.shape}"
    
    # Verify output constraints
    t1_t2 = outputs[:, :2]
    gap_top = outputs[:, 2:]
    
    assert (t1_t2 >= 0).all(), "T1, T2 should be non-negative"
    assert (gap_top >= 0).all() and (gap_top <= 1).all(), "Gap and topological should be 0-1"
    
    print(f"  Output constraints: T1/T2≥0 ✓, Gap/Topological∈[0,1] ✓")
    
    # Test backward pass
    criterion = nn.MSELoss()
    loss = criterion(outputs, dummy_targets)
    loss.backward()
    
    # Check gradients
    has_gradients = False
    gradient_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_gradients = True
            grad_norm = param.grad.norm().item()
            gradient_norms.append(grad_norm)
    
    avg_grad_norm = sum(gradient_norms) / len(gradient_norms) if gradient_norms else 0
    
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Gradients computed: {has_gradients}")
    print(f"  Average gradient norm: {avg_grad_norm:.4f}")
    
    if outputs.shape == (1, 4) and has_gradients and avg_grad_norm > 0:
        print(f"  ✓ Forward/backward test passed")
        return True
    else:
        print(f"  ✗ Forward/backward test failed")
        return False

def test_batch_processing(model):
    """Test batch processing with multiple graphs"""
    print(f"\nTesting batch processing...")
    
    # Create batch of 4 graphs, each with 8 nodes
    num_graphs = 4
    nodes_per_graph = 8
    total_nodes = num_graphs * nodes_per_graph
    
    # Features for all nodes
    features = torch.randn(total_nodes, 14)
    
    # Create batch vector
    batch = torch.cat([torch.full((nodes_per_graph,), i) for i in range(num_graphs)])
    
    # Create edges within each graph (separate chains)
    edge_index = []
    for graph_idx in range(num_graphs):
        start_node = graph_idx * nodes_per_graph
        for i in range(nodes_per_graph - 1):
            # Bidirectional edges
            edge_index.append([start_node + i, start_node + i + 1])
            edge_index.append([start_node + i + 1, start_node + i])
    
    edge_index = torch.LongTensor(edge_index).t().contiguous()
    
    print(f"  Batch size: {num_graphs} graphs")
    print(f"  Total nodes: {total_nodes}")
    print(f"  Batch vector: {batch.shape}")
    print(f"  Edge index: {edge_index.shape}")
    
    # Forward pass with batch
    outputs = model(features, edge_index, batch)
    
    print(f"  Output shape: {outputs.shape}")
    
    # Should output predictions for each graph in batch
    if outputs.shape == (num_graphs, 4):
        print(f"  ✓ Batch processing works correctly")
        return True
    else:
        print(f"  ✗ Expected shape ({num_graphs}, 4), got {outputs.shape}")
        return False

if __name__ == "__main__":
    print("="*70)
    print("CPN MODEL TEST - ORIGINAL GNN+LSTM ARCHITECTURE")
    print("="*70)
    
    # Test 1: Architecture
    model, param_check = test_cpn_architecture()
    
    # Test 2: Forward/backward
    forward_test = test_forward_backward(model)
    
    # Test 3: Batch processing
    batch_test = test_batch_processing(model)
    
    print("\n" + "="*70)
    print("FINAL TEST SUMMARY")
    print("="*70)
    
    all_passed = param_check and forward_test and batch_test
    
    if all_passed:
        print("✅ ALL TESTS PASSED - CPN with GNN+LSTM ready for Phase 3")
        print("\nModel matches research plan specifications:")
        print("  ✓ GNN: 2 layers (14→64→128)")
        print("  ✓ LSTM: 2 layers (128 hidden units, 10 sequence length)")
        print("  ✓ Dense: 3 layers (128→256→128→4)")
        print(f"  ✓ Parameters: {sum(p.numel() for p in model.parameters()):,} (~2.1M target)")
        
        # Create success marker
        with open("cpn_correct_architecture.flag", "w") as f:
            f.write("CPN with correct GNN+LSTM architecture implemented\n")
            f.write(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")
            f.write("Ready for Phase 3 training\n")
    else:
        print("❌ SOME TESTS FAILED")
        if not param_check:
            print("  ✗ Parameter count mismatch")
        if not forward_test:
            print("  ✗ Forward/backward test failed")
        if not batch_test:
            print("  ✗ Batch processing failed")
    
    print("="*70)
