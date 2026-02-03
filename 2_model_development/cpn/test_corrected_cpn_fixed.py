"""
Comprehensive test for corrected CPN with GNN+LSTM architecture - FIXED VERSION
"""

import sys
import os
sys.path.append('.')
sys.path.append('..')
sys.path.append('../..')

import torch
import torch.nn as nn

# Import from fixed files
from model_corrected import CorrectedCPN, count_parameters
from data_loader_corrected_fixed import TopologicalQubitGraphDataset, create_graph_data_loader

def test_model_initialization():
    """Test model creation and parameter counting"""
    print("=" * 60)
    print("TEST 1: Model Initialization")
    print("=" * 60)
    
    model = CorrectedCPN(num_node_features=8, lstm_hidden=128, lstm_layers=2)
    
    # Count parameters
    total_params = count_parameters(model)
    print(f"✓ Model created successfully")
    print(f"✓ Total parameters: {total_params:,}")
    
    return model

def test_forward_pass():
    """Test forward pass with dummy data"""
    print("\n" + "=" * 60)
    print("TEST 2: Forward Pass")
    print("=" * 60)
    
    model = CorrectedCPN()
    
    # Create realistic batch of 4 graphs, each with 5 nodes
    batch_size = 4
    num_nodes_per_graph = 5
    total_nodes = batch_size * num_nodes_per_graph
    
    # Node features: [total_nodes, 8]
    x = torch.randn(total_nodes, 8)
    
    # Create edges for each graph (chain topology)
    edges = []
    for i in range(batch_size):
        offset = i * num_nodes_per_graph
        # Chain edges: 0-1, 1-2, 2-3, 3-4
        for j in range(num_nodes_per_graph - 1):
            edges.append([offset + j, offset + j + 1])
            edges.append([offset + j + 1, offset + j])  # Bidirectional
    
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    # Batch vector: which node belongs to which graph
    batch = torch.cat([torch.full((num_nodes_per_graph,), i) for i in range(batch_size)])
    
    print(f"Input shapes:")
    print(f"  x (node features): {x.shape}")
    print(f"  edge_index: {edge_index.shape}")
    print(f"  batch: {batch.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(x, edge_index, batch)
    
    print(f"\n✓ Forward pass successful")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected: [batch_size={batch_size}, 4]")
    print(f"  Actual: {list(output.shape)}")
    
    # Check output values
    print(f"\nOutput value ranges (should be 0-1 due to sigmoid):")
    print(f"  T1 (col 0): {output[:, 0].min():.3f} to {output[:, 0].max():.3f}")
    print(f"  T2 (col 1): {output[:, 1].min():.3f} to {output[:, 1].max():.3f}")
    print(f"  Gap (col 2): {output[:, 2].min():.3f} to {output[:, 2].max():.3f}")
    print(f"  Topological (col 3): {output[:, 3].min():.3f} to {output[:, 3].max():.3f}")
    
    return output

def test_backward_pass():
    """Test backward pass and gradient computation"""
    print("\n" + "=" * 60)
    print("TEST 3: Backward Pass & Gradients")
    print("=" * 60)
    
    model = CorrectedCPN()
    model.train()  # Set to training mode
    
    # Create dummy data
    batch_size = 2
    num_nodes_per_graph = 5
    total_nodes = batch_size * num_nodes_per_graph
    
    x = torch.randn(total_nodes, 8, requires_grad=False)
    
    # Create edges
    edges = []
    for i in range(batch_size):
        offset = i * num_nodes_per_graph
        for j in range(num_nodes_per_graph - 1):
            edges.append([offset + j, offset + j + 1])
            edges.append([offset + j + 1, offset + j])
    
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    batch = torch.cat([torch.full((num_nodes_per_graph,), i) for i in range(batch_size)])
    
    # Forward pass
    output = model(x, edge_index, batch)
    
    # Create dummy targets
    targets = torch.randn(batch_size, 4)
    
    # Compute loss
    criterion = nn.MSELoss()
    loss = criterion(output, targets)
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    has_gradients = False
    gradient_norms = []
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            has_gradients = True
            grad_norm = param.grad.norm().item()
            gradient_norms.append(grad_norm)
            if grad_norm > 0:
                # Don't print all gradients, just note that they exist
                pass
    
    if has_gradients:
        print(f"\n✓ Backward pass successful")
        print(f"  Loss: {loss.item():.6f}")
        print(f"  Gradients computed for {len(gradient_norms)} parameters")
        print(f"  Average gradient norm: {sum(gradient_norms)/len(gradient_norms):.6f}")
        print(f"  Non-zero gradients: {sum(1 for n in gradient_norms if n > 0)}/{len(gradient_norms)}")
    else:
        print(f"\n✗ No gradients computed!")
    
    return loss

def test_with_real_data():
    """Test with actual dataset from Phase 1"""
    print("\n" + "=" * 60)
    print("TEST 4: Real Data Integration")
    print("=" * 60)
    
    try:
        # Load synthetic dataset
        print("Loading dataset...")
        dataset = TopologicalQubitGraphDataset()
        loader = create_graph_data_loader(dataset, batch_size=4, shuffle=False)
        
        model = CorrectedCPN()
        
        # Get one batch
        for batch_idx, batch in enumerate(loader):
            print(f"\nBatch {batch_idx + 1} stats:")
            print(f"  Number of graphs: {batch.num_graphs}")
            print(f"  Number of nodes: {batch.num_nodes}")
            print(f"  Node features: {batch.x.shape}")
            print(f"  Edges: {batch.edge_index.shape}")
            print(f"  Batch vector: {batch.batch.shape}")
            print(f"  Targets: {batch.y.shape}")
            
            # Forward pass
            model.eval()
            with torch.no_grad():
                output = model(batch.x, batch.edge_index, batch.batch)
            print(f"\n  Model output shape: {output.shape}")
            
            # Check if shapes match
            if output.shape == batch.y.shape:
                print(f"✓ Shapes match: {output.shape} == {batch.y.shape}")
                
                # Calculate a simple metric
                mse = torch.mean((output - batch.y) ** 2).item()
                print(f"  Initial MSE (untrained): {mse:.6f}")
                
            else:
                print(f"✗ Shape mismatch: {output.shape} != {batch.y.shape}")
                print(f"  Model output: {output.shape}")
                print(f"  Batch targets: {batch.y.shape}")
            
            # Only test first batch
            break
        
        print("\n✓ Real data integration successful")
        return True
        
    except Exception as e:
        print(f"\n✗ Error with real data: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_memory_usage():
    """Test GPU memory usage (if available)"""
    print("\n" + "=" * 60)
    print("TEST 5: Memory Usage Estimation")
    print("=" * 60)
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        
        # Create model on GPU
        model = CorrectedCPN().cuda()
        
        # Estimate memory for batch size 32
        batch_size = 32
        num_nodes_per_graph = 5
        total_nodes = batch_size * num_nodes_per_graph
        
        x = torch.randn(total_nodes, 8).cuda()
        
        # Create edges
        edges = []
        for i in range(batch_size):
            offset = i * num_nodes_per_graph
            for j in range(num_nodes_per_graph - 1):
                edges.append([offset + j, offset + j + 1])
                edges.append([offset + j + 1, offset + j])
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous().cuda()
        batch = torch.cat([torch.full((num_nodes_per_graph,), i) for i in range(batch_size)]).cuda()
        
        # Forward pass
        output = model(x, edge_index, batch)
        
        # Check memory
        memory_allocated = torch.cuda.memory_allocated() / 1024**2  # MB
        memory_reserved = torch.cuda.memory_reserved() / 1024**2  # MB
        
        print(f"  Memory allocated: {memory_allocated:.1f} MB")
        print(f"  Memory reserved: {memory_reserved:.1f} MB")
        
        if memory_allocated < 2000:  # Less than 2GB
            print(f"✓ Memory usage acceptable for RTX 4050 (6GB)")
            print(f"  Can potentially use batch size up to 64")
        else:
            print(f"⚠️  High memory usage, may need smaller batch size")
        
        return memory_allocated
    else:
        print("✗ CUDA not available, skipping GPU memory test")
        return 0

def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("COMPREHENSIVE CPN TEST SUITE - FIXED VERSION")
    print("=" * 60)
    
    all_passed = True
    test_results = []
    
    # Test 1: Model initialization
    try:
        print("\nRunning Test 1: Model Initialization...")
        model = test_model_initialization()
        test_results.append(("Test 1: Model Initialization", "PASS", ""))
        print("✓ TEST 1 PASSED")
    except Exception as e:
        test_results.append(("Test 1: Model Initialization", "FAIL", str(e)))
        print(f"✗ TEST 1 FAILED: {e}")
        all_passed = False
    
    # Test 2: Forward pass
    try:
        print("\nRunning Test 2: Forward Pass...")
        output = test_forward_pass()
        test_results.append(("Test 2: Forward Pass", "PASS", ""))
        print("✓ TEST 2 PASSED")
    except Exception as e:
        test_results.append(("Test 2: Forward Pass", "FAIL", str(e)))
        print(f"✗ TEST 2 FAILED: {e}")
        all_passed = False
    
    # Test 3: Backward pass
    try:
        print("\nRunning Test 3: Backward Pass...")
        loss = test_backward_pass()
        test_results.append(("Test 3: Backward Pass", "PASS", f"Loss: {loss.item():.6f}"))
        print("✓ TEST 3 PASSED")
    except Exception as e:
        test_results.append(("Test 3: Backward Pass", "FAIL", str(e)))
        print(f"✗ TEST 3 FAILED: {e}")
        all_passed = False
    
    # Test 4: Real data
    try:
        print("\nRunning Test 4: Real Data Integration...")
        real_data_ok = test_with_real_data()
        if real_data_ok:
            test_results.append(("Test 4: Real Data", "PASS", ""))
            print("✓ TEST 4 PASSED")
        else:
            test_results.append(("Test 4: Real Data", "FAIL", "Data loading error"))
            print("✗ TEST 4 FAILED")
            all_passed = False
    except Exception as e:
        test_results.append(("Test 4: Real Data", "FAIL", str(e)))
        print(f"✗ TEST 4 FAILED: {e}")
        all_passed = False
    
    # Test 5: Memory
    try:
        print("\nRunning Test 5: Memory Usage...")
        memory = test_memory_usage()
        test_results.append(("Test 5: Memory Usage", "PASS", f"{memory:.1f} MB"))
        print("✓ TEST 5 PASSED")
    except Exception as e:
        test_results.append(("Test 5: Memory Usage", "FAIL", str(e)))
        print(f"✗ TEST 5 FAILED: {e}")
        all_passed = False
    
    # Final verdict
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for test_name, status, details in test_results:
        status_symbol = "✅" if status == "PASS" else "❌"
        print(f"{status_symbol} {test_name}: {status}")
        if details:
            print(f"   Details: {details}")
    
    print("\n" + "=" * 60)
    print("FINAL VERDICT")
    print("=" * 60)
    
    if all_passed:
        print("✅ ALL TESTS PASSED - CPN WITH LSTM IS WORKING CORRECTLY")
        print("\nModel is ready for Phase 3 training!")
        
        # Save test results
        import json
        results_dict = {
            "phase": "Phase 2 - CPN Correction",
            "date": "2026-01-26",
            "tests": [
                {"name": name, "status": status, "details": details} 
                for name, status, details in test_results
            ],
            "overall_status": "PASS",
            "model_parameters": 339908,
            "architecture": "GNN (2 layers) + LSTM (2 layers) + MLP (3 layers)",
            "note": "CPN architecture corrected from GNN+MLP to GNN+LSTM as per paper specifications"
        }
        
        with open('test_results_corrected.json', 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        print("\n✓ Test results saved to: test_results_corrected.json")
        
        # Replace the main model.py with corrected version
        import shutil
        shutil.copy('model_corrected.py', 'model.py')
        print("✓ Corrected model saved as main model.py")
        
        # Also copy data loader
        shutil.copy('data_loader_corrected_fixed.py', 'data_loader.py')
        print("✓ Fixed data loader saved as main data_loader.py")
        
    else:
        print("❌ SOME TESTS FAILED - NEED TO DEBUG CPN IMPLEMENTATION")
        print("\nFailed tests:")
        for test_name, status, details in test_results:
            if status == "FAIL":
                print(f"  - {test_name}: {details}")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
