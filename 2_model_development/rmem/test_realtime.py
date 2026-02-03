import torch
import torch.nn as nn
import numpy as np
import time
from lstm_controller import RMEM_LSTM, BraidingSimulator

def test_realtime_performance():
    """Test RMEM real-time performance requirements"""
    print("="*60)
    print("RMEM REAL-TIME PERFORMANCE TEST")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = RMEM_LSTM(
        input_size=8,
        hidden_size=128,
        num_layers=2,
        seq_length=50,
        num_error_types=3,
        num_actions=4
    ).to(device)
    
    print(f"\nModel Configuration:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Sequence length: {model.seq_length}")
    print(f"  Hidden size: {model.hidden_size}")
    
    # Create braiding simulator
    simulator = BraidingSimulator(num_qubits=4, measurement_fidelity=0.95)
    
    # Generate test sequence
    print(f"\nGenerating test sequence...")
    measurements, error_labels, _ = simulator.generate_training_sequence(
        length=1000, include_errors=True
    )
    
    # Convert to tensor
    measurements_tensor = torch.FloatTensor(measurements).to(device)
    error_labels_tensor = torch.FloatTensor(error_labels).to(device)
    
    print(f"  Test sequence: {measurements.shape[0]} steps")
    print(f"  Measurements shape: {measurements_tensor.shape}")
    
    # Test 1: Batch processing latency
    print(f"\nTest 1: Batch Processing Latency")
    
    batch_size = 32
    seq_batch = measurements_tensor[:batch_size].unsqueeze(0)
    seq_batch = seq_batch.repeat(10, 1, 1)  # 10 batches
    
    # Warmup
    for _ in range(5):
        _ = model(seq_batch[:2])
    
    # Measure batch latency
    start_time = time.perf_counter()
    with torch.no_grad():
        for i in range(seq_batch.shape[0]):
            _ = model(seq_batch[i:i+1])
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.perf_counter()
    
    batch_latency = (end_time - start_time) * 1000 / seq_batch.shape[0]  # ms per batch
    print(f"  Batch latency: {batch_latency:.2f} ms per batch ({batch_size} sequences)")
    print(f"  Per-sequence latency: {batch_latency / batch_size:.3f} ms")
    
    # Test 2: Real-time sequential processing
    print(f"\nTest 2: Real-time Sequential Processing")
    
    # Simulate real-time operation
    sequence_length = 500
    history_buffer = []
    predictions = []
    latencies = []
    
    model.eval()
    with torch.no_grad():
        for step in range(sequence_length):
            # Get new measurement
            new_measurement = measurements_tensor[step:step+1].unsqueeze(0)  # [1, 1, 8]
            
            # Add to history buffer
            history_buffer.append(new_measurement.squeeze(0))
            if len(history_buffer) > model.seq_length:
                history_buffer.pop(0)
            
            if len(history_buffer) == model.seq_length:
                # Form sequence
                sequence = torch.stack(history_buffer).unsqueeze(0)  # [1, seq_length, 8]
                
                # Measure inference time
                start_time = time.perf_counter()
                error_probs, actions, early_warnings, _ = model(sequence)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end_time = time.perf_counter()
                
                latency = (end_time - start_time) * 1000  # ms
                latencies.append(latency)
                
                # Store predictions
                predictions.append({
                    'step': step,
                    'error_probs': error_probs.cpu().numpy(),
                    'actions': actions.cpu().numpy(),
                    'latency': latency
                })
    
    # Analyze latencies
    if latencies:
        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        max_latency = np.max(latencies)
        p95_latency = np.percentile(latencies, 95)
        
        print(f"  Measurements processed: {len(latencies)}")
        print(f"  Average latency: {avg_latency:.2f} ms")
        print(f"  Std latency: {std_latency:.2f} ms")
        print(f"  Maximum latency: {max_latency:.2f} ms")
        print(f"  95th percentile: {p95_latency:.2f} ms")
        
        # Check real-time requirements
        print(f"\nReal-time Requirements Check:")
        if avg_latency < 50:
            print(f"  ✓ Average latency < 50 ms: {avg_latency:.1f} ms")
        else:
            print(f"  ✗ Average latency > 50 ms: {avg_latency:.1f} ms")
        
        if p95_latency < 100:
            print(f"  ✓ 95th percentile < 100 ms: {p95_latency:.1f} ms")
        else:
            print(f"  ✗ 95th percentile > 100 ms: {p95_latency:.1f} ms")
        
        if max_latency < 200:
            print(f"  ✓ Maximum latency < 200 ms: {max_latency:.1f} ms")
        else:
            print(f"  ✗ Maximum latency > 200 ms: {max_latency:.1f} ms")
    
    # Test 3: Error prediction accuracy simulation
    print(f"\nTest 3: Error Prediction Capability")
    
    # Create sequence with known errors
    test_measurements = []
    test_errors = []
    
    # Inject errors at specific positions
    error_positions = [100, 250, 400, 550, 700]
    for pos in error_positions:
        # Create error signature
        error_measurement = measurements_tensor[pos].clone()
        error_measurement[0] = -error_measurement[0]  # Flip parity
        error_measurement[1] = 0.3  # Low confidence
        test_measurements.append(error_measurement)
        test_errors.append(1)  # Error flag
    
    # Test error detection
    if len(test_measurements) > 0:
        test_sequence = torch.stack(test_measurements[:model.seq_length]).unsqueeze(0)
        
        with torch.no_grad():
            error_probs, _, _, _ = model(test_sequence)
        
        predicted_error = torch.argmax(error_probs, dim=1).item()
        error_confidence = error_probs[0, predicted_error].item()
        
        print(f"  Error detection test:")
        print(f"    Predicted error type: {predicted_error}")
        print(f"    Confidence: {error_confidence:.3f}")
        
        if error_confidence > 0.7:
            print(f"  ✓ High confidence error detection")
        else:
            print(f"  ⚠️ Low confidence error detection")
    
    # Test 4: Memory usage
    print(f"\nTest 4: Memory Usage")
    
    if device.type == 'cuda':
        memory_allocated = torch.cuda.memory_allocated(device) / 1024**2  # MB
        memory_cached = torch.cuda.memory_reserved(device) / 1024**2  # MB
        
        print(f"  GPU memory allocated: {memory_allocated:.1f} MB")
        print(f"  GPU memory cached: {memory_cached:.1f} MB")
        
        if memory_allocated < 2000:  # 2GB
            print(f"  ✓ Memory usage < 2GB: {memory_allocated:.1f} MB")
        else:
            print(f"  ⚠️ Memory usage > 2GB: {memory_allocated:.1f} MB")
    
    # Test 5: Throughput
    print(f"\nTest 5: Throughput")
    
    # Measure throughput (sequences per second)
    test_batch = torch.randn(10, model.seq_length, model.input_size).to(device)
    
    start_time = time.perf_counter()
    with torch.no_grad():
        for i in range(100):
            _ = model(test_batch)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.perf_counter()
    
    total_sequences = 100 * test_batch.shape[0]
    total_time = end_time - start_time
    throughput = total_sequences / total_time
    
    print(f"  Throughput: {throughput:.1f} sequences/second")
    print(f"  Processing time: {total_time:.3f} seconds for {total_sequences} sequences")
    
    print("\n" + "="*60)
    print("PERFORMANCE TEST SUMMARY")
    print("="*60)
    
    requirements_met = 0
    total_requirements = 4
    
    if 'avg_latency' in locals() and avg_latency < 50:
        print("✓ Latency: < 50 ms")
        requirements_met += 1
    else:
        print("✗ Latency: > 50 ms")
    
    if 'p95_latency' in locals() and p95_latency < 100:
        print("✓ 95th percentile: < 100 ms")
        requirements_met += 1
    else:
        print("✗ 95th percentile: > 100 ms")
    
    if device.type == 'cuda' and memory_allocated < 2000:
        print("✓ Memory: < 2GB")
        requirements_met += 1
    else:
        print("✗ Memory: > 2GB")
    
    if throughput > 100:
        print("✓ Throughput: > 100 seq/sec")
        requirements_met += 1
    else:
        print("✗ Throughput: < 100 seq/sec")
    
    print("="*60)
    print(f"Requirements met: {requirements_met}/{total_requirements}")
    
    if requirements_met >= 3:
        print("✅ RMEM REAL-TIME TEST: PASSED (meets most requirements)")
        # Create success marker
        with open("realtime_test_passed.flag", "w") as f:
            f.write("RMEM real-time test passed successfully\n")
        return True
    else:
        print("❌ RMEM REAL-TIME TEST: FAILED (does not meet requirements)")
        return False

if __name__ == "__main__":
    success = test_realtime_performance()
    exit(0 if success else 1)
