#!/usr/bin/env python
"""Test RMEM real-time performance"""
import sys
sys.path.append('../rmem')

from lstm_controller import RMEM_LSTM
import torch

def test_rmem():
    model = RMEM_LSTM()
    
    # Test forward
    x = torch.randn(4, 50, 8)
    error_probs, actions, early_warnings, _ = model(x)
    
    assert error_probs.shape == (4, 3), f"Expected (4, 3), got {error_probs.shape}"
    assert actions.shape == (4, 4), f"Expected (4, 4), got {actions.shape}"
    assert early_warnings.shape == (4, 3, 3), f"Expected (4, 3, 3), got {early_warnings.shape}"
    
    # Test latency
    avg_latency, _ = model.get_latency(sequence_length=10, batch_size=1)
    print(f"Average latency: {avg_latency:.1f} ms")
    
    print("✅ RMEM real-time test passed")
    return True

if __name__ == "__main__":
    test_rmem()
