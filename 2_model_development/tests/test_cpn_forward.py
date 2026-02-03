#!/usr/bin/env python
"""Test CPN forward pass"""
import sys
sys.path.append('../cpn')

from model import CPN
import torch

def test_cpn():
    model = CPN()
    
    # Test with dummy data
    dummy_features = torch.randn(32, 14)
    dummy_edge_index = torch.LongTensor([[i, i+1] for i in range(31)]).t().contiguous()
    
    output = model(dummy_features, dummy_edge_index, seq_length=10)
    
    assert output.shape == (32, 4), f"Expected (32, 4), got {output.shape}"
    print("✅ CPN forward test passed")
    return True

if __name__ == "__main__":
    test_cpn()
