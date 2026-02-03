#!/usr/bin/env python
"""Test TopoGen generation"""
import sys
sys.path.append('../topogen')

from diffusion_model import TopoGenDiffusion
import torch

def test_topogen():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TopoGenDiffusion(image_size=32, timesteps=10).to(device)
    
    # Test forward
    x = torch.randn(4, 3, 32, 32).to(device)
    t = torch.randint(0, 10, (4,)).to(device)
    
    output = model(x, t)
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"
    
    # Test sampling
    with torch.no_grad():
        samples = model.sample(model, image_size=32, batch_size=2, channels=3)
    assert samples.shape == (2, 3, 32, 32)
    
    print("✅ TopoGen generation test passed")
    return True

if __name__ == "__main__":
    test_topogen()
