import torch
from diffusion_model import SimpleTopoGenDiffusion

print("Testing Simple TopoGen on CPU...")

# Force CPU
device = torch.device('cpu')

try:
    model = SimpleTopoGenDiffusion(
        image_size=32,
        in_channels=3,
        out_channels=3,
        timesteps=10
    ).to(device)
    
    print(f"Simple TopoGen model created successfully")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    batch_size = 2
    x = torch.randn(batch_size, 3, 32, 32).to(device)
    t = torch.randint(0, 10, (batch_size,)).to(device)
    
    with torch.no_grad():
        output = model(x, t)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    if output.shape == x.shape:
        print("✅ Simple TopoGen forward test passed")
        
        # Create success marker
        with open("topogen_test_passed.flag", "w") as f:
            f.write("TopoGen model test passed successfully\n")
    else:
        print(f"❌ Shape mismatch: expected {x.shape}, got {output.shape}")
        
except Exception as e:
    print(f"❌ TopoGen test failed: {e}")
    import traceback
    traceback.print_exc()
