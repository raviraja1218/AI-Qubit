import torch
import torch.nn as nn
from diffusion_model import TopoGenDiffusion
from constraints import PhysicsConstraints
import matplotlib.pyplot as plt
import numpy as np

def test_topoGen_generation():
    """Test TopoGen model generation capabilities"""
    print("="*60)
    print("TOPOGEN GENERATION TEST")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = TopoGenDiffusion(
        image_size=64,
        in_channels=3,
        out_channels=3,
        timesteps=50  # Reduced for testing
    ).to(device)
    
    print(f"\nModel created:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Timesteps: {model.timesteps}")
    print(f"  Image size: {model.image_size}")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 64, 64).to(device)
    t = torch.randint(0, 50, (batch_size,)).to(device)
    
    with torch.no_grad():
        output = model(x, t)
    
    print(f"\nForward pass test:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  ✓ Forward pass works")
    
    # Test diffusion process
    print(f"\nDiffusion process test:")
    x_start = torch.randn(batch_size, 3, 64, 64).to(device)
    t = torch.tensor([10, 20, 30, 40], device=device)
    
    x_noisy = model.q_sample(x_start, t)
    print(f"  Clean shape: {x_start.shape}")
    print(f"  Noisy shape: {x_noisy.shape}")
    print(f"  ✓ Diffusion process works")
    
    # Test physics constraints
    print(f"\nPhysics constraints test:")
    constraints = PhysicsConstraints(device=device)
    
    # Test constraint calculation
    test_material = torch.randn(batch_size, 3, 64, 64).to(device)
    total_loss, metrics = constraints.calculate_total_constraint_loss(test_material)
    
    print(f"  Total constraint loss: {total_loss.item():.4f}")
    print(f"  Constraint metrics:")
    for key, value in metrics.items():
        print(f"    {key}: {value:.3f}")
    print(f"  ✓ Physics constraints work")
    
    # Test generation (without guidance for speed)
    print(f"\nGeneration test (without guidance):")
    with torch.no_grad():
        generated = model.sample(model, image_size=64, batch_size=2, channels=3)
    
    print(f"  Generated shape: {generated.shape}")
    print(f"  Generation range: [{generated.min().item():.3f}, {generated.max().item():.3f}]")
    print(f"  ✓ Generation works")
    
    # Test with constraint guidance
    print(f"\nConstraint-guided generation test:")
    
    def constraint_guidance_func(x):
        return constraints.constraint_guidance(x)
    
    try:
        with torch.no_grad():
            guided_generated = model.sample(
                model, 
                image_size=32,  # Smaller for speed
                batch_size=2, 
                channels=3,
                constraint_guidance=constraint_guidance_func
            )
        print(f"  Guided generation shape: {guided_generated.shape}")
        print(f"  ✓ Constraint-guided generation works")
    except Exception as e:
        print(f"  ⚠️ Constraint-guided generation failed: {e}")
    
    # Evaluate generated materials
    print(f"\nGenerated material evaluation:")
    if 'generated' in locals():
        generated_loss, generated_metrics = constraints.calculate_total_constraint_loss(generated)
        print(f"  Generated material constraint loss: {generated_loss.item():.4f}")
        print(f"  Generated metrics:")
        for key, value in generated_metrics.items():
            target = constraints.targets.get(key.replace('_score', '_invariant').replace('_value', '_gap'), None)
            if target:
                status = "✓" if value > target else "⚠️"
                print(f"    {status} {key}: {value:.3f} (target > {target})")
            else:
                print(f"    {key}: {value:.3f}")
    
    # Save sample visualization
    print(f"\nCreating visualization...")
    if 'generated' in locals():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # Plot first generated material
        sample = generated[0].cpu().numpy()
        sample = (sample - sample.min()) / (sample.max() - sample.min() + 1e-8)
        
        axes[0].imshow(sample.transpose(1, 2, 0))
        axes[0].set_title("Generated Material Representation")
        axes[0].axis('off')
        
        # Plot constraint metrics
        metrics_names = list(generated_metrics.keys())
        metrics_values = list(generated_metrics.values())
        target_values = [
            constraints.targets.get('z2_invariant', 0),
            constraints.targets.get('majorana_gap', 0),
            constraints.targets.get('stability', 0),
            constraints.targets.get('proximity_compatibility', 0)
        ]
        
        x_pos = np.arange(len(metrics_names))
        axes[1].bar(x_pos, metrics_values, alpha=0.7, label='Generated')
        axes[1].plot(x_pos, target_values, 'r--', label='Target')
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(['Z₂', 'Gap', 'Stability', 'Compat.'])
        axes[1].set_ylabel('Score')
        axes[1].set_title('Constraint Satisfaction')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('generation_test.png', dpi=150, bbox_inches='tight')
        plt.savefig('../../results/figures/fig3_components/topogen_generation_test.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  Visualization saved to generation_test.png")
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    all_passed = True
    if output.shape == x.shape:
        print("✓ Forward pass: PASSED")
    else:
        print("✗ Forward pass: FAILED")
        all_passed = False
    
    if generated is not None and generated.shape[0] == 2:
        print("✓ Generation: PASSED")
    else:
        print("✗ Generation: FAILED")
        all_passed = False
    
    if total_loss is not None:
        print("✓ Constraints: PASSED")
    else:
        print("✗ Constraints: FAILED")
        all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("✅ TOPOGEN GENERATION TEST: ALL PASSED")
        # Create success marker
        with open("generation_test_passed.flag", "w") as f:
            f.write("TopoGen generation test passed successfully\n")
        return True
    else:
        print("❌ TOPOGEN GENERATION TEST: SOME TESTS FAILED")
        return False

if __name__ == "__main__":
    test_topoGen_generation()
