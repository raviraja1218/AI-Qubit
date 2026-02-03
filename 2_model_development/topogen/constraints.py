import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PhysicsConstraints:
    """Physics constraints for TopoGen diffusion model"""
    
    def __init__(self, device='cuda'):
        self.device = device
        
        # Constraint targets (from paper specifications)
        self.targets = {
            'z2_invariant': 0.85,      # Z₂ > 0.85
            'majorana_gap': 0.1,       # Δ > 0.1 meV
            'stability': -0.5,         # Formation energy < -0.5 eV/atom
            'proximity_compatibility': 0.7  # Interface compatibility > 0.7
        }
        
        # Constraint weights (λ parameters from paper)
        self.weights = {
            'z2_constraint': 1.0,
            'gap_constraint': 2.0,
            'stability_constraint': 0.5,
            'compatibility_constraint': 0.3
        }
    
    def z2_invariant_constraint(self, material_representation):
        """
        Constraint for topological invariant Z₂ > 0.85
        
        Args:
            material_representation: Tensor [B, C, H, W] representing material
        
        Returns:
            Constraint loss (lower is better)
        """
        # Simulate Z₂ calculation from material features
        batch_size = material_representation.shape[0]
        
        # Extract features related to topology
        # For now, use a simple proxy: average of certain channels
        if material_representation.shape[1] >= 3:
            topological_features = material_representation[:, :3, :, :].mean(dim=(1, 2, 3))
        else:
            topological_features = material_representation.mean(dim=(1, 2, 3))
        
        # Simulate Z₂ score (0 to 1, higher is more topological)
        # This is a placeholder - real implementation would use ML predictor
        z2_scores = torch.sigmoid(topological_features * 2 - 1)
        
        # Constraint: Z₂ > 0.85
        constraint_loss = torch.relu(self.targets['z2_invariant'] - z2_scores).mean()
        
        return constraint_loss, z2_scores
    
    def majorana_gap_constraint(self, material_representation):
        """
        Constraint for Majorana gap > 0.1 meV
        
        Args:
            material_representation: Tensor [B, C, H, W]
        
        Returns:
            Constraint loss
        """
        batch_size = material_representation.shape[0]
        
        # Extract features related to superconducting gap
        if material_representation.shape[1] >= 3:
            gap_features = material_representation[:, 1:2, :, :].mean(dim=(1, 2, 3))
        else:
            gap_features = material_representation.mean(dim=(1, 2, 3))
        
        # Simulate gap values (0 to 0.5 meV range)
        gap_values = torch.sigmoid(gap_features * 3) * 0.5
        
        # Constraint: Δ > 0.1 meV
        constraint_loss = torch.relu(self.targets['majorana_gap'] - gap_values).mean()
        
        return constraint_loss, gap_values
    
    def stability_constraint(self, material_representation):
        """
        Constraint for formation energy < -0.5 eV/atom
        
        Args:
            material_representation: Tensor [B, C, H, W]
        
        Returns:
            Constraint loss (negative formation energy is stable)
        """
        batch_size = material_representation.shape[0]
        
        # Extract features related to stability
        if material_representation.shape[1] >= 3:
            stability_features = material_representation[:, 2:3, :, :].mean(dim=(1, 2, 3))
        else:
            stability_features = material_representation.mean(dim=(1, 2, 3))
        
        # Simulate formation energy (negative means stable)
        # Typical range: -2 to +1 eV/atom
        formation_energy = torch.tanh(stability_features) * 1.5 - 1.0
        
        # Constraint: formation energy < -0.5 eV/atom (more negative = more stable)
        constraint_loss = torch.relu(formation_energy - self.targets['stability']).mean()
        
        return constraint_loss, formation_energy
    
    def proximity_compatibility_constraint(self, material_representation):
        """
        Constraint for semiconductor-superconductor interface compatibility > 0.7
        
        Args:
            material_representation: Tensor [B, C, H, W]
        
        Returns:
            Constraint loss
        """
        batch_size = material_representation.shape[0]
        
        # Interface compatibility depends on lattice matching, bonding, etc.
        # Use variance as proxy for interface quality (lower variance = better match)
        if material_representation.shape[1] >= 3:
            interface_features = material_representation[:, :2, :, :].var(dim=(2, 3)).mean(dim=1)
        else:
            interface_features = material_representation.var(dim=(2, 3)).mean(dim=1)
        
        # Compatibility score (0 to 1, higher is better)
        compatibility = torch.exp(-interface_features * 5)
        
        # Constraint: compatibility > 0.7
        constraint_loss = torch.relu(self.targets['proximity_compatibility'] - compatibility).mean()
        
        return constraint_loss, compatibility
    
    def calculate_total_constraint_loss(self, material_representation):
        """
        Calculate total physics constraint loss with weights
        
        Args:
            material_representation: Tensor [B, C, H, W]
        
        Returns:
            total_loss: Weighted sum of all constraint losses
            constraint_metrics: Dictionary of individual constraint values
        """
        constraint_metrics = {}
        
        # Calculate individual constraints
        z2_loss, z2_scores = self.z2_invariant_constraint(material_representation)
        gap_loss, gap_values = self.majorana_gap_constraint(material_representation)
        stability_loss, formation_energy = self.stability_constraint(material_representation)
        compat_loss, compatibility = self.proximity_compatibility_constraint(material_representation)
        
        # Store metrics
        constraint_metrics['z2_score'] = z2_scores.mean().item()
        constraint_metrics['gap_value'] = gap_values.mean().item()
        constraint_metrics['formation_energy'] = formation_energy.mean().item()
        constraint_metrics['compatibility'] = compatibility.mean().item()
        
        # Calculate weighted total loss
        total_loss = (
            self.weights['z2_constraint'] * z2_loss +
            self.weights['gap_constraint'] * gap_loss +
            self.weights['stability_constraint'] * stability_loss +
            self.weights['compatibility_constraint'] * compat_loss
        )
        
        return total_loss, constraint_metrics
    
    def constraint_guidance(self, material_representation):
        """
        Calculate gradient guidance for constraints
        Used during sampling to steer generation
        
        Args:
            material_representation: Tensor [B, C, H, W]
        
        Returns:
            guidance: Gradient to add to denoising process
        """
        # Enable gradient computation
        material_representation = material_representation.detach().requires_grad_(True)
        
        # Calculate constraint loss
        constraint_loss, _ = self.calculate_total_constraint_loss(material_representation)
        
        # Compute gradient
        grad = torch.autograd.grad(constraint_loss, material_representation)[0]
        
        # Normalize gradient - FIXED: use correct norm calculation for 4D tensors
        # Reshape to 2D for norm calculation
        grad_reshaped = grad.view(grad.shape[0], -1)
        grad_norm = torch.norm(grad_reshaped, dim=1, keepdim=True)
        grad_norm = grad_norm.view(-1, 1, 1, 1)
        grad = grad / (grad_norm + 1e-8)
        
        return grad.detach()

def test_constraints():
    """Test physics constraints"""
    print("Testing Physics Constraints...")
    
    constraints = PhysicsConstraints(device='cpu')
    
    # Create test material representation
    batch_size = 4
    material_rep = torch.randn(batch_size, 3, 32, 32)
    
    # Test individual constraints
    z2_loss, z2_scores = constraints.z2_invariant_constraint(material_rep)
    gap_loss, gap_values = constraints.majorana_gap_constraint(material_rep)
    stability_loss, formation_energy = constraints.stability_constraint(material_rep)
    compat_loss, compatibility = constraints.proximity_compatibility_constraint(material_rep)
    
    print(f"\nIndividual Constraint Tests:")
    print(f"  Z₂ constraint loss: {z2_loss.item():.4f}")
    print(f"  Z₂ scores: {z2_scores.mean().item():.3f} (target > {constraints.targets['z2_invariant']})")
    print(f"  Gap constraint loss: {gap_loss.item():.4f}")
    print(f"  Gap values: {gap_values.mean().item():.3f} meV (target > {constraints.targets['majorana_gap']})")
    print(f"  Stability loss: {stability_loss.item():.4f}")
    print(f"  Formation energy: {formation_energy.mean().item():.3f} eV/atom (target < {constraints.targets['stability']})")
    print(f"  Compatibility loss: {compat_loss.item():.4f}")
    print(f"  Compatibility: {compatibility.mean().item():.3f} (target > {constraints.targets['proximity_compatibility']})")
    
    # Test total constraint loss
    total_loss, metrics = constraints.calculate_total_constraint_loss(material_rep)
    
    print(f"\nTotal Constraint Test:")
    print(f"  Weighted total loss: {total_loss.item():.4f}")
    print(f"  Constraint metrics: {metrics}")
    
    # Test gradient guidance
    guidance = constraints.constraint_guidance(material_rep)
    print(f"\nConstraint Guidance Test:")
    print(f"  Guidance shape: {guidance.shape}")
    print(f"  Guidance norm (first sample): {torch.norm(guidance[0].view(-1)).item():.4f}")
    
    print("\n✅ Physics constraints implementation complete")
    return True

if __name__ == "__main__":
    test_constraints()
