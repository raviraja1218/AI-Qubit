import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_topogen_architecture_diagram():
    """Create architecture diagram for TopoGen"""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(7, 9.5, 'TopoGen Architecture: Constrained Diffusion Model', 
            fontsize=16, fontweight='bold', ha='center')
    
    # Main components
    components = [
        (2.0, 8.0, "Input\nNoise", "lightblue", 1.2, 0.6),
        (4.0, 8.0, "Timestep\nEmbedding", "lightyellow", 1.2, 0.6),
        (6.0, 8.0, "UNet\nEncoder", "lightgreen", 2.0, 0.8),
        (8.5, 8.0, "UNet\nDecoder", "lightgreen", 2.0, 0.8),
        (11.0, 8.0, "Output\nMaterial", "lightcoral", 1.2, 0.6),
        (6.0, 6.0, "Attention\nBlocks", "orange", 1.5, 0.6),
        (11.0, 5.5, "Physics\nConstraints", "pink", 2.0, 1.0)
    ]
    
    # Draw components
    for x, y, label, color, width, height in components:
        rect = patches.Rectangle((x-width/2, y-height/2), width, height,
                                 linewidth=2, edgecolor='black',
                                 facecolor=color, alpha=0.8)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=9, ha='center', va='center')
    
    # Draw connections
    connections = [
        (2.0, 8.0, 4.0, 8.0),
        (4.0, 8.0, 6.0, 8.0),
        (6.0, 8.0, 8.5, 8.0),
        (8.5, 8.0, 11.0, 8.0),
        (6.0, 7.2, 6.0, 6.6),  # UNet to Attention
        (8.5, 7.2, 8.5, 6.6),  # UNet to Attention
        (11.0, 7.4, 11.0, 6.5),  # Output to Constraints
    ]
    
    for x1, y1, x2, y2 in connections:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', lw=2, color='blue', alpha=0.7))
    
    # Add diffusion process
    ax.text(7, 3.5, "Diffusion Process (1000 steps)", fontsize=11, fontweight='bold', ha='center')
    
    # Draw diffusion steps
    for i in range(5):
        x_pos = 2 + i * 2.5
        circle = patches.Circle((x_pos, 3.0), 0.3, facecolor='lightgray', edgecolor='black')
        ax.add_patch(circle)
        ax.text(x_pos, 3.0, f"t={i*250}", fontsize=8, ha='center', va='center')
        
        if i < 4:
            ax.annotate('', xy=(x_pos+2.5, 3.0), xytext=(x_pos+0.3, 3.0),
                        arrowprops=dict(arrowstyle='->', lw=1.5, color='red', alpha=0.6))
    
    # Add constraint details
    constraint_text = """Physics Constraints:
• Z₂ > 0.85 (Topological)
• Δ > 0.1 meV (Gap)
• E_form < -0.5 eV/atom (Stability)
• Interface compatibility > 0.7"""
    
    ax.text(11.0, 4.0, constraint_text, fontsize=9, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightpink", alpha=0.8))
    
    # Add UNet details
    unet_text = """UNet Architecture:
• 4 encoder/decoder levels
• Attention at bottlenecks
• Time conditioning
• ~8.7M parameters"""
    
    ax.text(6.0, 4.5, unet_text, fontsize=9, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))
    
    # Add parameter count
    ax.text(7, 1.0, "Denoising Diffusion Probabilistic Model (DDPM) | ~8.7M parameters", 
            fontsize=10, ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('architecture.png', dpi=300, bbox_inches='tight')
    plt.savefig('../../results/figures/fig3_components/topogen_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("TopoGen architecture diagram saved as:")
    print("  - architecture.png (local)")
    print("  - ../../results/figures/fig3_components/topogen_architecture.png (paper)")
    return True

if __name__ == "__main__":
    create_topogen_architecture_diagram()
    print("✅ TopoGen architecture diagram generated successfully")
