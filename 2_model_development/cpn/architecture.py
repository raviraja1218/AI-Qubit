import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_cpn_architecture_diagram():
    """Create architecture diagram for CPN"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(5, 9.5, 'CPN Architecture: Coherence Prediction Network', 
            fontsize=16, fontweight='bold', ha='center')
    
    # Layer coordinates and labels
    layers = [
        (1.0, 7.0, "Input\n14 Features", "lightblue"),
        (2.5, 7.0, "GCN Conv 1\n(14→64)", "lightgreen"),
        (4.0, 7.0, "GCN Conv 2\n(64→128)", "lightgreen"),
        (5.5, 7.0, "Global\nPooling", "lightyellow"),
        (5.5, 5.0, "LSTM Layer 1\n(128 units)", "orange"),
        (5.5, 3.5, "LSTM Layer 2\n(128 units)", "orange"),
        (7.0, 4.0, "FC Layer 1\n(128→256)", "lightcoral"),
        (8.0, 4.0, "FC Layer 2\n(256→128)", "lightcoral"),
        (9.0, 4.0, "Output Layer\n(128→4)", "lightcoral")
    ]
    
    # Draw layers
    for i, (x, y, label, color) in enumerate(layers):
        rect = patches.Rectangle((x-0.5, y-0.5), 1, 1, 
                                 linewidth=2, edgecolor='black', 
                                 facecolor=color, alpha=0.8)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=9, ha='center', va='center')
    
    # Draw connections
    connections = [
        (1.0, 7.0, 2.5, 7.0),
        (2.5, 7.0, 4.0, 7.0),
        (4.0, 7.0, 5.5, 7.0),
        (5.5, 7.0, 5.5, 5.0),
        (5.5, 5.0, 5.5, 3.5),
        (5.5, 3.5, 7.0, 4.0),
        (7.0, 4.0, 8.0, 4.0),
        (8.0, 4.0, 9.0, 4.0)
    ]
    
    for x1, y1, x2, y2 in connections:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', lw=2, color='blue', alpha=0.7))
    
    # Add feature information
    ax.text(1.0, 6.0, "Features:\n• Geometry\n• Materials\n• Field\n• Disorder", 
            fontsize=8, ha='center', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
    
    ax.text(9.0, 3.0, "Outputs:\n• T1 prediction\n• T2 prediction\n• Majorana gap\n• Topological prob", 
            fontsize=8, ha='center', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
    
    # Add parameter count
    ax.text(5, 1.5, "≈2.1M parameters | GNN + LSTM hybrid", 
            fontsize=10, ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('architecture.png', dpi=300, bbox_inches='tight')
    plt.savefig('../../results/figures/fig3_components/cpn_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("CPN architecture diagram saved as:")
    print("  - architecture.png (local)")
    print("  - ../../results/figures/fig3_components/cpn_architecture.png (paper)")
    return True

if __name__ == "__main__":
    create_cpn_architecture_diagram()
    print("✅ CPN architecture diagram generated successfully")
