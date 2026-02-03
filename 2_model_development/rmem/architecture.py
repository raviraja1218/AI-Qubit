import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_rmem_architecture_diagram():
    """Create architecture diagram for RMEM"""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(7, 9.5, 'RMEM Architecture: Real-time Error Mitigation Controller', 
            fontsize=16, fontweight='bold', ha='center')
    
    # Main components
    components = [
        (2.0, 8.0, "Input\nSequence\n50×8", "lightblue", 1.5, 1.0),
        (4.5, 8.0, "LSTM\nLayer 1\n128 units", "lightgreen", 1.5, 1.0),
        (7.0, 8.0, "LSTM\nLayer 2\n128 units", "lightgreen", 1.5, 1.0),
        (9.5, 8.0, "Attention\nMechanism", "orange", 1.5, 1.0),
        (12.0, 8.0, "Output\nHeads", "lightcoral", 2.0, 1.0),
        (4.0, 6.0, "Temporal\nConvolution", "lightyellow", 1.8, 0.8),
        (8.0, 6.0, "Early Warning\nPredictor", "pink", 1.8, 0.8),
        (12.0, 5.0, "Control\nActions", "lightgreen", 1.8, 0.8)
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
        (2.0, 8.0, 4.5, 8.0),
        (4.5, 8.0, 7.0, 8.0),
        (7.0, 8.0, 9.5, 8.0),
        (9.5, 8.0, 12.0, 8.0),
        (7.0, 7.5, 4.0, 6.5),  # LSTM2 to Temporal Conv
        (9.5, 7.5, 8.0, 6.5),  # Attention to Early Warning
        (12.0, 7.5, 12.0, 5.8),  # Output to Control
    ]
    
    for x1, y1, x2, y2 in connections:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', lw=2, color='blue', alpha=0.7))
    
    # Add input details
    input_features = """Input Features (per timestep):
• Parity measurement (±1)
• Measurement confidence
• Parity type (X/Z)
• Qubit indices (2)
• Step in sequence
• Time since error"""
    
    ax.text(2.0, 6.5, input_features, fontsize=8, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    # Add output details
    output_details = """Output Heads:
• Error probabilities (3 types):
  - Quasiparticle poisoning
  - Parity flip
  - Decoherence
• Control actions (4)
• Early warnings (3 steps ahead)"""
    
    ax.text(12.0, 6.5, output_details, fontsize=8, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.8))
    
    # Add real-time performance
    perf_text = """Real-time Requirements:
• Latency: < 50 ms per decision
• Sequence length: 50 steps history
• Throughput: > 100 seq/sec
• Memory: < 2 GB GPU"""
    
    ax.text(7, 4.0, perf_text, fontsize=9, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    # Add measurement-based braiding context
    braiding_text = """Context: Measurement-based Braiding
• 4-qubit topological array
• Parity measurements only
• Adaptive sequencing
• Error propagation tracking"""
    
    ax.text(7, 2.0, braiding_text, fontsize=9, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
    
    # Add parameter count
    ax.text(7, 0.5, "LSTM Controller | ~1.4M parameters | <50ms latency", 
            fontsize=10, ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('architecture.png', dpi=300, bbox_inches='tight')
    plt.savefig('../../results/figures/fig3_components/rmem_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("RMEM architecture diagram saved as:")
    print("  - architecture.png (local)")
    print("  - ../../results/figures/fig3_components/rmem_architecture.png (paper)")
    return True

if __name__ == "__main__":
    create_rmem_architecture_diagram()
    print("✅ RMEM architecture diagram generated successfully")
