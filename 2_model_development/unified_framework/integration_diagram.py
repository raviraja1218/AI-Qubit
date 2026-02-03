import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os

def create_unified_framework_diagram():
    """Create unified framework diagram (Figure 3 for paper)"""
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Title
    ax.text(8, 11.5, 'Unified AI Framework for Topological Qubit Design', 
            fontsize=18, fontweight='bold', ha='center')
    ax.text(8, 11.0, 'CPN + TopoGen + RMEM Integration', 
            fontsize=14, ha='center', style='italic')
    
    # Main components positions
    components = {
        'CPN': {
            'pos': (3, 9),
            'size': (2.5, 1.5),
            'color': 'lightblue',
            'label': 'CPN\nCoherence Prediction\nGNN + LSTM'
        },
        'TopoGen': {
            'pos': (13, 9),
            'size': (2.5, 1.5),
            'color': 'lightgreen',
            'label': 'TopoGen\nMaterial Discovery\nConstrained Diffusion'
        },
        'RMEM': {
            'pos': (8, 3),
            'size': (2.5, 1.5),
            'color': 'lightcoral',
            'label': 'RMEM\nError Mitigation\nLSTM Controller'
        },
        'Database': {
            'pos': (8, 7),
            'size': (3, 2),
            'color': 'lightyellow',
            'label': 'Central Database\n• Device Parameters\n• Material Properties\n• Error Logs\n• Training Data'
        },
        'Experimental': {
            'pos': (3, 3),
            'size': (2, 1),
            'color': 'lightgray',
            'label': 'Experimental\nValidation'
        },
        'Fabrication': {
            'pos': (13, 3),
            'size': (2, 1),
            'color': 'lightgray',
            'label': 'Device\nFabrication'
        }
    }
    
    # Draw components
    for name, info in components.items():
        x, y = info['pos']
        width, height = info['size']
        color = info['color']
        label = info['label']
        
        # Draw rectangle
        rect = patches.Rectangle((x - width/2, y - height/2), width, height,
                                 linewidth=3, edgecolor='black',
                                 facecolor=color, alpha=0.8)
        ax.add_patch(rect)
        
        # Add label
        ax.text(x, y, label, fontsize=10 if name == 'Database' else 9,
                ha='center', va='center', fontweight='bold' if name in ['CPN', 'TopoGen', 'RMEM'] else 'normal')
    
    # Draw connections with arrows
    connections = [
        # From Database to components
        ('Database', 'CPN', 'black', 'Device\nParameters', 'solid'),
        ('Database', 'TopoGen', 'black', 'Material\nDatabase', 'solid'),
        ('Database', 'RMEM', 'black', 'Error\nLogs', 'solid'),
        
        # Between AI components
        ('CPN', 'TopoGen', 'blue', 'Optimal\nParameters', 'dashed'),
        ('TopoGen', 'CPN', 'green', 'New\nMaterials', 'dashed'),
        ('CPN', 'RMEM', 'red', 'Coherence\nPredictions', 'dashed'),
        
        # To/from experimental
        ('CPN', 'Experimental', 'gray', 'Predicted\nCoherence', 'dotted'),
        ('Experimental', 'Database', 'gray', 'Measured\nData', 'dotted'),
        
        # To/from fabrication
        ('TopoGen', 'Fabrication', 'gray', 'Material\nDesigns', 'dotted'),
        ('Fabrication', 'Database', 'gray', 'Fabricated\nDevices', 'dotted'),
        
        # Feedback loops
        ('RMEM', 'Database', 'purple', 'Error\nPatterns', 'dashdot'),
        ('Experimental', 'RMEM', 'purple', 'Real\nMeasurements', 'dashdot'),
    ]
    
    # Draw connections
    for src, dst, color, label, style in connections:
        src_info = components[src]
        dst_info = components[dst]
        
        src_x, src_y = src_info['pos']
        dst_x, dst_y = dst_info['pos']
        
        # Calculate direction for arrow placement
        dx = dst_x - src_x
        dy = dst_y - src_y
        dist = np.sqrt(dx*dx + dy*dy)
        
        # Normalize and set arrow position
        if dist > 0:
            norm_dx = dx / dist
            norm_dy = dy / dist
            
            # Start from edge of source
            start_x = src_x + norm_dx * src_info['size'][0]/2
            start_y = src_y + norm_dy * src_info['size'][1]/2
            
            # End at edge of destination
            end_x = dst_x - norm_dx * dst_info['size'][0]/2
            end_y = dst_y - norm_dy * dst_info['size'][1]/2
            
            # Draw arrow
            ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                        arrowprops=dict(arrowstyle='->', lw=2, color=color,
                                       linestyle=style, alpha=0.8))
            
            # Add label at midpoint
            mid_x = (start_x + end_x) / 2
            mid_y = (start_y + end_y) / 2
            
            # Offset perpendicular to arrow
            offset = 0.3
            if abs(dx) > abs(dy):  # More horizontal
                label_x = mid_x
                label_y = mid_y + offset
            else:  # More vertical
                label_x = mid_x + offset
                label_y = mid_y
            
            ax.text(label_x, label_y, label, fontsize=8, ha='center', va='center',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.9))
    
    # Add data flow description
    flow_text = """Data Flow:
• Blue: Coherence optimization loop
• Green: Material discovery loop  
• Red: Error mitigation loop
• Purple: Real-time feedback
• Black: Database queries
• Gray: Experimental validation"""
    
    ax.text(2, 1.5, flow_text, fontsize=9, ha='left', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9))
    
    # Add component details
    detail_text = """Component Details:
CPN: Predicts T₁, T₂ from device parameters
TopoGen: Generates novel topological materials
RMEM: Real-time error mitigation for braiding
Database: Central hub for all data"""
    
    ax.text(14, 1.5, detail_text, fontsize=9, ha='left', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9))
    
    # Add phase information
    phase_text = """Development Phases:
Phase 1: Data Curation (Complete)
Phase 2: Model Development (Current)
Phase 3: Training & Validation
Phase 4: Integration & Testing
Phase 5: Paper Preparation"""
    
    ax.text(8, 0.8, phase_text, fontsize=9, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))
    
    plt.tight_layout()
    
    # Save figures
    os.makedirs('../../results/figures', exist_ok=True)
    
    # High resolution for paper
    plt.savefig('../../results/figures/fig3_unified_framework.png', 
                dpi=300, bbox_inches='tight')
    
    # Lower resolution for quick view
    plt.savefig('../../results/figures/fig3_unified_framework_preview.png',
                dpi=150, bbox_inches='tight')
    
    # Also save locally
    plt.savefig('unified_framework.png', dpi=300, bbox_inches='tight')
    
    plt.close()
    
    print("Unified framework diagram saved as:")
    print("  - unified_framework.png (local)")
    print("  - ../../results/figures/fig3_unified_framework.png (paper, 300 DPI)")
    print("  - ../../results/figures/fig3_unified_framework_preview.png (preview, 150 DPI)")
    
    return True

def create_simplified_diagram():
    """Create a simplified version for presentations"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(6, 9.5, 'AI-Driven Topological Qubit Design Framework', 
            fontsize=16, fontweight='bold', ha='center')
    
    # Three main components in triangle
    components = [
        (6, 8, 'CPN\nCoherence\nPrediction', 'lightblue'),
        (2, 4, 'TopoGen\nMaterial\nDiscovery', 'lightgreen'),
        (10, 4, 'RMEM\nError\nMitigation', 'lightcoral'),
        (6, 4, 'Central\nDatabase', 'lightyellow')
    ]
    
    for x, y, label, color in components:
        circle = patches.Circle((x, y), 1.2, facecolor=color, 
                               edgecolor='black', linewidth=2, alpha=0.8)
        ax.add_patch(circle)
        ax.text(x, y, label, fontsize=9, ha='center', va='center', fontweight='bold')
    
    # Draw connections
    connections = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
    component_pos = [(6,8), (2,4), (10,4), (6,4)]
    
    for i, j in connections:
        x1, y1 = component_pos[i]
        x2, y2 = component_pos[j]
        ax.plot([x1, x2], [y1, y2], 'k-', alpha=0.5, linewidth=1.5)
    
    # Add arrows to show direction
    ax.annotate('', xy=(6, 6.8), xytext=(6, 7.8),
                arrowprops=dict(arrowstyle='->', lw=2, color='blue'))
    ax.annotate('', xy=(4, 5), xytext=(6, 5),
                arrowprops=dict(arrowstyle='->', lw=2, color='green'))
    ax.annotate('', xy=(8, 5), xytext=(6, 5),
                arrowprops=dict(arrowstyle='->', lw=2, color='red'))
    
    # Add labels to arrows
    ax.text(6.2, 7.3, 'Predict', fontsize=8, color='blue')
    ax.text(5, 5.2, 'Design', fontsize=8, color='green')
    ax.text(7, 5.2, 'Mitigate', fontsize=8, color='red')
    
    # Add overall description
    desc_text = """Integrated Framework for:
• Predicting qubit coherence (CPN)
• Discovering novel materials (TopoGen)
• Real-time error mitigation (RMEM)
• Closed-loop optimization"""
    
    ax.text(6, 1.5, desc_text, fontsize=10, ha='center', va='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9))
    
    plt.tight_layout()
    plt.savefig('../../results/figures/fig3_simplified.png', dpi=300, bbox_inches='tight')
    plt.savefig('simplified_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("  - ../../results/figures/fig3_simplified.png (simplified version)")
    print("  - simplified_diagram.png (local simplified)")
    
    return True

if __name__ == "__main__":
    print("Creating unified framework diagrams...")
    create_unified_framework_diagram()
    create_simplified_diagram()
    print("✅ Unified framework diagrams generated successfully")
