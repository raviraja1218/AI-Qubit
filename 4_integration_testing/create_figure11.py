#!/usr/bin/env python3
"""
Create Figure 11: Integration Framework Diagram
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# Set up the figure
fig, ax = plt.subplots(figsize=(12, 8))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10)
ax.axis('off')

# Colors
cpn_color = '#1f77b4'  # Blue
topogen_color = '#2ca02c'  # Green
rmem_color = '#d62728'  # Red
hub_color = '#ff7f0e'  # Orange

# Draw components
# CPN (left)
cpn_box = FancyBboxPatch((1, 4), 2.5, 2, 
                        boxstyle="round,pad=0.1",
                        facecolor=cpn_color, alpha=0.8,
                        edgecolor='black', linewidth=2)
ax.add_patch(cpn_box)
ax.text(2.25, 5, 'CPN\nCoherence\nPrediction', 
        ha='center', va='center', fontsize=12, fontweight='bold', color='white')

# TopoGen (top)
topogen_box = FancyBboxPatch((4.5, 6), 2.5, 2,
                           boxstyle="round,pad=0.1",
                           facecolor=topogen_color, alpha=0.8,
                           edgecolor='black', linewidth=2)
ax.add_patch(topogen_box)
ax.text(5.75, 7, 'TopoGen\nMaterial\nDiscovery', 
        ha='center', va='center', fontsize=12, fontweight='bold', color='white')

# RMEM (right)
rmem_box = FancyBboxPatch((8, 4), 2.5, 2,
                         boxstyle="round,pad=0.1",
                         facecolor=rmem_color, alpha=0.8,
                         edgecolor='black', linewidth=2)
ax.add_patch(rmem_box)
ax.text(9.25, 5, 'RMEM\nError\nMitigation', 
        ha='center', va='center', fontsize=12, fontweight='bold', color='white')

# Central hub
hub_circle = patches.Circle((5.75, 4), 1.5, 
                           facecolor=hub_color, alpha=0.7,
                           edgecolor='black', linewidth=2)
ax.add_patch(hub_circle)
ax.text(5.75, 4, 'Unified\nDatabase', 
        ha='center', va='center', fontsize=11, fontweight='bold', color='white')

# Data flow arrows
# CPN -> TopoGen
ax.annotate('', xy=(5, 6), xytext=(3.5, 5),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.text(4.25, 5.5, 'Coherence\nconstraints', fontsize=9, ha='center')

# TopoGen -> RMEM
ax.annotate('', xy=(8, 5), xytext=(7, 7),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.text(7.5, 6, 'Material\nproperties', fontsize=9, ha='center')

# RMEM -> CPN
ax.annotate('', xy=(3.5, 4), xytext=(8, 4),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.text(5.75, 3.5, 'Error statistics', fontsize=9, ha='center')

# Hub connections
ax.annotate('', xy=(5, 5.5), xytext=(5.75, 5.5),
            arrowprops=dict(arrowstyle='->', lw=1.5, color=hub_color, alpha=0.7))
ax.annotate('', xy=(6.5, 5.5), xytext=(5.75, 5.5),
            arrowprops=dict(arrowstyle='->', lw=1.5, color=hub_color, alpha=0.7))
ax.annotate('', xy=(5.75, 2.5), xytext=(5.75, 3.5),
            arrowprops=dict(arrowstyle='->', lw=1.5, color=hub_color, alpha=0.7))
ax.annotate('', xy=(5.75, 5.5), xytext=(5.75, 3.5),
            arrowprops=dict(arrowstyle='->', lw=1.5, color=hub_color, alpha=0.7))

# Input/Output labels
ax.text(0.5, 8, 'Input:\nDevice parameters,\nMaterial constraints', 
        fontsize=10, ha='left', va='center', bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray'))
ax.text(10.5, 8, 'Output:\nOptimized designs,\nNovel materials,\nError-corrected operations', 
        fontsize=10, ha='right', va='center', bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray'))

# Title
ax.text(6, 9.5, 'AI-Driven Topological Qubit Design Framework', 
        fontsize=14, fontweight='bold', ha='center')

plt.tight_layout()

# Save figure
output_path = '/home/raviraja/ai_topology_ml/results/figures/fig11_integration_framework.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Figure 11 saved to: {output_path}")
print("Figure dimensions: 12x8 inches, 300 DPI")
print("Format: PNG with transparency")
