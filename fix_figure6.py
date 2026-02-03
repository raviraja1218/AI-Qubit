import matplotlib.pyplot as plt
import numpy as np
import os

print("=== FIXING FIGURE 6: DISCOVERY FUNNEL ===")
print("Problem: Text overlapping in the funnel diagram")
print("Solution: Adjust layout and text positioning")

# Create improved funnel diagram
fig, ax = plt.subplots(figsize=(10, 8))

# Funnel data with better spacing
stages = [
    'Generated\n(1,000,000)', 
    'Composition Filter\n(100,000)', 
    'Structure Filter\n(10,000)', 
    'Electronic Filter\n(1,000)', 
    'DFT Validated\n(100)', 
    'Novel Materials\n(10)'
]
counts = [1000000, 100000, 10000, 1000, 100, 10]
retention_percent = [100.0, 10.0, 10.0, 10.0, 10.0, 10.0]  # Percent retained at each stage
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#59A14F', '#6B2737']

# Create horizontal funnel bars with better spacing
y_pos = np.arange(len(stages))
# Use log scale for widths to show exponential reduction
log_counts = np.log10(counts)
max_log = max(log_counts)
widths = [0.2 + 0.8 * (log_count / max_log) for log_count in log_counts]

bars = ax.barh(y_pos, widths, height=0.6, color=colors, edgecolor='black', linewidth=1.5)

# Set labels with better positioning
ax.set_yticks(y_pos)
ax.set_yticklabels(stages, fontsize=11, fontweight='bold')
ax.invert_yaxis()  # Top to bottom
ax.set_xlabel('Relative Scale (log$_{10}$)', fontsize=12, fontweight='bold')
ax.set_title('Topological Material Discovery Pipeline', fontsize=14, fontweight='bold', pad=20)

# Add count labels INSIDE bars (left-aligned)
for i, (bar, count) in enumerate(zip(bars, counts)):
    width = bar.get_width()
    # Position text inside bar at 10% from left edge
    ax.text(0.02, bar.get_y() + bar.get_height()/2,
            f'{count:,}',
            va='center', ha='left', 
            fontsize=10, fontweight='bold',
            color='white')
    
    # Add retention percentage between bars (except for first)
    if i > 0:
        # Calculate position between current and previous bar
        y_between = (y_pos[i-1] + y_pos[i]) / 2
        ax.text(0.5, y_between, 
                f'→ {retention_percent[i]:.1f}% →',
                va='center', ha='center',
                fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.7))

# Add stage descriptions on the right
stage_descriptions = [
    'AI-generated material candidates',
    'Chemical compatibility screening',
    'Crystal structure stability',
    'Topological invariant calculation',
    'Density functional theory validation',
    'Experimentally feasible candidates'
]

for i, desc in enumerate(stage_descriptions):
    ax.text(1.05, y_pos[i], desc,
            va='center', ha='left',
            fontsize=10, style='italic',
            transform=ax.get_yaxis_transform())

# Set x-axis limits and remove ticks
ax.set_xlim(0, 1.2)
ax.set_xticks([])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)

# Add grid for better readability
ax.grid(True, axis='x', alpha=0.2, linestyle='--')

# Add overall success rate annotation
success_rate = (counts[-1] / counts[0]) * 100
ax.text(0.5, -0.5, f'Overall Success Rate: {success_rate:.4f}%',
        transform=ax.transAxes,
        ha='center', va='center',
        fontsize=11, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3))

plt.tight_layout()

# Save the fixed figure
output_path = 'results/figures/fig6_discovery_funnel_fixed.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n✅ Fixed Figure 6 saved: {output_path}")

# Also create a simplified version
fig2, ax2 = plt.subplots(figsize=(8, 6))

# Simple vertical funnel
from matplotlib.patches import Wedge
import matplotlib.patches as patches

# Create funnel shape
funnel_bottom = 0.3
funnel_top = 0.7
funnel_widths = [0.8, 0.6, 0.4, 0.25, 0.15, 0.08]

for i, (count, width, color) in enumerate(zip(counts, funnel_widths, colors)):
    y_pos = 0.1 + i * 0.15
    rect = patches.Rectangle((0.5 - width/2, y_pos), width, 0.12,
                            facecolor=color, edgecolor='black', linewidth=1.5)
    ax2.add_patch(rect)
    
    # Add count
    ax2.text(0.5, y_pos + 0.06, f'{count:,}', 
             ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # Add stage label
    stage_name = stages[i].split('\\n')[0]
    ax2.text(0.5, y_pos + 0.02, stage_name,
             ha='center', va='top', fontsize=8)

ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')
ax2.set_title('Material Discovery Funnel (Simplified)', fontsize=12, fontweight='bold', pad=20)

# Add arrow between stages
for i in range(len(counts)-1):
    y1 = 0.1 + i * 0.15 + 0.12
    y2 = 0.1 + (i+1) * 0.15
    ax2.annotate('', xy=(0.5, y2), xytext=(0.5, y1),
                arrowprops=dict(arrowstyle='->', lw=1.5, color='gray'))

plt.tight_layout()
simple_path = 'results/figures/fig6_discovery_funnel_simple.png'
plt.savefig(simple_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ Simplified version saved: {simple_path}")

# Create comparison
print(f"\n📊 Figure 6 Options:")
print(f"   1. Detailed version: {output_path}")
print(f"   2. Simplified version: {simple_path}")
print(f"\n✅ Choose the one that fits better in your paper layout.")
print(f"   Both are now saved and ready for use.")
