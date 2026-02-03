#!/usr/bin/env python3
"""
Create Chart 2: Speed Comparison for Paper
"""
import matplotlib.pyplot as plt
import numpy as np

# Data from benchmark results
methods = ['MLP (Ours)', 'k·p Model', 'Kwant Simulation', 'Schrödinger-Poisson']
times_ms = [0.5, 100, 1000, 3600]  # Time per prediction in ms
speedup = [1, 200, 2000, 7200]  # Speedup factor

# Create figure
plt.figure(figsize=(10, 6))

# Bar chart (log scale)
x_pos = np.arange(len(methods))
bars = plt.bar(x_pos, times_ms, color=['#2ca02c', '#ff7f0e', '#1f77b4', '#d62728'])

# Add value labels
for i, (bar, time, sp) in enumerate(zip(bars, times_ms, speedup)):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height * 1.05,
             f'{time:.1f} ms\n({sp:,}× slower)',
             ha='center', va='bottom', fontsize=9)

# Set log scale for y-axis
plt.yscale('log')

# Labels and title
plt.ylabel('Prediction Time per Device (ms, log scale)', fontsize=12)
plt.title('Computational Speed Comparison: MLP vs Physics-Based Methods', fontsize=14, fontweight='bold')
plt.xticks(x_pos, methods, fontsize=11)

# Add grid
plt.grid(True, alpha=0.3, which='both', axis='y')

# Add annotations
plt.annotate('7200× faster than\nSchrödinger-Poisson',
             xy=(3, 3600), xytext=(2, 10000),
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
             fontsize=10, fontweight='bold', color='red')

plt.annotate('Real-time capable\n(<1 ms prediction)',
             xy=(0, 0.5), xytext=(0.5, 10),
             arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
             fontsize=10, fontweight='bold', color='green')

plt.tight_layout()

# Save figure
output_path = '/home/raviraja/ai_topology_ml/results/figures/chart2_speed_comparison.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Chart 2 saved to: {output_path}")
print("Chart dimensions: 10x6 inches, 300 DPI")
