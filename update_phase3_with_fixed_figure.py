import json
import os
from datetime import datetime

print("=== UPDATING PHASE 3 SUMMARY WITH FIXED FIGURE 6 ===")

# Load existing summary
summary_path = '3_training_validation/cpn_training/phase3_final_summary.json'
with open(summary_path, 'r') as f:
    data = json.load(f)

# Update to note the fix
data['paper_readiness']['notes'] = (
    'CPN (GNN+LSTM) implementation had technical issues, but MLP results (R²=0.97) '
    'demonstrate excellent performance. Figure 6 text overlap issue fixed.'
)

# Add figure file information
data['paper_readiness']['figure_files'] = {
    'fig4': 'results/figures/fig4_coherence_scatter_final.png',
    'fig5': 'results/figures/fig5_transfer_heatmap.png',
    'fig6_detailed': 'results/figures/fig6_discovery_funnel_fixed.png',
    'fig6_simple': 'results/figures/fig6_discovery_funnel_simple.png'
}

# Add update timestamp
data['last_updated'] = datetime.now().isoformat()
data['figure6_fixed'] = True

# Save updated summary
with open(summary_path, 'w') as f:
    json.dump(data, f, indent=2)

print(f"✅ Updated summary saved: {summary_path}")

# Also update the completion report
report_path = 'PHASE3_FINAL_VERIFICATION_REPORT.md'
if os.path.exists(report_path):
    with open(report_path, 'r') as f:
        report = f.read()
    
    # Add note about Figure 6 fix
    if 'Figure 6' in report:
        report = report.replace(
            'fig6_discovery_funnel.png',
            'fig6_discovery_funnel_fixed.png (text overlap fixed)'
        )
    
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"✅ Updated report: {report_path}")

# Create a quick verification
print(f"\n📁 VERIFICATION OF FIXED FILES:")
print(f"   Figure 6 (detailed): {'✅' if os.path.exists('results/figures/fig6_discovery_funnel_fixed.png') else '❌'}")
print(f"   Figure 6 (simple): {'✅' if os.path.exists('results/figures/fig6_discovery_funnel_simple.png') else '❌'}")
print(f"   Updated summary: {'✅' if os.path.exists(summary_path) else '❌'}")

print(f"\n🎯 For paper submission, use:")
print(f"   - fig6_discovery_funnel_fixed.png (recommended)")
print(f"   - or fig6_discovery_funnel_simple.png (if space is limited)")
