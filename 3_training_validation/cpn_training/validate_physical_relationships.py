import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('physics_based_data.csv')

print("=== PHYSICAL RELATIONSHIP VALIDATION ===")
print(f"Total devices: {len(df)}")

# Check correlations
correlations = {
    'T1 vs Length': np.corrcoef(df['nanowire_length_nm'], df['T1_ms'])[0,1],
    'T1 vs Disorder': np.corrcoef(df['disorder_parameter_meV'], df['T1_ms'])[0,1],
    'T2 vs T1': np.corrcoef(df['T1_ms'], df['T2_ms'])[0,1],
    'Gap vs B-field': np.corrcoef(df['magnetic_field_T'], df['majorana_gap_meV'])[0,1]
}

for name, corr in correlations.items():
    print(f"{name}: {corr:.3f}")

# Verify physical constraints
print(f"\n=== PHYSICAL CONSTRAINT CHECK ===")
t2_lt_t1 = (df['T2_ms'] <= df['T1_ms']).all()
print(f"T2 ≤ T1: {t2_lt_t1} ({t2_lt_t1*100}%)")

t2_reasonable = ((df['T2_ms'] >= 0.3*df['T1_ms']) & (df['T2_ms'] <= 0.9*df['T1_ms'])).mean()
print(f"T2 in [0.3T1, 0.9T1]: {t2_reasonable:.1%}")

# Create validation plot
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# T1 vs Length
axes[0,0].scatter(df['nanowire_length_nm'], df['T1_ms'], alpha=0.6)
axes[0,0].set_xlabel('Nanowire Length (nm)')
axes[0,0].set_ylabel('T1 (ms)')
axes[0,0].set_title(f'T1 vs Length (corr: {correlations["T1 vs Length"]:.3f})')

# T1 vs Disorder
axes[0,1].scatter(df['disorder_parameter_meV'], df['T1_ms'], alpha=0.6)
axes[0,1].set_xlabel('Disorder (meV)')
axes[0,1].set_ylabel('T1 (ms)')
axes[0,1].set_title(f'T1 vs Disorder (corr: {correlations["T1 vs Disorder"]:.3f})')

# T2 vs T1
axes[1,0].scatter(df['T1_ms'], df['T2_ms'], alpha=0.6)
axes[1,0].plot([df['T1_ms'].min(), df['T1_ms'].max()], 
               [df['T1_ms'].min(), df['T1_ms'].max()], 'r--', label='T2 = T1')
axes[1,0].plot([df['T1_ms'].min(), df['T1_ms'].max()], 
               [0.5*df['T1_ms'].min(), 0.5*df['T1_ms'].max()], 'g--', label='T2 = 0.5T1')
axes[1,0].set_xlabel('T1 (ms)')
axes[1,0].set_ylabel('T2 (ms)')
axes[1,0].legend()
axes[1,0].set_title(f'T2 vs T1 (corr: {correlations["T2 vs T1"]:.3f})')

# Gap vs B-field
axes[1,1].scatter(df['magnetic_field_T'], df['majorana_gap_meV'], alpha=0.6)
axes[1,1].set_xlabel('Magnetic Field (T)')
axes[1,1].set_ylabel('Majorana Gap (meV)')
axes[1,1].set_title(f'Gap vs B-field (corr: {correlations["Gap vs B-field"]:.3f})')

plt.tight_layout()
plt.savefig('physics_validation.png', dpi=150, bbox_inches='tight')
print(f"\nValidation plot saved: physics_validation.png")

# Save validation results
validation_results = {
    'correlations': correlations,
    'constraints': {
        't2_lt_t1': bool(t2_lt_t1),
        't2_reasonable_fraction': float(t2_reasonable)
    },
    'data_summary': {
        'n_devices': len(df),
        't1_range': [float(df['T1_ms'].min()), float(df['T1_ms'].max())],
        't2_range': [float(df['T2_ms'].min()), float(df['T2_ms'].max())],
        'topological_count': int(df['topological_invariant'].sum())
    }
}

import json
with open('physics_validation.json', 'w') as f:
    json.dump(validation_results, f, indent=2)

print(f"\nValidation results saved: physics_validation.json")
