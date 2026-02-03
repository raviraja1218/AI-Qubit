import pandas as pd
import numpy as np

def generate_better_physics_device(device_id):
    """Generate synthetic device with STRONGER PHYSICAL relationships"""
    np.random.seed(device_id)
    
    # 1. Generate INDEPENDENT parameters with realistic ranges
    length = np.random.uniform(500, 2000)  # nm
    diameter = np.random.uniform(20, 100)  # nm
    thickness = np.random.uniform(10, 50)  # nm
    disorder = np.random.uniform(0, 5)     # meV
    
    # Material type (0=InAs/Al, 1=Ge/Sn, 2=InSb/Al)
    material = np.random.choice([0, 1, 2])
    
    # Environmental parameters
    B_field = np.random.uniform(0.5, 2.0)  # Tesla
    gate_voltage = np.random.uniform(-2, 2)  # V
    
    # 2. STRONGER PHYSICS-BASED EQUATIONS
    # Base T1 depends strongly on length and inversely on disorder
    T1_base = 100.0  # ms baseline for perfect conditions
    
    # Length effect: longer nanowires = longer T1 (up to 2x)
    length_factor = 0.5 + 1.5 * (length - 500) / (2000 - 500)  # 0.5 to 2.0
    
    # Disorder effect: more disorder = shorter T1 (down to 0.2x)
    disorder_factor = 1.0 / (1.0 + 0.5 * disorder)  # 1.0 to ~0.3
    
    # Material effect
    if material == 0:  # InAs/Al - best coherence
        material_factor = 1.2
    elif material == 1:  # Ge/Sn - medium
        material_factor = 0.9
    else:  # InSb/Al - worst
        material_factor = 0.7
    
    # Calculate T1 with clear relationship
    T1 = T1_base * length_factor * disorder_factor * material_factor * np.random.uniform(0.9, 1.1)
    
    # T2 is 0.4-0.7 of T1 (quantum limit)
    T2_factor = 0.4 + 0.3 * (B_field - 0.5) / (2.0 - 0.5)  # Better B-field = better T2/T1 ratio
    T2 = T1 * T2_factor * np.random.uniform(0.95, 1.05)
    
    # Majorana gap depends strongly on B-field
    if material == 0:  # InAs/Al
        gap_base = 0.2  # meV
    elif material == 1:  # Ge/Sn
        gap_base = 0.15  # meV
    else:  # InSb/Al
        gap_base = 0.25  # meV
    
    # Gap increases with B-field up to saturation
    B_factor = 0.5 + 1.5 * (B_field - 0.5) / (2.0 - 0.5)  # 0.5 to 2.0
    majorana_gap = gap_base * B_factor * np.random.uniform(0.9, 1.1)
    
    # Topological probability: high for proper conditions
    topological_prob = 1.0 if (B_field > 1.0 and disorder < 2.0 and material != 2) else 0.0
    
    return {
        'device_id': f'better_{device_id:04d}',
        'material_system': ['InAs/Al', 'Ge/Sn', 'InSb/Al'][material],
        'nanowire_length_nm': length,
        'nanowire_diameter_nm': diameter,
        'superconductor_thickness_nm': thickness,
        'T1_ms': T1,
        'T2_ms': T2,
        'majorana_gap_meV': majorana_gap,
        'magnetic_field_T': B_field,
        'gate_voltage_V': gate_voltage,
        'disorder_parameter_meV': disorder,
        'topological_invariant': topological_prob
    }

# Generate 1000 better devices
print("Generating better synthetic data with STRONGER relationships...")
devices = []
for i in range(1000):
    devices.append(generate_better_physics_device(i))

df_better = pd.DataFrame(devices)

# Verify relationships
print(f"\n=== VERIFYING RELATIONSHIPS ===")
print(f"Generated {len(df_better)} devices")

# Check correlations
corr_length_t1 = np.corrcoef(df_better['nanowire_length_nm'], df_better['T1_ms'])[0, 1]
corr_disorder_t1 = np.corrcoef(df_better['disorder_parameter_meV'], df_better['T1_ms'])[0, 1]
corr_t1_t2 = np.corrcoef(df_better['T1_ms'], df_better['T2_ms'])[0, 1]

print(f"Correlation Length-T1: {corr_length_t1:.3f} (should be positive)")
print(f"Correlation Disorder-T1: {corr_disorder_t1:.3f} (should be negative)")
print(f"Correlation T1-T2: {corr_t1_t2:.3f} (should be positive ~0.8-0.9)")

# Save
df_better.to_csv('better_physics_data.csv', index=False)
print(f"\n✅ Better data saved: better_physics_data.csv")

# Show sample
print(f"\n=== SAMPLE DATA ===")
print(df_better.head())
print(f"\nT1 range: {df_better.T1_ms.min():.1f} - {df_better.T1_ms.max():.1f} ms")
print(f"T2 range: {df_better.T2_ms.min():.1f} - {df_better.T2_ms.max():.1f} ms")
print(f"Topological devices: {df_better.topological_invariant.sum():.0f} of {len(df_better)}")
