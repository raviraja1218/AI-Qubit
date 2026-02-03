import pandas as pd
import numpy as np

def generate_physics_based_device(device_id):
    """Generate synthetic device with PHYSICAL relationships"""
    np.random.seed(device_id)
    
    # Geometric parameters (realistic ranges)
    length = np.random.uniform(500, 2000)  # nm
    diameter = np.random.uniform(20, 100)  # nm
    thickness = np.random.uniform(10, 50)  # nm
    disorder = np.random.uniform(0, 5)     # meV
    
    # Material type (0=InAs/Al, 1=Ge/Sn, 2=InSb/Al)
    material = np.random.choice([0, 1, 2])
    
    # Environmental parameters
    B_field = np.random.uniform(0.5, 2.0)  # Tesla
    gate_voltage = np.random.uniform(-2, 2)  # V
    
    # PHYSICS-BASED EQUATIONS (simplified but realistic)
    # T1 increases with length, decreases with disorder
    T1_base = 50.0  # ms baseline
    T1 = T1_base * (length/1000) * (1/(1 + disorder)) * np.random.uniform(0.8, 1.2)
    
    # T2 is typically 0.5-0.8 of T1 (quantum limit)
    T2 = T1 * np.random.uniform(0.5, 0.8)
    
    # Majorana gap depends on B-field and material
    if material == 0:  # InAs/Al
        gap_base = 0.2  # meV
    elif material == 1:  # Ge/Sn
        gap_base = 0.15  # meV
    else:  # InSb/Al
        gap_base = 0.25  # meV
    
    majorana_gap = gap_base * (B_field/1.0) * np.random.uniform(0.8, 1.2)
    
    # Topological probability (higher for proper conditions)
    topological_prob = 1.0 if (B_field > 0.8 and disorder < 3.0) else 0.0
    
    return {
        'device_id': f'synth_{device_id:04d}',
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

# Generate 1000 physics-based devices
devices = []
for i in range(1000):
    devices.append(generate_physics_based_device(i))

df = pd.DataFrame(devices)
df.to_csv('physics_based_data.csv', index=False)
print(f"Generated {len(df)} physics-based devices")
print(f"T1 range: {df.T1_ms.min():.1f} - {df.T1_ms.max():.1f} ms")
print(f"T2 range: {df.T2_ms.min():.1f} - {df.T2_ms.max():.1f} ms")
print(f"Topological devices: {df.topological_invariant.sum()} of {len(df)}")
