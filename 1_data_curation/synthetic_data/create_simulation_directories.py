import pandas as pd
import json
import os
import numpy as np

# Load the aggregated synthetic data
df = pd.read_csv("1_data_curation/synthetic_data/batch_1/synthetic_devices.csv")
output_dir = "1_data_curation/synthetic_data/batch_1"

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

print(f"Processing {len(df)} simulations...")

# Create individual simulation directories
for i, row in df.iterrows():
    sim_dir = os.path.join(output_dir, f"simulation_{i+1:03d}")
    os.makedirs(sim_dir, exist_ok=True)
    
    # Create parameters.json
    params = {
        "simulation_id": i+1,
        "material_system": row["material_system"],
        "nanowire_length_nm": float(row["nanowire_length_nm"]),
        "nanowire_diameter_nm": float(row["nanowire_diameter_nm"]),
        "superconductor_thickness_nm": float(row["superconductor_thickness_nm"]),
        "magnetic_field_T": float(row["magnetic_field_T"]),
        "gate_voltage_V": float(row["gate_voltage_V"]),
        "disorder_parameter_meV": float(row["disorder_parameter_meV"]),
        "spin_orbit_coupling_meV_nm": float(row.get("spin_orbit_coupling_meV_nm", 20.0)),
        "chemical_potential_meV": float(row.get("chemical_potential_meV", -1.0))
    }
    
    # Create results.json with simulated physics
    gap = float(row["majorana_gap_meV"])
    topological = float(row["topological_invariant"]) > 0.5
    
    results = {
        "T1_ms": float(row["T1_ms"]),
        "T2_ms": float(row["T2_ms"]),
        "majorana_gap_meV": gap,
        "topological_invariant": 1.0 if topological else 0.0,
        "is_topological": topological,
        "quasiparticle_poisoning_rate": float(np.random.exponential(0.01)) if topological else 0.0,
        "coherence_limited_by": "topological_gap" if gap > 0.1 else "disorder",
        "simulation_success": True
    }
    
    # Save files
    with open(os.path.join(sim_dir, "parameters.json"), "w") as f:
        json.dump(params, f, indent=2)
    
    with open(os.path.join(sim_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # Create a simple wavefunction placeholder
    wavefunction_data = {
        "energy_levels": list(np.linspace(-0.5, 0.5, 10)),
        "majorana_zero_mode_presence": topological,
        "localization_length_nm": float(100 + np.random.randn() * 20) if topological else 0.0
    }
    
    with open(os.path.join(sim_dir, "wavefunction.json"), "w") as f:
        json.dump(wavefunction_data, f, indent=2)
    
    if (i+1) % 50 == 0:
        print(f"Created {i+1}/500 simulation directories")

print("✓ Created all 500 simulation directories")
