#!/usr/bin/env python3
"""
Generate synthetic topological qubit data - Final fixed version
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
import random
from tqdm import tqdm

def generate_parameter_sets(num_simulations=500):
    """Generate random parameter sets for simulations"""
    print(f"Generating {num_simulations} parameter sets...")
    
    parameter_sets = []
    
    # Define parameter ranges based on experimental devices
    material_systems = ['InAs/Al', 'Ge/Sn', 'InSb/Al', 'Ge/Al', 'InAs/Pb', 'Ge/Pb']
    
    for i in range(num_simulations):
        material = random.choice(material_systems)
        
        # Set base parameters based on material system
        if 'InAs' in material:
            base_t1 = random.uniform(40, 100)
            base_gap = random.uniform(0.1, 0.2)
        elif 'Ge' in material:
            base_t1 = random.uniform(60, 120)
            base_gap = random.uniform(0.15, 0.25)
        elif 'InSb' in material:
            base_t1 = random.uniform(30, 80)
            base_gap = random.uniform(0.08, 0.18)
        else:
            base_t1 = random.uniform(50, 90)
            base_gap = random.uniform(0.12, 0.22)
        
        params = {
            'simulation_id': i + 1,
            'device_id': f'SYNTH_{i+1:04d}',
            'material_system': material,
            'nanowire_length_nm': random.choice([500, 800, 1000, 1200, 1500, 1800, 2000]),
            'nanowire_diameter_nm': random.choice([20, 30, 40, 50, 60, 70, 80, 90, 100]),
            'superconductor_thickness_nm': random.choice([10, 15, 20, 25, 30, 35, 40, 45, 50]),
            'magnetic_field_T': round(random.uniform(0.5, 2.0), 2),
            'gate_voltage_V': round(random.uniform(-2.0, 2.0), 2),
            'disorder_parameter_meV': random.choice([0, 1, 2, 3, 4, 5]),
            'base_t1_ms': float(base_t1),
            'base_gap_meV': float(base_gap)
        }
        parameter_sets.append(params)
    
    return parameter_sets

def calculate_coherence_from_params(params):
    """Calculate coherence times from device parameters"""
    
    # Extract parameters
    L = params['nanowire_length_nm'] / 1000.0  # Convert to microns
    D = params['nanowire_diameter_nm'] / 100.0  # Normalize
    t_sc = params['superconductor_thickness_nm'] / 20.0  # Normalize
    B = params['magnetic_field_T']
    disorder = params['disorder_parameter_meV']
    
    # Physics-inspired coherence model
    
    # Geometric factor (longer, thinner wires have better coherence)
    geom_factor = np.exp(-10/L) * (1.0 - 0.3*(D-0.5)**2)
    
    # Magnetic field dependence (optimal at intermediate fields)
    B_factor = 1.0 - 0.2*(B-1.0)**2
    
    # Disorder factor
    disorder_factor = np.exp(-disorder/3.0)
    
    # Superconductor thickness factor
    sc_factor = 1.0 - 0.1*abs(t_sc - 1.0)
    
    # Base T1 from material system
    base_t1 = params['base_t1_ms']
    
    # Calculate T1
    T1 = base_t1 * geom_factor * B_factor * disorder_factor * sc_factor
    T1 *= random.uniform(0.9, 1.1)  # Add some randomness
    
    # T2 is typically 0.3-0.6 of T1 for topological qubits
    T2_ratio = 0.4 + 0.2 * np.sin(L) * np.cos(D)  # Oscillatory dependence
    T2 = T1 * T2_ratio * random.uniform(0.9, 1.1)
    
    # Majorana gap depends on parameters
    base_gap = params['base_gap_meV']
    gap = base_gap * (1.0 - 0.1*disorder) * (0.9 + 0.2*B/2.0)
    gap *= random.uniform(0.85, 1.15)
    
    # Determine if topological (gap > threshold)
    topological = 1 if gap > 0.1 else 0
    
    return float(T1), float(T2), float(gap), int(topological)

def main():
    # Create output directory
    output_dir = Path('1_data_curation/synthetic_data/batch_1')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate parameter sets
    num_simulations = 500
    print(f"Generating {num_simulations} synthetic topological qubit devices...")
    
    param_sets = generate_parameter_sets(num_simulations)
    
    # Run simulations
    results = []
    for params in tqdm(param_sets, desc="Generating devices"):
        T1, T2, gap, topological = calculate_coherence_from_params(params)
        
        result = {
            'simulation_id': int(params['simulation_id']),
            'device_id': params['device_id'],
            'material_system': params['material_system'],
            'nanowire_length_nm': int(params['nanowire_length_nm']),
            'nanowire_diameter_nm': int(params['nanowire_diameter_nm']),
            'superconductor_thickness_nm': int(params['superconductor_thickness_nm']),
            'T1_ms': T1,
            'T2_ms': T2,
            'majorana_gap_meV': gap,
            'magnetic_field_T': float(params['magnetic_field_T']),
            'gate_voltage_V': float(params['gate_voltage_V']),
            'disorder_parameter_meV': int(params['disorder_parameter_meV']),
            'topological_invariant': topological,
            'coherence_quality': float(T2/T1)  # Figure of merit
        }
        
        results.append(result)
        
        # Create individual simulation directory
        sim_dir = output_dir / f"simulation_{params['simulation_id']:03d}"
        sim_dir.mkdir(exist_ok=True)
        
        # Save individual results
        with open(sim_dir / 'parameters.json', 'w') as f:
            json.dump(params, f, indent=2)
        
        with open(sim_dir / 'results.json', 'w') as f:
            json.dump(result, f, indent=2)
    
    # Save combined results
    df = pd.DataFrame(results)
    
    # Save as CSV
    csv_path = output_dir / 'synthetic_devices.csv'
    df.to_csv(csv_path, index=False)
    
    # Save as JSON
    json_path = output_dir / 'synthetic_devices.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save parameters
    params_df = pd.DataFrame(param_sets)
    params_df.to_csv(output_dir / 'simulation_parameters.csv', index=False)
    
    # Generate statistics
    stats = {
        'total_simulations': len(results),
        'topological_count': int(df['topological_invariant'].sum()),
        'avg_T1_ms': float(df['T1_ms'].mean()),
        'avg_T2_ms': float(df['T2_ms'].mean()),
        'avg_gap_meV': float(df['majorana_gap_meV'].mean()),
        'material_distribution': df['material_system'].value_counts().to_dict(),
        'topological_by_material': df.groupby('material_system')['topological_invariant'].mean().apply(float).to_dict()
    }
    
    with open(output_dir / 'statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n" + "="*60)
    print("SYNTHETIC DATA GENERATION COMPLETE")
    print("="*60)
    print(f"Total devices generated: {len(results)}")
    print(f"Topological devices: {stats['topological_count']} ({stats['topological_count']/len(results)*100:.1f}%)")
    print(f"Average T1: {stats['avg_T1_ms']:.1f} ms")
    print(f"Average T2: {stats['avg_T2_ms']:.1f} ms")
    print(f"Average Majorana gap: {stats['avg_gap_meV']:.3f} meV")
    
    print("\nMaterial distribution:")
    for material, count in stats['material_distribution'].items():
        topo_percent = stats['topological_by_material'][material] * 100
        print(f"  {material}: {count} devices ({topo_percent:.1f}% topological)")
    
    print(f"\nOutput files:")
    print(f"  - Synthetic devices: {csv_path}")
    print(f"  - JSON version: {json_path}")
    print(f"  - Statistics: {output_dir}/statistics.json")
    print(f"  - Individual simulations: {output_dir}/simulation_*/")
    print("="*60)

if __name__ == "__main__":
    main()
