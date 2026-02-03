#!/usr/bin/env python3
"""
Generate synthetic topological qubit data using Kwant simulations
"""

import numpy as np
import json
import random
from pathlib import Path
import sys
import multiprocessing as mp
from tqdm import tqdm

# Add the kwant scripts directory to path
sys.path.append('1_data_curation/synthetic_data/kwant_scripts')
from nanowire_simulation import run_simulation

def generate_parameter_sets(num_simulations=500):
    """Generate random parameter sets for simulations"""
    print(f"Generating {num_simulations} parameter sets...")
    
    parameter_sets = []
    
    # Define parameter ranges based on experimental devices
    param_ranges = {
        'nanowire_length_nm': [500, 1000, 1500, 2000],
        'nanowire_diameter_nm': [20, 40, 60, 80, 100],
        'superconductor_thickness_nm': [10, 20, 30, 40, 50],
        'magnetic_field_T': [0.5, 1.0, 1.5, 2.0],
        'disorder_parameter_meV': [0, 1, 2, 3, 4, 5],
        'material_system': ['InAs/Al', 'Ge/Sn', 'InSb/Al', 'Ge/Al']
    }
    
    for i in range(num_simulations):
        params = {
            'simulation_id': i + 1,
            'nanowire_length_nm': random.choice(param_ranges['nanowire_length_nm']),
            'nanowire_diameter_nm': random.choice(param_ranges['nanowire_diameter_nm']),
            'superconductor_thickness_nm': random.choice(param_ranges['superconductor_thickness_nm']),
            'magnetic_field_T': random.choice(param_ranges['magnetic_field_T']),
            'disorder_parameter_meV': random.choice(param_ranges['disorder_parameter_meV']),
            'material_system': random.choice(param_ranges['material_system']),
            'gate_voltage_V': round(random.uniform(-2, 2), 2)
        }
        parameter_sets.append(params)
    
    return parameter_sets

def run_simulation_wrapper(args):
    """Wrapper for multiprocessing"""
    params, output_dir = args
    try:
        return run_simulation(params, output_dir)
    except Exception as e:
        print(f"Error in simulation {params['simulation_id']}: {e}")
        return None

def main():
    # Create output directory
    output_dir = Path('1_data_curation/synthetic_data/batch_1')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate parameter sets
    num_simulations = 500
    param_sets = generate_parameter_sets(num_simulations)
    
    # Save parameter sets
    params_file = output_dir / 'simulation_parameters.json'
    with open(params_file, 'w') as f:
        json.dump(param_sets, f, indent=2)
    print(f"✓ Saved parameter sets to {params_file}")
    
    # Run simulations (with multiprocessing for speed)
    print(f"\nRunning {num_simulations} simulations...")
    print("This may take a while. Progress will be shown below.\n")
    
    # Prepare arguments for multiprocessing
    args_list = [(params, str(output_dir)) for params in param_sets]
    
    # Use multiprocessing (adjust workers based on CPU cores)
    num_workers = min(mp.cpu_count() - 1, 4)  # Use 4 workers max
    print(f"Using {num_workers} parallel workers")
    
    results = []
    with mp.Pool(processes=num_workers) as pool:
        for result in tqdm(pool.imap(run_simulation_wrapper, args_list), 
                          total=num_simulations, desc="Simulations"):
            if result:
                results.append(result)
    
    # Collect all results
    all_results = []
    for sim_dir in output_dir.glob('simulation_*'):
        results_file = sim_dir / 'results.json'
        if results_file.exists():
            with open(results_file, 'r') as f:
                all_results.append(json.load(f))
    
    # Save combined results
    combined_file = output_dir / 'all_results.json'
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Create summary CSV
    import pandas as pd
    summary_data = []
    for result in all_results:
        row = result['parameters'].copy()
        row.update(result['results'])
        summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    csv_file = output_dir / 'synthetic_devices.csv'
    df.to_csv(csv_file, index=False)
    
    print("\n" + "="*60)
    print("SYNTHETIC DATA GENERATION COMPLETE")
    print("="*60)
    print(f"Total simulations: {len(all_results)}")
    print(f"Successful: {len([r for r in all_results if r['results']['T1_ms'] > 0])}")
    print(f"Average T1: {df['T1_ms'].mean():.2f} ms")
    print(f"Average T2: {df['T2_ms'].mean():.2f} ms")
    print(f"Topological devices: {df['topological_invariant'].sum()}")
    print(f"\nOutput files:")
    print(f"  - Synthetic devices: {csv_file}")
    print(f"  - All results: {combined_file}")
    print(f"  - Individual simulations: {output_dir}/simulation_*/")
    print("="*60)

if __name__ == "__main__":
    main()
