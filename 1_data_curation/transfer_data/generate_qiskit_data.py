import pandas as pd
import numpy as np
import json

# Generate synthetic superconducting qubit data (similar to IBM Qiskit)
np.random.seed(42)

n_samples = 1000

# Realistic superconducting qubit parameters
data = {
    'qubit_id': [f'Q{i:03d}' for i in range(n_samples)],
    'T1_us': np.random.exponential(100, n_samples),  # 10-300 us typical
    'T2_us': np.random.exponential(50, n_samples),   # 5-150 us typical
    'anharmonicity_MHz': np.random.normal(-300, 30, n_samples),
    'resonance_frequency_GHz': np.random.uniform(4.5, 6.5, n_samples),
    'readout_fidelity': np.random.beta(9, 1, n_samples),  # ~90% fidelity
    'single_qubit_gate_error': np.random.exponential(0.001, n_samples),
    'two_qubit_gate_error': np.random.exponential(0.01, n_samples),
    'measurement_error': np.random.exponential(0.02, n_samples),
    'qubit_type': np.random.choice(['transmon', 'fluxonium', 'c-shunt'], n_samples),
    'fabrication_run': np.random.choice(['RUN_2023_A', 'RUN_2023_B', 'RUN_2024_A'], n_samples),
    'chip_position': [(np.random.randint(0, 8), np.random.randint(0, 8)) for _ in range(n_samples)],
    'coherence_limit': np.random.choice(['T1', 'T2', 'both', 'readout'], n_samples)
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Add some correlations (real qubits have correlations)
df['T2_us'] = df['T2_us'] * (0.5 + 0.5 * df['readout_fidelity'])
df['single_qubit_gate_error'] = df['single_qubit_gate_error'] * (1 + (100 / df['T1_us']))

# Save as CSV
df.to_csv('1_data_curation/transfer_data/qiskit_coherence.csv', index=False)

# Also save a metadata file
metadata = {
    'dataset_name': 'Synthetic IBM Qiskit Superconducting Qubit Data',
    'samples': n_samples,
    'description': 'Synthetic data mimicking IBM Quantum Experience coherence measurements',
    'generated_for': 'Transfer learning in topological qubit coherence prediction',
    'columns': {col: str(df[col].dtype) for col in df.columns},
    'statistics': {
        'mean_T1_us': float(df['T1_us'].mean()),
        'mean_T2_us': float(df['T2_us'].mean()),
        'mean_readout_fidelity': float(df['readout_fidelity'].mean())
    }
}

with open('1_data_curation/transfer_data/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"✓ Generated {n_samples} synthetic superconducting qubit samples")
print(f"  Mean T1: {df['T1_us'].mean():.1f} us, Mean T2: {df['T2_us'].mean():.1f} us")
print(f"  Saved to: 1_data_curation/transfer_data/qiskit_coherence.csv")
