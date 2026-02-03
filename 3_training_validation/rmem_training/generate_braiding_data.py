#!/usr/bin/env python3
"""
Generate synthetic braiding sequences for RMEM training
Target: 1,000 sequences of 100-500 measurement cycles
"""

import numpy as np
import pandas as pd
import os
import sys
import time
from tqdm import tqdm

def simulate_braiding_sequence(sequence_length, error_rates):
    """
    Simulate a measurement-based braiding sequence with errors
    
    Parameters:
    - sequence_length: Number of measurement cycles (100-500)
    - error_rates: Dictionary with error probabilities
    
    Returns:
    - measurements: Array of measurement outcomes
    - error_labels: Array of error labels
    - qubit_states: Array of qubit states
    """
    
    # Initialize qubit states (4 topological qubits)
    num_qubits = 4
    qubit_states = np.zeros((sequence_length, num_qubits, 2))  # [time, qubit, (parity_X, parity_Z)]
    
    # Initialize measurements
    measurements = np.zeros((sequence_length, num_qubits * 2))  # 4 qubits × 2 parities
    
    # Error labels: 0=no error, 1=quasiparticle poisoning, 2=parity flip, 3=decoherence
    error_labels = np.zeros(sequence_length, dtype=int)
    
    # Braiding pattern (simplified)
    braiding_pattern = [
        ('measure', 'X', [0, 1]),
        ('measure', 'Z', [1, 2]),
        ('measure', 'X', [2, 3]),
        ('measure', 'Z', [0, 3]),
    ]
    
    for t in range(sequence_length):
        # Determine current braiding operation
        op_idx = t % len(braiding_pattern)
        operation, basis, qubits = braiding_pattern[op_idx]
        
        # Simulate ideal measurement
        if basis == 'X':
            for q in qubits:
                ideal_value = qubit_states[t-1, q, 0] if t > 0 else np.random.choice([-1, 1])
                measurements[t, q*2] = ideal_value
        else:  # basis == 'Z'
            for q in qubits:
                ideal_value = qubit_states[t-1, q, 1] if t > 0 else np.random.choice([-1, 1])
                measurements[t, q*2 + 1] = ideal_value
        
        # Simulate errors
        error_type = 0  # No error
        
        # Check for quasiparticle poisoning
        if np.random.random() < error_rates['quasiparticle_poisoning']:
            error_type = 1
            # Flip a random measurement
            flip_qubit = np.random.randint(num_qubits)
            flip_parity = np.random.randint(2)
            measurements[t, flip_qubit*2 + flip_parity] *= -1
        
        # Check for parity flip
        elif np.random.random() < error_rates['parity_flip']:
            error_type = 2
            # Random measurement becomes noisy
            noisy_qubit = np.random.randint(num_qubits)
            noisy_parity = np.random.randint(2)
            measurements[t, noisy_qubit*2 + noisy_parity] = np.random.choice([-1, 1])
        
        # Check for decoherence
        elif np.random.random() < error_rates['decoherence']:
            error_type = 3
            # Measurements become weak (close to zero)
            for q in range(num_qubits):
                for p in range(2):
                    measurements[t, q*2 + p] *= np.random.uniform(0.1, 0.5)
        
        # Update qubit states based on measurements
        if t < sequence_length - 1:
            qubit_states[t+1] = qubit_states[t].copy()
            for q in range(num_qubits):
                qubit_states[t+1, q, 0] = measurements[t, q*2] if measurements[t, q*2] != 0 else qubit_states[t, q, 0]
                qubit_states[t+1, q, 1] = measurements[t, q*2 + 1] if measurements[t, q*2 + 1] != 0 else qubit_states[t, q, 1]
        
        error_labels[t] = error_type
    
    # Add measurement noise
    measurements += np.random.normal(0, 0.1, measurements.shape)
    
    # Add timing information (normalized to 0-1)
    timing = np.linspace(0, 1, sequence_length).reshape(-1, 1)
    
    # Combine all features
    features = np.concatenate([
        measurements,  # 8 features (4 qubits × 2 parities)
        timing,        # 1 feature (normalized time)
        np.ones((sequence_length, 1)) * error_rates['quasiparticle_poisoning'],  # Error rate feature
        np.ones((sequence_length, 1)) * error_rates['parity_flip'],  # Error rate feature
        np.ones((sequence_length, 1)) * error_rates['decoherence']   # Error rate feature
    ], axis=1)  # Total: 8 + 1 + 3 = 12 features
    
    return features, error_labels, qubit_states

def generate_sequences(num_sequences=1000, min_length=100, max_length=500):
    """Generate multiple braiding sequences"""
    
    os.makedirs("braiding_data", exist_ok=True)
    
    sequences_info = []
    
    print(f"Generating {num_sequences} braiding sequences...")
    print(f"Sequence length: {min_length}-{max_length} cycles")
    
    for seq_id in tqdm(range(num_sequences)):
        # Random sequence length
        seq_length = np.random.randint(min_length, max_length + 1)
        
        # Random error rates (within realistic ranges)
        error_rates = {
            'quasiparticle_poisoning': np.random.uniform(0.005, 0.02),  # 0.5-2%
            'parity_flip': np.random.uniform(0.01, 0.05),  # 1-5%
            'decoherence': np.random.uniform(0.001, 0.01)  # 0.1-1%
        }
        
        # Generate sequence
        features, error_labels, qubit_states = simulate_braiding_sequence(seq_length, error_rates)
        
        # Save sequence
        seq_data = {
            'features': features,
            'error_labels': error_labels,
            'qubit_states': qubit_states,
            'sequence_length': seq_length,
            'error_rates': error_rates,
            'sequence_id': seq_id
        }
        
        file_path = f"braiding_data/sequence_{seq_id:04d}.npz"
        np.savez_compressed(file_path, **seq_data)
        
        # Store metadata
        sequences_info.append({
            'sequence_id': seq_id,
            'file_path': file_path,
            'sequence_length': seq_length,
            'quasiparticle_rate': error_rates['quasiparticle_poisoning'],
            'parity_flip_rate': error_rates['parity_flip'],
            'decoherence_rate': error_rates['decoherence'],
            'num_errors': np.sum(error_labels > 0),
            'error_distribution': [
                np.sum(error_labels == 1),  # quasiparticle
                np.sum(error_labels == 2),  # parity flip
                np.sum(error_labels == 3)   # decoherence
            ]
        })
    
    # Save metadata
    metadata_df = pd.DataFrame(sequences_info)
    metadata_path = "braiding_data/sequences_metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)
    
    # Print summary
    print("\n" + "="*60)
    print("BRAIDING DATA GENERATION SUMMARY")
    print("="*60)
    print(f"Total sequences: {len(sequences_info)}")
    print(f"Total measurement cycles: {metadata_df['sequence_length'].sum():,}")
    print(f"Average sequence length: {metadata_df['sequence_length'].mean():.1f}")
    print(f"Total errors: {metadata_df['num_errors'].sum():,}")
    print(f"Error rate: {metadata_df['num_errors'].sum() / metadata_df['sequence_length'].sum() * 100:.2f}%")
    print("\nError distribution:")
    print(f"  Quasiparticle poisoning: {sum([sum(x) for x in metadata_df['error_distribution'].apply(lambda x: [x[0]])]):,}")
    print(f"  Parity flips: {sum([sum(x) for x in metadata_df['error_distribution'].apply(lambda x: [x[1]])]):,}")
    print(f"  Decoherence: {sum([sum(x) for x in metadata_df['error_distribution'].apply(lambda x: [x[2]])]):,}")
    print(f"\nData saved to: braiding_data/")
    print(f"Metadata saved to: {metadata_path}")
    
    return metadata_df

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate braiding sequences for RMEM training')
    parser.add_argument('--sequences', type=int, default=1000, help='Number of sequences to generate')
    parser.add_argument('--min_length', type=int, default=100, help='Minimum sequence length')
    parser.add_argument('--max_length', type=int, default=500, help='Maximum sequence length')
    
    args = parser.parse_args()
    
    print("="*60)
    print("RMEM BRAIDING DATA GENERATION")
    print("="*60)
    
    metadata_df = generate_sequences(
        num_sequences=args.sequences,
        min_length=args.min_length,
        max_length=args.max_length
    )
    
    # Create symlink for easy access
    os.makedirs("../../results/rmem_data", exist_ok=True)
    metadata_df.to_csv("../../results/rmem_data/braiding_sequences_metadata.csv", index=False)
    
    print("\n✅ Braiding data generation complete!")

if __name__ == "__main__":
    main()
