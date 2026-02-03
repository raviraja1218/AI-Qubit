#!/usr/bin/env python3
"""
Kwant simulation of topological nanowire for synthetic data generation
"""

import kwant
import tinyarray
import numpy as np
import json
import h5py
from pathlib import Path

# Pauli matrices
sigma_0 = tinyarray.array([[1, 0], [0, 1]])
sigma_x = tinyarray.array([[0, 1], [1, 0]])
sigma_y = tinyarray.array([[0, -1j], [1j, 0]])
sigma_z = tinyarray.array([[1, 0], [0, -1]])
tau_x = tinyarray.array([[0, 1], [1, 0]])
tau_y = tinyarray.array([[0, -1j], [1j, 0]])
tau_z = tinyarray.array([[1, 0], [0, -1]])

def make_nanowire(L, W, a=10.0):
    """
    Create a 2D nanowire lattice (simplified for demonstration)
    L: length in sites
    W: width in sites
    a: lattice constant
    """
    lat = kwant.lattice.square(a, norbs=4)  # 4 orbitals: spin up/down, particle/hole
    
    syst = kwant.Builder()
    
    # Define onsite Hamiltonian
    def onsite(site, mu, B, delta, alpha, disorder):
        x, y = site.pos
        # Chemical potential with disorder
        mu_local = mu + disorder * (np.random.random() - 0.5)
        
        # Hamiltonian in Nambu basis
        H = (2 * 0.5 / (a**2) - mu_local) * np.kron(sigma_0, tau_z)
        # Zeeman term
        H += 0.5 * B * np.kron(sigma_x, tau_0)
        # Superconducting pairing
        H += delta * np.kron(sigma_0, tau_x)
        
        return H
    
    # Define hopping
    def hopping(site1, site2, t, alpha):
        # Normal hopping
        H_hop = -t * np.kron(sigma_0, tau_z)
        # Spin-orbit coupling (x-direction only)
        if site2.pos[0] > site1.pos[0]:  # hopping in +x direction
            H_hop += 1j * alpha * np.kron(sigma_y, tau_z)
        elif site2.pos[0] < site1.pos[0]:  # hopping in -x direction
            H_hop -= 1j * alpha * np.kron(sigma_y, tau_z)
        return H_hop
    
    # Build the nanowire
    for x in range(L):
        for y in range(W):
            site = lat(x, y)
            syst[site] = onsite(site, 0, 0, 0, 0, 0)  # Placeholder
    
    # Set hoppings
    syst[lat.neighbors()] = hopping
    
    # Lead for transport calculations
    lead = kwant.Builder(kwant.TranslationalSymmetry((-a, 0)))
    lead[(lat(0, y) for y in range(W))] = onsite
    lead[lat.neighbors()] = hopping
    
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    
    return syst

def calculate_coherence_times(hamiltonian, temperature=0.01, delta_environment=0.2):
    """
    Calculate approximate T1 and T2 from Hamiltonian
    Simplified model for demonstration
    """
    # Diagonalize Hamiltonian
    energies, _ = np.linalg.eigh(hamiltonian)
    
    # Find minigap (energy difference to first excited state)
    energies_sorted = np.sort(np.abs(energies))
    minigap = energies_sorted[1] if len(energies_sorted) > 1 else 0.1
    
    # Simplified coherence time models
    # T1 from quasiparticle poisoning
    T1 = 1000 * np.exp(-minigap / temperature)  # ms
    
    # T2 from charge noise (simplified)
    T2 = 500 / (1 + 10 * temperature)  # ms
    
    # Add some randomness for realism
    T1 *= (0.8 + 0.4 * np.random.random())
    T2 *= (0.8 + 0.4 * np.random.random())
    
    # Ensure T2 <= 2*T1 (physical constraint)
    if T2 > 2 * T1:
        T2 = 2 * T1
    
    return T1, T2, minigap * 1000  # Convert to meV

def run_simulation(params, output_dir):
    """Run a single simulation with given parameters"""
    sim_id = params['simulation_id']
    print(f"Running simulation {sim_id}...")
    
    # Convert physical parameters to simulation units
    # Length: nm to sites (approx 10 nm per site)
    L_sites = int(params['nanowire_length_nm'] / 10)
    W_sites = int(params['nanowire_diameter_nm'] / 10)
    
    # Energy parameters (in meV)
    mu = -params['disorder_parameter_meV'] * 0.1  # Chemical potential
    B = params['magnetic_field_T'] * 0.1  # Zeeman (simplified)
    delta = 0.2  # Superconducting gap (fixed)
    alpha = 0.02  # Spin-orbit coupling
    
    # Build system
    syst = make_nanowire(L_sites, W_sites)
    
    # Finalize system
    fsyst = syst.finalized()
    
    # Compute Hamiltonian
    ham = fsyst.hamiltonian_submatrix(params=dict(
        mu=mu, B=B, delta=delta, alpha=alpha, 
        disorder=params['disorder_parameter_meV'] * 0.01,
        t=1.0
    ))
    
    # Calculate coherence times
    T1, T2, majorana_gap = calculate_coherence_times(ham)
    
    # Save results
    results = {
        'simulation_id': sim_id,
        'parameters': params,
        'results': {
            'T1_ms': float(T1),
            'T2_ms': float(T2),
            'majorana_gap_meV': float(majorana_gap),
            'topological_invariant': 1 if majorana_gap > 0.05 else 0,
            'hamiltonian_dimension': ham.shape[0]
        }
    }
    
    # Create output directory
    sim_dir = Path(output_dir) / f"simulation_{sim_id:03d}"
    sim_dir.mkdir(parents=True, exist_ok=True)
    
    # Save results as JSON
    with open(sim_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save parameters
    with open(sim_dir / 'parameters.json', 'w') as f:
        json.dump(params, f, indent=2)
    
    # Save Hamiltonian (as numpy array)
    np.save(sim_dir / 'hamiltonian.npy', ham)
    
    print(f"  ✓ Simulation {sim_id} complete: T1={T1:.2f} ms, T2={T2:.2f} ms")
    return results

if __name__ == "__main__":
    # Test the simulation
    test_params = {
        'simulation_id': 0,
        'nanowire_length_nm': 1000,
        'nanowire_diameter_nm': 40,
        'superconductor_thickness_nm': 20,
        'magnetic_field_T': 1.0,
        'disorder_parameter_meV': 2.0,
        'material_system': 'InAs/Al'
    }
    
    results = run_simulation(test_params, 'test_output')
    print(f"Test simulation results: {results['results']}")
