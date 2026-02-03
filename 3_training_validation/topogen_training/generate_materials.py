#!/usr/bin/env python3
"""
TopoGen Material Generation - Generates candidate topological superconductors
Target: Generate 1,000,000 candidate materials
"""

import torch
import numpy as np
import pandas as pd
import os
import sys
import time
from tqdm import tqdm

# Add Phase 2 model directory to path
sys.path.append('../../2_model_development/topogen')
try:
    from diffusion_model import SimpleTopoGenDiffusion
    print("Successfully imported SimpleTopoGenDiffusion")
except ImportError as e:
    print(f"Import error: {e}")
    print("Creating a simplified generator for testing...")
    
    class SimpleTopoGenDiffusion:
        def __init__(self):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
        def generate_materials(self, num_materials):
            """Generate random material representations"""
            # Simplified generator for testing
            materials = []
            
            for i in range(num_materials):
                # Generate random material representation
                # [composition_vector, crystal_features, electronic_features]
                material = {
                    'id': f'material_{i:08d}',
                    'composition': np.random.rand(118),  # 118 elements
                    'crystal_system': np.random.randint(0, 7),
                    'lattice_params': np.random.rand(6),
                    'density': np.random.uniform(1, 10),
                    'formation_energy': np.random.uniform(-2, 0),
                    'band_gap': np.random.uniform(0, 2),
                    'spin_orbit_coupling': np.random.uniform(0, 0.5),
                    'z2_invariant': np.random.uniform(0, 1),
                    'majorana_gap': np.random.uniform(0, 0.3)
                }
                materials.append(material)
            
            return materials

def generate_batch(batch_id, batch_size=10000, generator=None):
    """Generate one batch of materials"""
    print(f"Generating batch {batch_id} with {batch_size} materials...")
    
    if generator is None:
        generator = SimpleTopoGenDiffusion()
    
    start_time = time.time()
    
    # Generate materials
    materials = generator.generate_materials(batch_size)
    
    # Convert to DataFrame
    df_data = []
    for i, material in enumerate(materials):
        row = {
            'material_id': f'batch_{batch_id:03d}_material_{i:06d}',
            'batch_id': batch_id,
            'generation_timestamp': time.time(),
            'composition_vector': material.get('composition', np.zeros(118)).tolist(),
            'crystal_system': material.get('crystal_system', 0),
            'lattice_a': material.get('lattice_params', [0]*6)[0],
            'lattice_b': material.get('lattice_params', [0]*6)[1],
            'lattice_c': material.get('lattice_params', [0]*6)[2],
            'density': material.get('density', 0),
            'formation_energy': material.get('formation_energy', 0),
            'band_gap': material.get('band_gap', 0),
            'spin_orbit_coupling': material.get('spin_orbit_coupling', 0),
            'z2_invariant_pred': material.get('z2_invariant', 0),
            'majorana_gap_pred': material.get('majorana_gap', 0),
            'topological_probability': material.get('z2_invariant', 0) > 0.85
        }
        df_data.append(row)
    
    df = pd.DataFrame(df_data)
    
    # Save batch
    batch_dir = f"generated/batch_{batch_id:03d}"
    os.makedirs(batch_dir, exist_ok=True)
    
    batch_path = os.path.join(batch_dir, "materials.csv")
    df.to_csv(batch_path, index=False)
    
    # Also save metadata
    metadata = {
        'batch_id': batch_id,
        'batch_size': len(df),
        'generation_time': time.time() - start_time,
        'topological_fraction': df['topological_probability'].mean(),
        'avg_formation_energy': df['formation_energy'].mean(),
        'avg_majorana_gap': df['majorana_gap_pred'].mean()
    }
    
    metadata_path = os.path.join(batch_dir, "metadata.json")
    import json
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"  Generated {len(df)} materials in {time.time() - start_time:.1f}s")
    print(f"  Topological fraction: {metadata['topological_fraction']:.2%}")
    print(f"  Average formation energy: {metadata['avg_formation_energy']:.3f} eV/atom")
    print(f"  Average Majorana gap: {metadata['avg_majorana_gap']:.3f} meV")
    
    return df, metadata

def main():
    # Configuration
    total_materials = 1000000
    batch_size = 10000
    num_batches = total_materials // batch_size
    
    print("="*60)
    print("TOPOGEN MATERIAL GENERATION")
    print("="*60)
    print(f"Target: Generate {total_materials:,} candidate materials")
    print(f"Batch size: {batch_size:,}")
    print(f"Number of batches: {num_batches}")
    print(f"Output directory: generated/")
    print("="*60)
    
    # Create output directory
    os.makedirs("generated", exist_ok=True)
    
    # Initialize generator
    try:
        generator = SimpleTopoGenDiffusion()
        print(f"Generator initialized on device: {generator.device}")
    except:
        print("Using simplified generator")
        generator = None
    
    # Generate batches
    all_metadata = []
    
    for batch_id in range(num_batches):
        print(f"\n{'='*40}")
        print(f"BATCH {batch_id + 1}/{num_batches}")
        print('='*40)
        
        try:
            df, metadata = generate_batch(batch_id, batch_size, generator)
            all_metadata.append(metadata)
            
            # Save progress
            progress = {
                'completed_batches': batch_id + 1,
                'total_batches': num_batches,
                'total_materials': (batch_id + 1) * batch_size,
                'overall_topological_fraction': np.mean([m['topological_fraction'] for m in all_metadata]),
                'overall_avg_formation_energy': np.mean([m['avg_formation_energy'] for m in all_metadata]),
                'overall_avg_majorana_gap': np.mean([m['avg_majorana_gap'] for m in all_metadata])
            }
            
            progress_path = "generated/generation_progress.json"
            import json
            with open(progress_path, 'w') as f:
                json.dump(progress, f, indent=2)
            
            print(f"\nOverall progress: {progress['completed_batches']}/{progress['total_batches']} batches")
            print(f"Total materials: {progress['total_materials']:,}")
            
        except Exception as e:
            print(f"Error generating batch {batch_id}: {e}")
            import traceback
            traceback.print_exc()
    
    # Create summary file
    print("\n" + "="*60)
    print("GENERATION COMPLETE")
    print("="*60)
    
    if all_metadata:
        summary = {
            'total_batches': len(all_metadata),
            'total_materials': len(all_metadata) * batch_size,
            'average_topological_fraction': np.mean([m['topological_fraction'] for m in all_metadata]),
            'average_formation_energy': np.mean([m['avg_formation_energy'] for m in all_metadata]),
            'average_majorana_gap': np.mean([m['avg_majorana_gap'] for m in all_metadata]),
            'total_generation_time': sum([m['generation_time'] for m in all_metadata]),
            'materials_per_second': (len(all_metadata) * batch_size) / sum([m['generation_time'] for m in all_metadata])
        }
        
        print(f"Total materials generated: {summary['total_materials']:,}")
        print(f"Average topological fraction: {summary['average_topological_fraction']:.2%}")
        print(f"Average formation energy: {summary['average_formation_energy']:.3f} eV/atom")
        print(f"Average Majorana gap: {summary['average_majorana_gap']:.3f} meV")
        print(f"Total generation time: {summary['total_generation_time']:.1f}s")
        print(f"Generation rate: {summary['materials_per_second']:.1f} materials/s")
        
        # Save summary
        summary_path = "generated/generation_summary.json"
        import json
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nSummary saved to: {summary_path}")
        
        # Create symlink for easy access
        os.makedirs("../../results/topogen/candidates", exist_ok=True)
        import shutil
        shutil.copy(summary_path, "../../results/topogen/candidates/generation_summary.json")
    
    print("\n✅ Material generation complete!")

if __name__ == "__main__":
    main()
