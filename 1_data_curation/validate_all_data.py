#!/usr/bin/env python3
"""
Validate all collected data and generate quality report
"""

import pandas as pd
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def validate_published_data():
    """Validate compiled devices CSV"""
    print("\n1. VALIDATING PUBLISHED DATA")
    print("-" * 40)
    
    csv_path = Path('1_data_curation/published_data/compiled_devices.csv')
    if not csv_path.exists():
        return {"status": "FAIL", "message": "compiled_devices.csv not found"}
    
    try:
        df = pd.read_csv(csv_path)
        print(f"  Found {len(df)} devices")
        
        # Check basic requirements
        if len(df) < 50:
            print(f"  ⚠ Warning: Only {len(df)} devices, target is ≥50")
            status = "WARNING"
        else:
            print(f"  ✓ Meets target: {len(df)} ≥ 50 devices")
            status = "PASS"
        
        # Check required columns
        required_cols = ['device_id', 'material_system', 'T1_ms', 'T2_ms']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"  ✗ Missing required columns: {missing_cols}")
            return {"status": "FAIL", "message": f"Missing columns: {missing_cols}"}
        else:
            print(f"  ✓ All required columns present")
        
        # Calculate completeness
        completeness = {}
        for col in df.columns:
            non_null = df[col].notna().sum()
            percent = round(100 * non_null / len(df), 1)
            completeness[col] = percent
            if percent < 50 and col in required_cols:
                print(f"  ⚠ Low completeness for {col}: {percent}%")
        
        # Overall completeness
        total_cells = len(df) * len(df.columns)
        filled_cells = df.notna().sum().sum()
        overall_completeness = round(100 * filled_cells / total_cells, 1)
        
        print(f"  Overall data completeness: {overall_completeness}%")
        
        # T1/T2 statistics
        t1_t2_data = df[['T1_ms', 'T2_ms']].notna().all(axis=1).sum()
        print(f"  Devices with both T1 & T2: {t1_t2_data}/{len(df)}")
        
        if not df['T1_ms'].isna().all():
            print(f"  T1 range: {df['T1_ms'].min():.1f} - {df['T1_ms'].max():.1f} ms")
            print(f"  T2 range: {df['T2_ms'].min():.1f} - {df['T2_ms'].max():.1f} ms")
        
        # Material systems
        if 'material_system' in df.columns:
            materials = df['material_system'].dropna().unique()
            print(f"  Material systems: {len(materials)}")
            for material in materials[:5]:  # Show first 5
                count = (df['material_system'] == material).sum()
                print(f"    - {material}: {count} devices")
            if len(materials) > 5:
                print(f"    ... and {len(materials)-5} more")
        
        return {
            "status": status,
            "device_count": int(len(df)),
            "required_columns_present": True,
            "completeness": overall_completeness,
            "t1_t2_complete": int(t1_t2_data),
            "validation_passed": status in ["PASS", "WARNING"]
        }
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return {"status": "FAIL", "message": str(e)}

def validate_synthetic_data():
    """Validate synthetic simulations"""
    print("\n2. VALIDATING SYNTHETIC DATA")
    print("-" * 40)
    
    batch_dir = Path('1_data_curation/synthetic_data/batch_1')
    if not batch_dir.exists():
        return {"status": "FAIL", "message": "batch_1 directory not found"}
    
    try:
        # Check for synthetic devices CSV
        csv_path = batch_dir / 'synthetic_devices.csv'
        if not csv_path.exists():
            return {"status": "FAIL", "message": "synthetic_devices.csv not found"}
        
        df = pd.read_csv(csv_path)
        print(f"  Found {len(df)} synthetic devices")
        
        # Check required count
        if len(df) < 500:
            print(f"  ⚠ Warning: Only {len(df)} simulations, target is 500")
            status = "WARNING"
        else:
            print(f"  ✓ Meets target: {len(df)} ≥ 500 simulations")
            status = "PASS"
        
        # Check required columns
        required_cols = ['device_id', 'material_system', 'T1_ms', 'T2_ms', 'majorana_gap_meV']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"  ✗ Missing columns: {missing_cols}")
            return {"status": "FAIL", "message": f"Missing columns: {missing_cols}"}
        
        # Check data quality
        print(f"  T1 range: {df['T1_ms'].min():.1f} - {df['T1_ms'].max():.1f} ms")
        print(f"  T2 range: {df['T2_ms'].min():.1f} - {df['T2_ms'].max():.1f} ms")
        print(f"  Gap range: {df['majorana_gap_meV'].min():.3f} - {df['majorana_gap_meV'].max():.3f} meV")
        
        # Check topological devices
        if 'topological_invariant' in df.columns:
            topo_count = df['topological_invariant'].sum()
            print(f"  Topological devices: {topo_count}/{len(df)} ({topo_count/len(df)*100:.1f}%)")
        
        # Check individual simulation directories
        sim_dirs = list(batch_dir.glob('simulation_*'))
        print(f"  Simulation directories: {len(sim_dirs)}")
        
        # Check each directory has required files
        complete_sims = 0
        for sim_dir in sim_dirs[:10]:  # Check first 10
            if (sim_dir / 'parameters.json').exists() and (sim_dir / 'results.json').exists():
                complete_sims += 1
        
        if complete_sims == len(sim_dirs[:10]):
            print(f"  ✓ First 10 simulations have complete files")
        else:
            print(f"  ⚠ Some simulations missing files: {complete_sims}/10 complete")
        
        return {
            "status": status,
            "simulation_count": int(len(df)),
            "required_columns_present": True,
            "topological_count": int(df['topological_invariant'].sum()) if 'topological_invariant' in df.columns else 0,
            "validation_passed": status in ["PASS", "WARNING"]
        }
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return {"status": "FAIL", "message": str(e)}

def validate_transfer_data():
    """Validate transfer learning data"""
    print("\n3. VALIDATING TRANSFER DATA")
    print("-" * 40)
    
    # Check if we have transfer data directory
    transfer_dir = Path('1_data_curation/transfer_data')
    if not transfer_dir.exists():
        print("  ℹ No transfer data directory found")
        return {"status": "SKIP", "message": "Transfer data not required for Phase 1"}
    
    # Check for files
    files = list(transfer_dir.glob('*'))
    if not files:
        print("  ℹ No transfer data files found")
        return {"status": "SKIP", "message": "No transfer data files"}
    
    print(f"  Found {len(files)} transfer data files")
    for file in files:
        print(f"    - {file.name}")
    
    return {
        "status": "SKIP",
        "file_count": len(files),
        "validation_passed": True
    }

def generate_validation_report(results):
    """Generate comprehensive validation report"""
    print("\n4. GENERATING VALIDATION REPORT")
    print("-" * 40)
    
    report = {
        "validation_date": pd.Timestamp.now().isoformat(),
        "phase": "Phase 1 - Data Curation",
        "overall_status": "PASS",
        "components": results
    }
    
    # Determine overall status
    statuses = [r['status'] for r in results if 'status' in r]
    if "FAIL" in statuses:
        report["overall_status"] = "FAIL"
    elif "WARNING" in statuses:
        report["overall_status"] = "WARNING"
    
    # Save report
    output_dir = Path('1_data_curation/validation')
    output_dir.mkdir(exist_ok=True)
    
    # JSON report
    json_path = output_dir / 'completeness_check.json'
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Human-readable report
    md_path = output_dir / 'data_quality_report.md'
    with open(md_path, 'w') as f:
        f.write("# Data Quality Report - Phase 1\n\n")
        f.write(f"**Generated**: {report['validation_date']}\n")
        f.write(f"**Overall Status**: {report['overall_status']}\n\n")
        
        for i, result in enumerate(results, 1):
            component = ['Published Data', 'Synthetic Data', 'Transfer Data'][i-1]
            f.write(f"## {component}\n\n")
            f.write(f"**Status**: {result.get('status', 'UNKNOWN')}\n")
            
            if 'device_count' in result:
                f.write(f"- Devices: {result['device_count']}\n")
            if 'simulation_count' in result:
                f.write(f"- Simulations: {result['simulation_count']}\n")
            if 'completeness' in result:
                f.write(f"- Completeness: {result['completeness']}%\n")
            if 'message' in result:
                f.write(f"- Message: {result['message']}\n")
            
            f.write("\n")
    
    print(f"  ✓ Validation report saved to: {json_path}")
    print(f"  ✓ Quality report saved to: {md_path}")
    
    return report

def generate_paper_figures():
    """Generate figures for paper"""
    print("\n5. GENERATING PAPER FIGURES")
    print("-" * 40)
    
    # Create figures directory
    fig_dir = Path('results/figures')
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    tables_dir = Path('results/tables')
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Load published data
        published_df = pd.read_csv('1_data_curation/published_data/compiled_devices.csv')
        
        # Load synthetic data
        synthetic_df = pd.read_csv('1_data_curation/synthetic_data/batch_1/synthetic_devices.csv')
        
        # Figure 1: Coherence scatter plot
        plt.figure(figsize=(10, 6))
        colors = {'InAs/Al': 'blue', 'Ge/Sn': 'green', 'InSb/Al': 'red'}
        
        for material, color in colors.items():
            mask = published_df['material_system'] == material
            plt.scatter(published_df.loc[mask, 'T1_ms'], 
                       published_df.loc[mask, 'T2_ms'],
                       c=color, label=material, alpha=0.7, s=100)
        
        plt.xlabel('T1 (ms)', fontsize=12)
        plt.ylabel('T2 (ms)', fontsize=12)
        plt.title('Topological Qubit Coherence Times', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        fig1_path = fig_dir / 'fig1_coherence_scatter.png'
        plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Generated: {fig1_path}")
        
        # Table 2: Dataset composition
        table2_data = {
            'Data Source': ['Published Devices', 'Synthetic Devices', 'Total'],
            'Samples': [len(published_df), len(synthetic_df), len(published_df) + len(synthetic_df)],
            'Material Systems': [published_df['material_system'].nunique(), 
                               synthetic_df['material_system'].nunique(),
                               published_df['material_system'].nunique() + synthetic_df['material_system'].nunique()],
            'Avg T1 (ms)': [f"{published_df['T1_ms'].mean():.1f}", 
                           f"{synthetic_df['T1_ms'].mean():.1f}", "-"],
            'Avg T2 (ms)': [f"{published_df['T2_ms'].mean():.1f}", 
                           f"{synthetic_df['T2_ms'].mean():.1f}", "-"]
        }
        
        table2_df = pd.DataFrame(table2_data)
        table2_path = tables_dir / 'table2_dataset_composition.csv'
        table2_df.to_csv(table2_path, index=False)
        print(f"  ✓ Generated: {table2_path}")
        
        # Supplementary Table 1: Combined dataset
        combined_df = pd.concat([published_df, synthetic_df], ignore_index=True)
        supp_table_path = tables_dir / 'supp_table1_combined_dataset.csv'
        combined_df.to_csv(supp_table_path, index=False)
        print(f"  ✓ Generated: {supp_table_path}")
        
        # Figure 2: Parameter distributions
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # T1 distribution
        axes[0, 0].hist(published_df['T1_ms'], bins=20, alpha=0.7, label='Published')
        axes[0, 0].hist(synthetic_df['T1_ms'], bins=20, alpha=0.7, label='Synthetic')
        axes[0, 0].set_xlabel('T1 (ms)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].legend()
        axes[0, 0].set_title('T1 Distribution')
        
        # T2 distribution
        axes[0, 1].hist(published_df['T2_ms'], bins=20, alpha=0.7, label='Published')
        axes[0, 1].hist(synthetic_df['T2_ms'], bins=20, alpha=0.7, label='Synthetic')
        axes[0, 1].set_xlabel('T2 (ms)')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].legend()
        axes[0, 1].set_title('T2 Distribution')
        
        # T2/T1 ratio
        axes[0, 2].hist(published_df['T2_ms']/published_df['T1_ms'], bins=20, alpha=0.7, label='Published')
        axes[0, 2].hist(synthetic_df['T2_ms']/synthetic_df['T1_ms'], bins=20, alpha=0.7, label='Synthetic')
        axes[0, 2].set_xlabel('T2/T1 Ratio')
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].legend()
        axes[0, 2].set_title('Coherence Ratio Distribution')
        
        # Material distribution
        published_counts = published_df['material_system'].value_counts()
        synthetic_counts = synthetic_df['material_system'].value_counts()
        
        materials = list(set(published_counts.index.tolist() + synthetic_counts.index.tolist()))
        x = np.arange(len(materials))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, [published_counts.get(m, 0) for m in materials], width, label='Published')
        axes[1, 0].bar(x + width/2, [synthetic_counts.get(m, 0) for m in materials], width, label='Synthetic')
        axes[1, 0].set_xlabel('Material System')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(materials, rotation=45, ha='right')
        axes[1, 0].legend()
        axes[1, 0].set_title('Material System Distribution')
        
        # Nanowire length distribution
        if 'nanowire_length_nm' in synthetic_df.columns:
            axes[1, 1].hist(synthetic_df['nanowire_length_nm'], bins=20, alpha=0.7)
            axes[1, 1].set_xlabel('Nanowire Length (nm)')
            axes[1, 1].set_ylabel('Count')
            axes[1, 1].set_title('Synthetic: Nanowire Length Distribution')
        
        # Majorana gap distribution
        if 'majorana_gap_meV' in synthetic_df.columns:
            axes[1, 2].hist(synthetic_df['majorana_gap_meV'], bins=20, alpha=0.7)
            axes[1, 2].axvline(x=0.1, color='red', linestyle='--', label='Topological threshold')
            axes[1, 2].set_xlabel('Majorana Gap (meV)')
            axes[1, 2].set_ylabel('Count')
            axes[1, 2].legend()
            axes[1, 2].set_title('Synthetic: Majorana Gap Distribution')
        
        plt.tight_layout()
        fig2_path = fig_dir / 'fig2_parameter_distributions.png'
        plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Generated: {fig2_path}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error generating figures: {e}")
        return False

def main():
    print("="*60)
    print("PHASE 1: COMPREHENSIVE DATA VALIDATION")
    print("="*60)
    
    # Run all validations
    results = []
    
    # Validate published data
    pub_result = validate_published_data()
    results.append(pub_result)
    
    # Validate synthetic data
    synth_result = validate_synthetic_data()
    results.append(synth_result)
    
    # Validate transfer data
    transfer_result = validate_transfer_data()
    results.append(transfer_result)
    
    # Generate validation report
    report = generate_validation_report(results)
    
    # Generate paper figures
    figures_ok = generate_paper_figures()
    
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    print(f"Overall Status: {report['overall_status']}")
    
    if report['overall_status'] == "PASS":
        print("\n✓ PHASE 1 COMPLETION CRITERIA MET:")
        print(f"  - Published devices: {results[0].get('device_count', 0)}/50 required")
        print(f"  - Synthetic simulations: {results[1].get('simulation_count', 0)}/500 required")
        print(f"  - All validation checks passed")
        
        # Create completion marker
        with open('1_data_curation/PHASE1_COMPLETE.flag', 'w') as f:
            f.write(f"Phase 1 completed: {pd.Timestamp.now().isoformat()}\n")
            f.write(f"Published devices: {results[0].get('device_count', 0)}\n")
            f.write(f"Synthetic simulations: {results[1].get('simulation_count', 0)}\n")
        
        print(f"\n✓ Phase 1 completion marker created")
        print(f"\n✓ Ready to proceed to Phase 2: Model Development")
        
    elif report['overall_status'] == "WARNING":
        print("\n⚠ PHASE 1 HAS WARNINGS:")
        print("  - Some targets not fully met but acceptable")
        print("  - Review warnings and decide whether to proceed")
        
    else:
        print("\n✗ PHASE 1 FAILED:")
        print("  - Critical validation checks failed")
        print("  - Fix issues before proceeding to Phase 2")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
