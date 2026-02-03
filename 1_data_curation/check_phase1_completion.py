#!/usr/bin/env python3
"""
Final check for Phase 1 completion
"""

import json
from pathlib import Path
import pandas as pd

def main():
    print("="*60)
    print("PHASE 1 FINAL COMPLETION CHECK")
    print("="*60)
    
    requirements_met = True
    issues = []
    
    # Check 1: Published data exists
    pub_path = Path('1_data_curation/published_data/compiled_devices.csv')
    if pub_path.exists():
        df_pub = pd.read_csv(pub_path)
        if len(df_pub) >= 50:
            print(f"✓ Published data: {len(df_pub)}/50 devices")
        else:
            print(f"✗ Published data: {len(df_pub)}/50 devices (INSUFFICIENT)")
            requirements_met = False
            issues.append(f"Need {50 - len(df_pub)} more published devices")
    else:
        print("✗ Published data file not found")
        requirements_met = False
        issues.append("compiled_devices.csv missing")
    
    # Check 2: Synthetic data exists
    synth_path = Path('1_data_curation/synthetic_data/batch_1/synthetic_devices.csv')
    if synth_path.exists():
        df_synth = pd.read_csv(synth_path)
        if len(df_synth) >= 500:
            print(f"✓ Synthetic data: {len(df_synth)}/500 simulations")
        else:
            print(f"✗ Synthetic data: {len(df_synth)}/500 simulations (INSUFFICIENT)")
            requirements_met = False
            issues.append(f"Need {500 - len(df_synth)} more synthetic simulations")
    else:
        print("✗ Synthetic data file not found")
        requirements_met = False
        issues.append("synthetic_devices.csv missing")
    
    # Check 3: Validation report exists
    val_path = Path('1_data_curation/validation/completeness_check.json')
    if val_path.exists():
        with open(val_path, 'r') as f:
            val_data = json.load(f)
        if val_data.get('overall_status') in ['PASS', 'WARNING']:
            print(f"✓ Validation: {val_data.get('overall_status')}")
        else:
            print(f"✗ Validation: {val_data.get('overall_status')}")
            requirements_met = False
            issues.append("Validation failed")
    else:
        print("✗ Validation report not found")
        requirements_met = False
        issues.append("completeness_check.json missing")
    
    # Check 4: Paper outputs exist
    paper_outputs = [
        Path('results/figures/fig1_coherence_scatter.png'),
        Path('results/figures/fig2_parameter_distributions.png'),
        Path('results/tables/table2_dataset_composition.csv'),
        Path('results/tables/supp_table1_combined_dataset.csv')
    ]
    
    paper_ok = True
    for output in paper_outputs:
        if output.exists():
            print(f"✓ Paper output: {output}")
        else:
            print(f"✗ Paper output missing: {output}")
            paper_ok = False
            issues.append(f"Missing {output.name}")
    
    if not paper_ok:
        print("⚠ Some paper outputs missing (can regenerate)")
    
    print("\n" + "="*60)
    
    if requirements_met:
        print("PHASE 1 COMPLETION: ✅ ALL REQUIREMENTS MET")
        print("\nYou can now proceed to Phase 2: Model Development")
        print("\nTo move to Phase 2:")
        print("1. Review the data in the directories")
        print("2. Check validation report: 1_data_curation/validation/data_quality_report.md")
        print("3. Begin Phase 2 by implementing CPN model")
        
        # Create final completion marker
        with open('PHASE1_COMPLETE_FINAL.txt', 'w') as f:
            f.write("PHASE 1: DATA CURATION - COMPLETE\n")
            f.write("=" * 50 + "\n")
            f.write(f"Published devices: {len(df_pub)}\n")
            f.write(f"Synthetic simulations: {len(df_synth)}\n")
            f.write(f"Validation status: {val_data.get('overall_status')}\n")
            f.write("\nReady for Phase 2: Model Development\n")
        
        print(f"\n✓ Final completion marker created: PHASE1_COMPLETE_FINAL.txt")
        
    else:
        print("PHASE 1 COMPLETION: ❌ REQUIREMENTS NOT MET")
        print("\nIssues to fix:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        
        print("\nFix these issues before proceeding to Phase 2.")
    
    print("="*60)

if __name__ == "__main__":
    main()
