"""
Verify that all Phase 4 visualizations and tables are complete
"""

import os
from pathlib import Path
import json

def check_file_exists(filepath, description):
    """Check if file exists and print status"""
    path = Path(filepath)
    if path.exists():
        size_kb = path.stat().st_size / 1024
        print(f"✅ {description}: {path} ({size_kb:.1f} KB)")
        return True
    else:
        print(f"❌ {description}: MISSING - {path}")
        return False

def main():
    """Check all required files for Phase 4 completion"""
    print("=" * 70)
    print("PHASE 4 VISUALIZATION COMPLETENESS CHECK")
    print("=" * 70)
    
    # List of required files
    required_files = [
        # Figures
        ("results/figures/fig7_band_structures.png", "Figure 7: Band structures (6-panel)"),
        ("results/figures/fig8_z2_distribution.png", "Figure 8: Z₂ invariant distribution"),
        ("results/figures/fig9_confusion_matrix.png", "Figure 9: Confusion matrix + ROC"),
        ("results/figures/fig10_braiding_fidelity.png", "Figure 10: Braiding fidelity improvement"),
        ("results/figures/fig11_integration_framework.png", "Figure 11: Integration framework"),
        ("results/figures/chart2_speed_comparison.png", "Chart 2: Speed comparison"),
        
        # Tables
        ("results/tables/table7_dft_validation.csv", "Table 7: DFT validation results"),
        ("results/tables/table8_rmem_metrics.csv", "Table 8: RMEM performance metrics"),
        ("results/tables/table9_scalability.csv", "Table 9: Scalability analysis"),
        
        # Data files
        ("4_integration_testing/topogen_visualizations/data/z2_statistics.json", "Z₂ statistics"),
        ("4_integration_testing/rmem_visualizations/data/classification_metrics.json", "RMEM classification metrics"),
        ("4_integration_testing/rmem_visualizations/data/braiding_simulation_data.json", "Braiding simulation data"),
        ("4_integration_testing/rmem_visualizations/data/rmem_complete_metrics.json", "Complete RMEM metrics"),
    ]
    
    # Check all files
    all_exist = True
    for filepath, description in required_files:
        if not check_file_exists(filepath, description):
            all_exist = False
    
    print("\n" + "=" * 70)
    
    if all_exist:
        print("🎉 ALL PHASE 4 VISUALIZATIONS AND TABLES ARE COMPLETE!")
        print("✅ Ready for Phase 5: Paper Preparation")
        
        # Create completion flag
        completion_flag = Path("4_integration_testing/PHASE4_VISUALS_COMPLETE.flag")
        with open(completion_flag, 'w') as f:
            import datetime
            f.write(f"Phase 4 Visualizations Complete\n")
            f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total figures: 6 (fig7-fig11 + chart2)\n")
            f.write(f"Total tables: 3 (table7-table9)\n")
        
        print(f"✅ Completion flag created: {completion_flag}")
        
        # Count total figures
        figures_dir = Path("results/figures")
        if figures_dir.exists():
            figure_count = len([f for f in figures_dir.iterdir() if f.name.startswith(('fig', 'chart'))])
            print(f"📊 Total figures in results/figures/: {figure_count}")
            
            # List all figures
            print("\n📁 All available figures:")
            for fig in sorted(figures_dir.iterdir()):
                if fig.name.startswith(('fig', 'chart')):
                    print(f"   • {fig.name}")
        
        # Count total tables
        tables_dir = Path("results/tables")
        if tables_dir.exists():
            table_count = len([f for f in tables_dir.iterdir() if f.name.startswith('table')])
            print(f"📊 Total tables in results/tables/: {table_count}")
            
            # List all tables
            print("\n📁 All available tables:")
            for tab in sorted(tables_dir.iterdir()):
                if tab.name.startswith('table'):
                    print(f"   • {tab.name}")
        
        return True
    else:
        print("❌ SOME FILES ARE MISSING!")
        print("   Please run the missing visualization scripts before proceeding to Phase 5.")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)
