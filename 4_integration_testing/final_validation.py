#!/usr/bin/env python3
"""
Final validation for Phase 4
Verifies all targets have been achieved
"""
import json
import sys
from pathlib import Path

def check_target_1():
    """Check Target 1: Unified Pipeline Integration"""
    print("[1/5] Checking Unified Pipeline Integration")
    print("-"*40)
    
    checks = {}
    
    # Check if unified pipeline exists
    pipeline_path = Path("unified_pipeline.py")
    checks["pipeline_exists"] = pipeline_path.exists()
    
    # Check if pipeline output exists
    output_dir = Path("integration_results/sample_run_001")
    checks["output_exists"] = output_dir.exists()
    
    # Check if all output files exist
    required_files = [
        "input_parameters.json",
        "cpn_predictions.json", 
        "topogen_materials.csv",
        "rmem_simulation.json",
        "final_recommendation.json"
    ]
    
    files_exist = []
    for file in required_files:
        file_path = output_dir / file
        files_exist.append(file_path.exists())
    
    checks["all_files_exist"] = all(files_exist)
    
    # Check Figure 11
    fig11_path = Path("/home/raviraja/ai_topology_ml/results/figures/fig11_integration_framework.png")
    checks["figure11_exists"] = fig11_path.exists()
    
    # Summary
    print(f"  Pipeline exists: {'✅' if checks['pipeline_exists'] else '❌'}")
    print(f"  Output directory exists: {'✅' if checks['output_exists'] else '❌'}")
    print(f"  All output files exist: {'✅' if checks['all_files_exist'] else '❌'}")
    print(f"  Figure 11 exists: {'✅' if checks['figure11_exists'] else '❌'}")
    
    target_passed = all(checks.values())
    print(f"  Target 1 status: {'✅ PASSED' if target_passed else '❌ FAILED'}")
    
    return target_passed, checks

def check_target_2():
    """Check Target 2: Benchmark Comparisons"""
    print("\n[2/5] Checking Benchmark Comparisons")
    print("-"*40)
    
    checks = {}
    
    # Check benchmark results
    benchmark_dir = Path("benchmarks/results")
    checks["benchmark_dir_exists"] = benchmark_dir.exists()
    
    required_files = [
        "speed_comparison.json",
        "accuracy_comparison.json",
        "table5_benchmark_data.csv"
    ]
    
    files_exist = []
    for file in required_files:
        file_path = benchmark_dir / file
        files_exist.append(file_path.exists())
    
    checks["all_benchmark_files_exist"] = all(files_exist)
    
    # Check speedup
    if (benchmark_dir / "speed_comparison.json").exists():
        with open(benchmark_dir / "speed_comparison.json", "r") as f:
            speed_data = json.load(f)
        
        # Check if MLP is fastest
        mlp_time = speed_data.get("MLP", {}).get("time_per_device_ms", 1000)
        sp_time = speed_data.get("Schrödinger_Poisson", {}).get("time_per_device_ms", 1)
        
        if sp_time > 0:
            speedup = sp_time / mlp_time
            checks["speedup_achieved"] = speedup > 1000  # Target: 1000× speedup
            checks["actual_speedup"] = speedup
        else:
            checks["speedup_achieved"] = False
            checks["actual_speedup"] = 0
    else:
        checks["speedup_achieved"] = False
        checks["actual_speedup"] = 0
    
    # Check Chart 2
    chart2_path = Path("/home/raviraja/ai_topology_ml/results/figures/chart2_speed_comparison.png")
    checks["chart2_exists"] = chart2_path.exists()
    
    # Summary
    print(f"  Benchmark directory exists: {'✅' if checks['benchmark_dir_exists'] else '❌'}")
    print(f"  All benchmark files exist: {'✅' if checks['all_benchmark_files_exist'] else '❌'}")
    print(f"  Speedup > 1000× achieved: {'✅' if checks['speedup_achieved'] else '❌'} ({checks.get('actual_speedup', 0):.0f}×)")
    print(f"  Chart 2 exists: {'✅' if checks['chart2_exists'] else '❌'}")
    
    target_passed = all([checks.get("benchmark_dir_exists", False),
                        checks.get("all_benchmark_files_exist", False),
                        checks.get("speedup_achieved", False)])
    print(f"  Target 2 status: {'✅ PASSED' if target_passed else '❌ FAILED'}")
    
    return target_passed, checks

def check_target_3():
    """Check Target 3: Scalability Tests"""
    print("\n[3/5] Checking Scalability Tests")
    print("-"*40)
    
    checks = {}
    
    # Check scalability results
    scalability_dir = Path("benchmarks/scalability/results")
    checks["scalability_dir_exists"] = scalability_dir.exists()
    
    required_files = [
        "scalability_results.json",
        "table9_scalability.csv"
    ]
    
    files_exist = []
    for file in required_files:
        file_path = scalability_dir / file
        files_exist.append(file_path.exists())
    
    checks["all_scalability_files_exist"] = all(files_exist)
    
    # Check if limits were determined
    if (scalability_dir / "scalability_results.json").exists():
        with open(scalability_dir / "scalability_results.json", "r") as f:
            scalability_data = json.load(f)
        
        checks["rtx4050_limits_determined"] = "rtx4050_limits" in scalability_data
        
        if checks["rtx4050_limits_determined"]:
            limits = scalability_data["rtx4050_limits"]
            checks["cpn_limits_found"] = "CPN" in limits
            checks["topogen_limits_found"] = "TopoGen" in limits
            checks["rmem_limits_found"] = "RMEM" in limits
    else:
        checks["rtx4050_limits_determined"] = False
        checks["cpn_limits_found"] = False
        checks["topogen_limits_found"] = False
        checks["rmem_limits_found"] = False
    
    # Check Table 9
    table9_path = Path("/home/raviraja/ai_topology_ml/results/tables/table9_scalability.csv")
    checks["table9_exists"] = table9_path.exists()
    
    # Summary
    print(f"  Scalability directory exists: {'✅' if checks['scalability_dir_exists'] else '❌'}")
    print(f"  All scalability files exist: {'✅' if checks['all_scalability_files_exist'] else '❌'}")
    print(f"  RTX 4050 limits determined: {'✅' if checks['rtx4050_limits_determined'] else '❌'}")
    print(f"  Table 9 exists: {'✅' if checks['table9_exists'] else '❌'}")
    
    target_passed = all([checks.get("scalability_dir_exists", False),
                        checks.get("all_scalability_files_exist", False),
                        checks.get("rtx4050_limits_determined", False)])
    print(f"  Target 3 status: {'✅ PASSED' if target_passed else '❌ FAILED'}")
    
    return target_passed, checks

def check_target_4():
    """Check Target 4: Error Analysis"""
    print("\n[4/5] Checking Error Analysis")
    print("-"*40)
    
    checks = {}
    
    # Check error analysis results
    error_dir = Path("error_analysis/reports")
    checks["error_dir_exists"] = error_dir.exists()
    
    required_files = [
        "overall_error_summary.md",
        "topogen_failure_cases.csv",
        "rmem_false_positives.json",
        "error_analysis_results.json"
    ]
    
    files_exist = []
    for file in required_files:
        file_path = error_dir / file
        files_exist.append(file_path.exists())
    
    checks["all_error_files_exist"] = all(files_exist)
    
    # Check visualizations
    viz_dir = Path("error_analysis/visualizations")
    checks["viz_dir_exists"] = viz_dir.exists()
    
    if viz_dir.exists():
        viz_files = list(viz_dir.glob("*.png"))
        checks["visualizations_exist"] = len(viz_files) > 0
        checks["num_visualizations"] = len(viz_files)
    else:
        checks["visualizations_exist"] = False
        checks["num_visualizations"] = 0
    
    # Check if systematic errors were identified
    if (error_dir / "error_analysis_results.json").exists():
        with open(error_dir / "error_analysis_results.json", "r") as f:
            error_data = json.load(f)
        
        summary = error_data.get("summary", {})
        key_findings = summary.get("key_findings", [])
        checks["systematic_errors_identified"] = len(key_findings) > 0
        checks["num_findings"] = len(key_findings)
    else:
        checks["systematic_errors_identified"] = False
        checks["num_findings"] = 0
    
    # Summary
    print(f"  Error directory exists: {'✅' if checks['error_dir_exists'] else '❌'}")
    print(f"  All error files exist: {'✅' if checks['all_error_files_exist'] else '❌'}")
    print(f"  Visualizations exist: {'✅' if checks['visualizations_exist'] else '❌'} ({checks.get('num_visualizations', 0)} files)")
    print(f"  Systematic errors identified: {'✅' if checks['systematic_errors_identified'] else '❌'} ({checks.get('num_findings', 0)} findings)")
    
    target_passed = all([checks.get("error_dir_exists", False),
                        checks.get("all_error_files_exist", False),
                        checks.get("systematic_errors_identified", False)])
    print(f"  Target 4 status: {'✅ PASSED' if target_passed else '❌ FAILED'}")
    
    return target_passed, checks

def check_target_5():
    """Check Target 5: Reproducibility"""
    print("\n[5/5] Checking Reproducibility")
    print("-"*40)
    
    checks = {}
    
    # Check reproducibility results
    repro_dir = Path("reproducibility")
    checks["repro_dir_exists"] = repro_dir.exists()
    
    # Check config files
    config_dir = repro_dir / "config"
    checks["config_dir_exists"] = config_dir.exists()
    
    required_config_files = [
        "seed_config.json",
        "environment_snapshot.yml"
    ]
    
    config_files_exist = []
    for file in required_config_files:
        file_path = config_dir / file
        config_files_exist.append(file_path.exists())
    
    checks["all_config_files_exist"] = all(config_files_exist)
    
    # Check test results
    results_dir = repro_dir / "results"
    checks["results_dir_exists"] = results_dir.exists()
    
    if (results_dir / "reproduction_test_results.json").exists():
        with open(results_dir / "reproduction_test_results.json", "r") as f:
            test_results = json.load(f)
        
        checks["reproduction_test_passed"] = test_results.get("overall_passed", False)
    else:
        checks["reproduction_test_passed"] = False
    
    # Check documentation
    doc_dir = repro_dir / "documentation"
    checks["doc_dir_exists"] = doc_dir.exists()
    
    if (doc_dir / "REPRODUCE.md").exists():
        doc_content = (doc_dir / "REPRODUCE.md").read_text()
        checks["reproduce_doc_exists"] = len(doc_content) > 100  # More than just header
    else:
        checks["reproduce_doc_exists"] = False
    
    # Check if test_reproduce.py exists and runs
    test_script = repro_dir / "test_reproduce.py"
    checks["test_script_exists"] = test_script.exists()
    
    # Summary
    print(f"  Reproducibility directory exists: {'✅' if checks['repro_dir_exists'] else '❌'}")
    print(f"  All config files exist: {'✅' if checks['all_config_files_exist'] else '❌'}")
    print(f"  Reproduction test passed: {'✅' if checks['reproduction_test_passed'] else '❌'}")
    print(f"  Reproduction documentation exists: {'✅' if checks['reproduce_doc_exists'] else '❌'}")
    print(f"  Test script exists: {'✅' if checks['test_script_exists'] else '❌'}")
    
    target_passed = all([checks.get("repro_dir_exists", False),
                        checks.get("all_config_files_exist", False),
                        checks.get("reproduction_test_passed", False)])
    print(f"  Target 5 status: {'✅ PASSED' if target_passed else '❌ FAILED'}")
    
    return target_passed, checks

def main():
    """Run all validation checks"""
    print("="*60)
    print("PHASE 4 FINAL VALIDATION")
    print("="*60)
    
    # Run all checks
    target1_passed, target1_checks = check_target_1()
    target2_passed, target2_checks = check_target_2()
    target3_passed, target3_checks = check_target_3()
    target4_passed, target4_checks = check_target_4()
    target5_passed, target5_checks = check_target_5()
    
    # Overall results
    print("\n" + "="*60)
    print("OVERALL VALIDATION RESULTS")
    print("="*60)
    
    all_targets_passed = all([
        target1_passed,
        target2_passed, 
        target3_passed,
        target4_passed,
        target5_passed
    ])
    
    print(f"\nTargets passed: {sum([target1_passed, target2_passed, target3_passed, target4_passed, target5_passed])}/5")
    
    if all_targets_passed:
        print("\n" + "="*60)
        print("✅ ALL PHASE 4 TARGETS ACHIEVED")
        print("READY FOR PHASE 5: PAPER PREPARATION")
        print("="*60)
        
        # Create completion flag
        with open("PHASE4_COMPLETE.flag", "w") as f:
            f.write("Phase 4 completed successfully\n")
            f.write(f"Date: {pd.Timestamp.now().isoformat()}\n")
            f.write(f"Targets achieved: 5/5\n")
        
        print(f"\nCompletion flag created: PHASE4_COMPLETE.flag")
        return True
    else:
        print("\n" + "="*60)
        print("❌ PHASE 4 VALIDATION FAILED")
        print("Fix the issues above before proceeding to Phase 5")
        print("="*60)
        
        # List failed targets
        failed_targets = []
        if not target1_passed: failed_targets.append("Target 1: Unified Pipeline")
        if not target2_passed: failed_targets.append("Target 2: Benchmark Comparisons")
        if not target3_passed: failed_targets.append("Target 3: Scalability Tests")
        if not target4_passed: failed_targets.append("Target 4: Error Analysis")
        if not target5_passed: failed_targets.append("Target 5: Reproducibility")
        
        print(f"\nFailed targets:")
        for target in failed_targets:
            print(f"  • {target}")
        
        return False

if __name__ == "__main__":
    # Import pandas only when needed
    import pandas as pd
    
    success = main()
    
    if success:
        sys.exit(0)
    else:
        sys.exit(1)
