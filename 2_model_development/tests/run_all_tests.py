import sys
import os
import subprocess
import json

def run_test(test_name, test_command, test_dir):
    """Run a single test and return results"""
    print(f"\n{'='*60}")
    print(f"RUNNING: {test_name}")
    print(f"{'='*60}")
    
    # Change to test directory
    original_dir = os.getcwd()
    os.chdir(test_dir)
    
    try:
        # Run the test
        result = subprocess.run(
            ['python', test_command],
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        # Check result
        if result.returncode == 0:
            print(f"✅ {test_name}: PASSED")
            
            # Print last few lines of output
            output_lines = result.stdout.strip().split('\n')
            if len(output_lines) > 5:
                print("\nLast 5 lines of output:")
                for line in output_lines[-5:]:
                    print(f"  {line}")
            else:
                print(f"\nOutput: {result.stdout.strip()}")
            
            return {
                'name': test_name,
                'status': 'PASSED',
                'returncode': result.returncode,
                'output': result.stdout.strip()[-500:],  # Last 500 chars
                'error': result.stderr.strip()[-200:] if result.stderr else None
            }
        else:
            print(f"❌ {test_name}: FAILED (return code: {result.returncode})")
            
            # Print error
            if result.stderr:
                print(f"\nError output (last 10 lines):")
                error_lines = result.stderr.strip().split('\n')
                for line in error_lines[-10:]:
                    print(f"  {line}")
            
            return {
                'name': test_name,
                'status': 'FAILED',
                'returncode': result.returncode,
                'output': result.stdout.strip()[-500:] if result.stdout else None,
                'error': result.stderr.strip()[-500:] if result.stderr else None
            }
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {test_name}: TIMEOUT (exceeded 5 minutes)")
        return {
            'name': test_name,
            'status': 'TIMEOUT',
            'returncode': -1,
            'output': None,
            'error': 'Test timed out after 5 minutes'
        }
    except Exception as e:
        print(f"💥 {test_name}: EXCEPTION ({str(e)})")
        return {
            'name': test_name,
            'status': 'EXCEPTION',
            'returncode': -1,
            'output': None,
            'error': str(e)
        }
    finally:
        # Return to original directory
        os.chdir(original_dir)

def run_phase2_tests():
    """Run all Phase 2 tests"""
    print("="*60)
    print("PHASE 2 COMPREHENSIVE TEST SUITE")
    print("="*60)
    print("Starting all Phase 2 model development tests...")
    
    # Define tests
    tests = [
        {
            'name': 'CPN Forward/Backward Test',
            'command': 'test_forward.py',
            'directory': '../cpn'
        },
        {
            'name': 'CPN Architecture Diagram',
            'command': 'architecture.py',
            'directory': '../cpn'
        },
        {
            'name': 'TopoGen Constraints Test',
            'command': 'constraints.py',
            'directory': '../topogen'
        },
        {
            'name': 'TopoGen Generation Test',
            'command': 'test_generation.py',
            'directory': '../topogen'
        },
        {
            'name': 'TopoGen Architecture Diagram',
            'command': 'architecture.py',
            'directory': '../topogen'
        },
        {
            'name': 'RMEM Model Test',
            'command': 'lstm_controller.py',
            'directory': '../rmem'
        },
        {
            'name': 'RMEM Real-time Test',
            'command': 'test_realtime.py',
            'directory': '../rmem'
        },
        {
            'name': 'RMEM Architecture Diagram',
            'command': 'architecture.py',
            'directory': '../rmem'
        },
        {
            'name': 'Model Compatibility Test',
            'command': 'model_compatibility.py',
            'directory': '../unified_framework'
        }
    ]
    
    # Run tests
    results = []
    all_passed = True
    
    for test in tests:
        result = run_test(test['name'], test['command'], test['directory'])
        results.append(result)
        
        if result['status'] != 'PASSED':
            all_passed = False
    
    # Generate summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print(f"{'='*60}")
    
    passed_count = sum(1 for r in results if r['status'] == 'PASSED')
    total_count = len(results)
    
    print(f"Tests passed: {passed_count}/{total_count}")
    print(f"Success rate: {(passed_count/total_count*100):.1f}%")
    
    # Detailed results
    print(f"\nDetailed Results:")
    for result in results:
        status_icon = '✅' if result['status'] == 'PASSED' else '❌'
        print(f"  {status_icon} {result['name']}: {result['status']}")
    
    # Check for critical failures
    critical_tests = ['CPN Forward/Backward Test', 'TopoGen Generation Test', 
                      'RMEM Real-time Test', 'Model Compatibility Test']
    
    critical_passed = all(
        any(r['name'] == test_name and r['status'] == 'PASSED' for r in results)
        for test_name in critical_tests
    )
    
    # Check for architecture diagrams
    diagrams_created = all(
        os.path.exists(f"../{component}/architecture.png")
        for component in ['cpn', 'topogen', 'rmem']
    )
    
    # Check for unified framework diagram
    unified_diagram_exists = os.path.exists("../unified_framework/unified_framework.png")
    
    print(f"\nArchitecture Diagrams:")
    print(f"  CPN: {'✅' if os.path.exists('../cpn/architecture.png') else '❌'}")
    print(f"  TopoGen: {'✅' if os.path.exists('../topogen/architecture.png') else '❌'}")
    print(f"  RMEM: {'✅' if os.path.exists('../rmem/architecture.png') else '❌'}")
    print(f"  Unified Framework: {'✅' if unified_diagram_exists else '❌'}")
    
    # Generate JSON report
    report = {
        'phase': 2,
        'total_tests': total_count,
        'passed_tests': passed_count,
        'success_rate': passed_count / total_count * 100,
        'critical_tests_passed': critical_passed,
        'diagrams_created': diagrams_created and unified_diagram_exists,
        'test_results': results,
        'requirements': {
            'all_tests_pass': all_passed,
            'critical_tests_pass': critical_passed,
            'architecture_diagrams_exist': diagrams_created and unified_diagram_exists,
            'ready_for_phase3': all_passed and critical_passed and diagrams_created and unified_diagram_exists
        }
    }
    
    # Save report
    with open('phase2_test_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nReport saved to: phase2_test_report.json")
    
    # Final verdict
    print(f"\n{'='*60}")
    print("PHASE 2 COMPLETION VERDICT")
    print(f"{'='*60}")
    
    if report['requirements']['ready_for_phase3']:
        print("✅ PHASE 2 COMPLETE - READY FOR PHASE 3")
        
        # Create completion marker
        with open("phase2_complete.flag", "w") as f:
            f.write("Phase 2 completed successfully\n")
            f.write(f"Tests passed: {passed_count}/{total_count}\n")
            f.write(f"Critical tests: {'PASSED' if critical_passed else 'FAILED'}\n")
            f.write(f"Diagrams created: {'YES' if diagrams_created else 'NO'}\n")
        
        return True
    else:
        print("❌ PHASE 2 INCOMPLETE - FIX ISSUES BEFORE PROCEEDING")
        
        # Print what's missing
        print("\nMissing requirements:")
        if not all_passed:
            print("  ✗ Not all tests passed")
        if not critical_passed:
            print("  ✗ Critical tests failed")
        if not diagrams_created:
            print("  ✗ Architecture diagrams missing")
        if not unified_diagram_exists:
            print("  ✗ Unified framework diagram missing")
        
        return False

def check_memory_requirements():
    """Check memory requirements for RTX 4050"""
    print(f"\n{'='*60}")
    print("MEMORY REQUIREMENTS CHECK")
    print(f"{'='*60}")
    
    import torch
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
        
        print(f"GPU: {gpu_name}")
        print(f"Total memory: {total_memory:.1f} GB")
        
        # Estimate model memory requirements
        # These are rough estimates based on model sizes
        estimates = {
            'CPN': 1.2,  # GB
            'TopoGen': 2.5,  # GB
            'RMEM': 0.8,  # GB
            'Data': 0.5,  # GB
            'Overhead': 0.5  # GB
        }
        
        total_estimate = sum(estimates.values())
        
        print(f"\nEstimated memory requirements:")
        for model, memory in estimates.items():
            print(f"  {model}: {memory:.1f} GB")
        
        print(f"  Total estimate: {total_estimate:.1f} GB")
        
        if total_estimate < total_memory * 0.9:  # Leave 10% buffer
            print(f"\n✅ Memory requirements within GPU limits")
            return True
        else:
            print(f"\n⚠️ Memory requirements may exceed GPU limits")
            print(f"  Consider: batch size reduction, gradient checkpointing, mixed precision")
            return True  # Still proceed, but with warning
    else:
        print("CUDA not available - skipping GPU memory check")
        return True

if __name__ == "__main__":
    print("Starting Phase 2 Comprehensive Testing...")
    
    # Check memory first
    memory_ok = check_memory_requirements()
    
    if not memory_ok:
        print("⚠️ Proceeding with tests despite memory warning")
    
    # Run all tests
    tests_passed = run_phase2_tests()
    
    if tests_passed:
        print("\n" + "="*60)
        print("🎉 PHASE 2 COMPLETED SUCCESSFULLY")
        print("="*60)
        print("All models implemented and tested.")
        print("Architecture diagrams generated.")
        print("Ready for Phase 3: Training & Validation.")
        print("="*60)
        sys.exit(0)
    else:
        print("\n" + "="*60)
        print("⚠️ PHASE 2 INCOMPLETE")
        print("="*60)
        print("Some tests failed. Please fix issues before proceeding.")
        print("Check phase2_test_report.json for details.")
        print("="*60)
        sys.exit(1)
