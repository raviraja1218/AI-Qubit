import pandas as pd
import os
import json
from pathlib import Path

print("FINAL PHASE 1 VALIDATION CHECK")
print("="*50)

results = {
    "published": {"path": "data/published_devices.csv", "status": "UNKNOWN"},
    "synthetic_csv": {"path": "data/synthetic_devices.csv", "status": "UNKNOWN"},
    "synthetic_batch": {"path": "data/synthetic_batch", "status": "UNKNOWN"},
    "transfer": {"path": "data/qiskit_coherence.csv", "status": "UNKNOWN"}
}

# Check each path
for name, info in results.items():
    path = info["path"]
    print(f"\n{name.upper()}: {path}")
    
    if os.path.exists(path):
        print(f"  ✅ Exists")
        
        if name in ["published", "synthetic_csv", "transfer"]:
            try:
                df = pd.read_csv(path)
                info["status"] = "OK"
                info["rows"] = len(df)
                info["columns"] = len(df.columns)
                print(f"  ✅ Readable: {len(df)} rows, {len(df.columns)} cols")
            except Exception as e:
                info["status"] = f"ERROR: {e}"
                print(f"  ❌ Unreadable: {e}")
                
        elif name == "synthetic_batch":
            if os.path.isdir(path):
                sim_dirs = list(Path(path).glob("simulation_*"))
                info["status"] = "OK"
                info["simulation_count"] = len(sim_dirs)
                print(f"  ✅ Directory: {len(sim_dirs)} simulations")
                
                if sim_dirs:
                    # Check one simulation
                    sample = sim_dirs[0]
                    param_file = sample / "parameters.json"
                    if param_file.exists():
                        print(f"  ✅ Sample simulation has parameters.json")
                    else:
                        print(f"  ⚠️  Sample missing parameters.json")
            else:
                info["status"] = "ERROR: Not a directory"
                print(f"  ❌ Not a directory")
    else:
        info["status"] = "ERROR: Does not exist"
        print(f"  ❌ Does not exist")

# Overall check
print("\n" + "="*50)
print("OVERALL STATUS:")

all_ok = all(info["status"] == "OK" for info in results.values())
if all_ok:
    print("🎉 PHASE 1 COMPLETED SUCCESSFULLY!")
    print("All data is accessible and ready for Phase 2.")
    
    # Show summary
    pub_rows = results["published"]["rows"]
    syn_rows = results["synthetic_csv"]["rows"]
    transfer_rows = results["transfer"]["rows"]
    sim_dirs = results["synthetic_batch"]["simulation_count"]
    
    print(f"\nDATASET SUMMARY:")
    print(f"  Published devices: {pub_rows}")
    print(f"  Synthetic simulations: {syn_rows}")
    print(f"  Transfer samples: {transfer_rows}")
    print(f"  Simulation directories: {sim_dirs}")
    print(f"  TOTAL SAMPLES: {pub_rows + syn_rows}")
    
else:
    print("⚠️  PHASE 1 INCOMPLETE - Some issues found:")
    for name, info in results.items():
        if info["status"] != "OK":
            print(f"  ❌ {name}: {info['status']}")

# Save results
with open("1_data_curation/validation/final_validation_results.json", "w") as f:
    json.dump({"results": results, "phase1_complete": all_ok, "timestamp": pd.Timestamp.now().isoformat()}, f, indent=2)

print(f"\nResults saved to: 1_data_curation/validation/final_validation_results.json")

if all_ok:
    print("\n" + "="*50)
    print("READY FOR PHASE 2: MODEL DEVELOPMENT")
    print("\nIn Phase 2, use these paths:")
    print("  Published data:    'data/published_devices.csv'")
    print("  Synthetic data:    'data/synthetic_devices.csv'")
    print("  Transfer data:     'data/qiskit_coherence.csv'")
    print("  Batch access:      'data/synthetic_batch/'")
