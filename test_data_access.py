import pandas as pd
import os

print("Testing data access for Phase 2 models...")

# Define the paths (as they should be used in Phase 2)
PATHS = {
    "published": "data/published_devices.csv",
    "synthetic": "data/synthetic_devices.csv", 
    "transfer": "data/qiskit_coherence.csv",
    "synthetic_batch": "data/synthetic_batch"
}

all_ok = True

# Test each file
for name, path in PATHS.items():
    print(f"\n{name.upper()}: {path}")
    
    if os.path.exists(path):
        print(f"  ✅ File/Directory exists")
        
        if name in ["published", "synthetic", "transfer"]:
            try:
                # Try to read the CSV
                df = pd.read_csv(path)
                print(f"  ✅ Can read CSV: {len(df)} rows, {len(df.columns)} columns")
                print(f"     Columns: {list(df.columns)[:5]}...")
            except Exception as e:
                print(f"  ❌ Cannot read CSV: {e}")
                all_ok = False
        elif name == "synthetic_batch":
            # Count simulation directories
            import glob
            sim_dirs = glob.glob(os.path.join(path, "simulation_*"))
            print(f"  ✅ Contains {len(sim_dirs)} simulation directories")
            if len(sim_dirs) > 0:
                # Check one directory
                sample_dir = sim_dirs[0]
                print(f"     Sample dir: {os.path.basename(sample_dir)}")
                if os.path.exists(os.path.join(sample_dir, "parameters.json")):
                    print(f"     ✓ Has parameters.json")
    else:
        print(f"  ❌ Does not exist")
        all_ok = False

# Combined dataset test
if all_ok:
    print("\n" + "="*50)
    print("TESTING COMBINED DATASET CREATION...")
    try:
        # Read published and synthetic
        df_pub = pd.read_csv(PATHS["published"])
        df_syn = pd.read_csv(PATHS["synthetic"])
        
        print(f"Published: {len(df_pub)} devices")
        print(f"Synthetic: {len(df_syn)} simulations")
        print(f"Total: {len(df_pub) + len(df_syn)} samples")
        
        # Check they have compatible columns
        common_cols = set(df_pub.columns) & set(df_syn.columns)
        print(f"Common columns: {len(common_cols)}")
        print(f"  {list(common_cols)[:8]}...")
        
        print("\n✅ DATA READY FOR PHASE 2 MODELS")
        
    except Exception as e:
        print(f"❌ Combined test failed: {e}")
else:
    print("\n❌ SOME DATA PATHS ARE INACCESSIBLE")

print("\n" + "="*50)
print("PHASE 2 USAGE EXAMPLE:")
print("""
# In Phase 2 models, use:
published_data = pd.read_csv("data/published_devices.csv")
synthetic_data = pd.read_csv("data/synthetic_devices.csv")
transfer_data = pd.read_csv("data/qiskit_coherence.csv")

# To access individual simulations:
import glob
sim_dirs = glob.glob("data/synthetic_batch/simulation_*")
""")
