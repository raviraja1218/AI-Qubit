import os
import pandas as pd

print("Testing data access...")
print(f"Current dir: {os.getcwd()}")

paths = [
    ("published", "data/published_devices.csv"),
    ("synthetic", "data/synthetic_devices.csv"),
    ("transfer", "data/qiskit_coherence.csv"),
    ("synthetic_batch", "data/synthetic_batch")
]

all_ok = True
for name, path in paths:
    print(f"\n{name}: {path}")
    if os.path.exists(path):
        print(f"  ✅ Exists")
        if name != "synthetic_batch":
            try:
                df = pd.read_csv(path, nrows=2)
                print(f"  ✅ Readable: {len(df.columns)} columns")
                print(f"     Sample: {list(df.columns)[:3]}...")
            except Exception as e:
                print(f"  ❌ Cannot read: {e}")
                all_ok = False
        else:
            # Check directory
            import glob
            sims = glob.glob(os.path.join(path, "simulation_*"))
            print(f"  ✅ Directory: {len(sims)} simulations")
    else:
        print(f"  ❌ Does not exist")
        all_ok = False

if all_ok:
    print("\n🎉 ALL DATA ACCESSIBLE!")
else:
    print("\n⚠️  Some data not accessible")
