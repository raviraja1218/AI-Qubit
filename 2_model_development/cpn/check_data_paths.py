import os
import pandas as pd

print("Checking data paths in project root:", os.getcwd())
print("\nChecking relative to current directory (2_model_development/cpn):")

paths_to_check = [
    "data/synthetic_devices.csv",  # Relative from project root
    "../data/synthetic_devices.csv",  # Relative from cpn directory
    "../../data/synthetic_devices.csv",  # Go up two levels
    "/home/raviraja/ai_topology_ml/data/synthetic_devices.csv",  # Absolute
]

for path in paths_to_check:
    exists = os.path.exists(path)
    print(f"\n{path}:")
    print(f"  Exists: {exists}")
    if exists:
        try:
            df = pd.read_csv(path)
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)[:5]}...")
        except Exception as e:
            print(f"  Error reading: {e}")

# Check project root structure
print("\n\nProject root structure:")
os.chdir("/home/raviraja/ai_topology_ml")
print("Current directory:", os.getcwd())
print("\nFiles in data/:")
print(os.listdir("data"))

# Check symlinks
print("\nSymlinks in data/:")
for item in os.listdir("data"):
    full_path = os.path.join("data", item)
    if os.path.islink(full_path):
        print(f"{item} -> {os.readlink(full_path)}")
