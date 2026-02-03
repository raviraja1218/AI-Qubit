import json
import numpy as np

# Load and fix the data
with open('paper_ready_results.json', 'r') as f:
    data = json.load(f)

# Fix numpy bool to Python bool
def convert_numpy_types(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj

# Convert all numpy types
data_fixed = convert_numpy_types(data)

# Save fixed version
with open('paper_ready_results_fixed.json', 'w') as f:
    json.dump(data_fixed, f, indent=2)

print("✅ Fixed JSON saved: paper_ready_results_fixed.json")
print(f"Paper ready: {data_fixed['paper_ready']}")
print(f"Achieved target: {data_fixed['achieved_target']}")
