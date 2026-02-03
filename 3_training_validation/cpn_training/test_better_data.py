import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import json

# Load better data
df = pd.read_csv('better_physics_data.csv')

# Prepare features
le = LabelEncoder()
df['material_encoded'] = le.fit_transform(df['material_system'])

feature_cols = [
    'nanowire_length_nm', 'nanowire_diameter_nm', 
    'superconductor_thickness_nm', 'magnetic_field_T',
    'gate_voltage_V', 'disorder_parameter_meV', 'material_encoded'
]

X = df[feature_cols].values
y_t1 = df['T1_ms'].values
y_t2 = df['T2_ms'].values

# Split data
X_train, X_test, y1_train, y1_test = train_test_split(X, y_t1, test_size=0.2, random_state=42)
_, _, y2_train, y2_test = train_test_split(X, y_t2, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models to test
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
    'MLP (2 layers)': MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
}

results = {}

print("=== TESTING ON BETTER DATA ===")

for name, model in models.items():
    print(f"\n=== Training {name} ===")
    
    # Train for T1
    model.fit(X_train_scaled, y1_train)
    y1_pred = model.predict(X_test_scaled)
    r2_t1 = r2_score(y1_test, y1_pred)
    rmse_t1 = np.sqrt(mean_squared_error(y1_test, y1_pred))
    
    # Train for T2
    model.fit(X_train_scaled, y2_train)
    y2_pred = model.predict(X_test_scaled)
    r2_t2 = r2_score(y2_test, y2_pred)
    rmse_t2 = np.sqrt(mean_squared_error(y2_test, y2_pred))
    
    results[name] = {
        'R2_T1': float(r2_t1),
        'RMSE_T1': float(rmse_t1),
        'R2_T2': float(r2_t2),
        'RMSE_T2': float(rmse_t2)
    }
    
    print(f"T1 R²: {r2_t1:.4f}, RMSE: {rmse_t1:.2f} ms")
    print(f"T2 R²: {r2_t2:.4f}, RMSE: {rmse_t2:.2f} ms")

# Plot results
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for idx, (name, res) in enumerate(results.items()):
    row, col = divmod(idx, 2)
    ax = axes[row, col]
    
    # Get predictions for visualization
    model = list(models.values())[idx]
    model.fit(X_train_scaled, y1_train)  # Retrain for T1
    y1_pred = model.predict(X_test_scaled)
    
    ax.scatter(y1_test, y1_pred, alpha=0.6)
    min_val = min(y1_test.min(), y1_pred.min())
    max_val = max(y1_test.max(), y1_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    ax.set_xlabel('Actual T1 (ms)')
    ax.set_ylabel('Predicted T1 (ms)')
    ax.set_title(f'{name}\nR² = {res["R2_T1"]:.3f}')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('better_data_results.png', dpi=150, bbox_inches='tight')
print(f"\nResults plot saved: better_data_results.png")

# Save results
with open('better_data_model_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n=== SUMMARY ===")
print(f"{'Model':<20} {'T1 R²':<10} {'T2 R²':<10}")
print("-" * 40)
for name, res in results.items():
    print(f"{name:<20} {res['R2_T1']:<10.4f} {res['R2_T2']:<10.4f}")

# Check if we have good baseline
best_r2 = max(res['R2_T1'] for res in results.values())
if best_r2 > 0.7:
    print(f"\n✅ EXCELLENT! Best R²: {best_r2:.3f}")
    print("Ready for CPN training!")
elif best_r2 > 0.5:
    print(f"\n⚠️  MODERATE: Best R²: {best_r2:.3f}")
    print("Acceptable for paper with caveats.")
else:
    print(f"\n❌ POOR: Best R²: {best_r2:.3f}")
    print("Need to improve data generation.")
