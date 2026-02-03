import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

print("=== DATA DIAGNOSIS ===")

# Load the physics-based data
df = pd.read_csv('physics_based_data.csv')
print(f"Total samples: {len(df)}")

# Check basic statistics
print(f"\n=== BASIC STATISTICS ===")
print(df[['T1_ms', 'T2_ms']].describe())

# Check if there are any patterns at all
print(f"\n=== SIMPLE PATTERN CHECK ===")

# Try a simple linear relationship check
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Prepare features
X = df[['nanowire_length_nm', 'nanowire_diameter_nm', 
        'superconductor_thickness_nm', 'magnetic_field_T',
        'disorder_parameter_meV']].values
y_t1 = df['T1_ms'].values
y_t2 = df['T2_ms'].values

# Split
X_train, X_test, y1_train, y1_test = train_test_split(X, y_t1, test_size=0.2, random_state=42)
_, _, y2_train, y2_test = train_test_split(X, y_t2, test_size=0.2, random_state=42)

# Train simple linear model
model = LinearRegression()
model.fit(X_train, y1_train)
y1_pred = model.predict(X_test)
r2_t1 = r2_score(y1_test, y1_pred)

model.fit(X_train, y2_train)
y2_pred = model.predict(X_test)
r2_t2 = r2_score(y2_test, y2_pred)

print(f"Simple Linear Regression:")
print(f"  T1 R²: {r2_t1:.4f}")
print(f"  T2 R²: {r2_t2:.4f}")

# Check if predicting mean gives R² ~ 0
y1_mean = np.full_like(y1_test, y1_test.mean())
r2_t1_mean = r2_score(y1_test, y1_mean)

y2_mean = np.full_like(y2_test, y2_test.mean())
r2_t2_mean = r2_score(y2_test, y2_mean)

print(f"\nPredicting mean value:")
print(f"  T1 R²: {r2_t1_mean:.4f}")
print(f"  T2 R²: {r2_t2_mean:.4f}")

# Check correlation matrix
print(f"\n=== CORRELATION MATRIX ===")
corr_cols = ['nanowire_length_nm', 'nanowire_diameter_nm', 'superconductor_thickness_nm',
             'magnetic_field_T', 'disorder_parameter_meV', 'T1_ms', 'T2_ms']
corr_matrix = df[corr_cols].corr()
print(corr_matrix[['T1_ms', 'T2_ms']])

# Create diagnostic plots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

# T1 vs features
features = ['nanowire_length_nm', 'nanowire_diameter_nm', 'disorder_parameter_meV']
for i, feat in enumerate(features):
    axes[0, i].scatter(df[feat], df['T1_ms'], alpha=0.6)
    axes[0, i].set_xlabel(feat)
    axes[0, i].set_ylabel('T1 (ms)')
    corr = np.corrcoef(df[feat], df['T1_ms'])[0, 1]
    axes[0, i].set_title(f'T1 vs {feat}\ncorr: {corr:.3f}')

# T2 vs features
for i, feat in enumerate(features):
    axes[1, i].scatter(df[feat], df['T2_ms'], alpha=0.6)
    axes[1, i].set_xlabel(feat)
    axes[1, i].set_ylabel('T2 (ms)')
    corr = np.corrcoef(df[feat], df['T2_ms'])[0, 1]
    axes[1, i].set_title(f'T2 vs {feat}\ncorr: {corr:.3f}')

plt.tight_layout()
plt.savefig('data_diagnosis.png', dpi=150, bbox_inches='tight')
print(f"\nDiagnostic plot saved: data_diagnosis.png")

# Check data ranges
print(f"\n=== DATA RANGES ===")
print("T1 range: {:.1f} to {:.1f} ms".format(df['T1_ms'].min(), df['T1_ms'].max()))
print("T2 range: {:.1f} to {:.1f} ms".format(df['T2_ms'].min(), df['T2_ms'].max()))
print("Length range: {:.1f} to {:.1f} nm".format(df['nanowire_length_nm'].min(), df['nanowire_length_nm'].max()))
print("Disorder range: {:.1f} to {:.1f} meV".format(df['disorder_parameter_meV'].min(), df['disorder_parameter_meV'].max()))

# Check for any NaN or infinite values
print(f"\n=== DATA QUALITY ===")
print("NaN values:", df.isna().sum().sum())
print("Infinite values:", np.isfinite(df.select_dtypes(include=[np.number]).values).all())
