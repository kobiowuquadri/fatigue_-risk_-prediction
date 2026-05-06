"""
Step 1: Data Exploration
Load and explore the wearables health dataset in my project on fatigue risk prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_DIR = Path('data')
OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

print("="*70)
print("STEP 1: DATA EXPLORATION.....")
print("="*70)

csv_path = DATA_DIR / 'wearables_health_6mo_daily.csv'
print(f"\nLoading data from: {csv_path}")

try:
    df = pd.read_csv(csv_path)
    print("Data loaded successfully!")
except FileNotFoundError:
    print(f"ERROR: Could not find {csv_path}")
    print("Please make sure your CSV file is in the 'data' folder")
    exit(1)

print(f"\n{'='*70}")
print("DATASET OVERVIEW")
print(f"{'='*70}")
print(f"Shape: {df.shape}")
print(f"Number of rows: {df.shape[0]:,}")
print(f"Number of columns: {df.shape[1]}")

print(f"\n{'='*70}")
print("COLUMNS")
print(f"{'='*70}")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2}. {col}")

print(f"\n{'='*70}")
print("FIRST 5 ROWS")
print(f"{'='*70}")
print(df.head())

print(f"\n{'='*70}")
print("DATA TYPES")
print(f"{'='*70}")
print(df.dtypes)

print(f"\n{'='*70}")
print("MISSING VALUES")
print(f"{'='*70}")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing,
    'Percentage': missing_pct
})
missing_data = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

if len(missing_data) > 0:
    print(missing_data)
else:
    print("No missing values found!")

print(f"\n{'='*70}")
print("STATISTICAL SUMMARY")
print(f"{'='*70}")
print(df.describe())

print(f"\n{'='*70}")
print("CATEGORICAL VARIABLES")
print(f"{'='*70}")
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts().head())

print(f"\n{'='*70}")
print("KEY INSIGHTS FOR FATIGUE PREDICTION")
print(f"{'='*70}")
print(f"Unique users: {df['user_id'].nunique()}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Average sleep duration: {df['sleep_duration_hours'].mean():.2f} hours")
print(f"Average stress score: {df['stress_score'].mean():.2f}")
print(f"Average resting HR: {df['resting_hr_bpm'].mean():.2f} bpm")
print(f"Average HRV: {df['hrv_rmssd_ms'].mean():.2f} ms")

print(f"\n{'='*70}")
print("CREATING VISUALIZATIONS")
print(f"{'='*70}")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].hist(df['sleep_duration_hours'].dropna(), bins=30, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Sleep Duration Distribution', fontweight='bold')
axes[0, 0].set_xlabel('Hours')
axes[0, 0].set_ylabel('Frequency')

axes[0, 1].hist(df['stress_score'].dropna(), bins=30, color='coral', edgecolor='black')
axes[0, 1].set_title('Stress Score Distribution', fontweight='bold')
axes[0, 1].set_xlabel('Score (0-100)')
axes[0, 1].set_ylabel('Frequency')

axes[1, 0].hist(df['hrv_rmssd_ms'].dropna(), bins=30, color='lightgreen', edgecolor='black')
axes[1, 0].set_title('Heart Rate Variability Distribution', fontweight='bold')
axes[1, 0].set_xlabel('HRV (ms)')
axes[1, 0].set_ylabel('Frequency')

axes[1, 1].hist(df['steps'].dropna(), bins=30, color='gold', edgecolor='black')
axes[1, 1].set_title('Daily Steps Distribution', fontweight='bold')
axes[1, 1].set_xlabel('Steps')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
output_path = OUTPUT_DIR / 'data_exploration.png'
plt.savefig(output_path, dpi=100, bbox_inches='tight')
print(f" Visualization saved to: {output_path}")

print(f"\n{'='*70}")
print(" STEP 1 COMPLETE!!!!!")
print(f"{'='*70}")
print("\nNext step: Run step2_target_creation.py")