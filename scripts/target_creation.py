"""
Step 2: Create Fatigue Risk Target Variable
Creates the classification target based on health indicators in my project on fatigue risk prediction.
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
print("STEP 2: CREATING FATIGUE RISK TARGET VARIABLE")
print("="*70)

csv_path = DATA_DIR / 'wearables_health_6mo_daily.csv'
print(f"\nLoading data from: {csv_path}")
df = pd.read_csv(csv_path)
print(f" Loaded {len(df):,} records")

def calculate_fatigue_risk(row):
    """
    This calculate fatigue risk score based on multiple health indicators
    returns a risk score from 0-14
    
    Indicators:
    - Sleep deprivation (< 6 hours): 0-3 points..
    - Poor sleep efficiency (< 75%): 0-2 points..
    - High stress (> 50): 0-3 points..
    - Low HRV (< 35 ms): 0-2 points..
    - Poor deep sleep (< 15%): 0-2 points..
    - Low activity (< 3000 steps): 0-1 point..
    - Excessive screen time (> 6 hours): 0-1 point..
    """
    
    risk_score = 0

    if pd.notna(row['sleep_duration_hours']):
        if row['sleep_duration_hours'] < 5:
            risk_score += 3
        elif row['sleep_duration_hours'] < 6:
            risk_score += 2
        elif row['sleep_duration_hours'] < 7:
            risk_score += 1

    if pd.notna(row['sleep_efficiency']):
        if row['sleep_efficiency'] < 0.70:
            risk_score += 2
        elif row['sleep_efficiency'] < 0.80:
            risk_score += 1
    

    if pd.notna(row['stress_score']):
        if row['stress_score'] > 80:
            risk_score += 3
        elif row['stress_score'] > 65:
            risk_score += 2
        elif row['stress_score'] > 50:
            risk_score += 1
    
    if pd.notna(row['hrv_rmssd_ms']):
        if row['hrv_rmssd_ms'] < 25:
            risk_score += 2
        elif row['hrv_rmssd_ms'] < 35:
            risk_score += 1
    
    if pd.notna(row['sleep_stage_deep_pct']):
        if row['sleep_stage_deep_pct'] < 10:
            risk_score += 2
        elif row['sleep_stage_deep_pct'] < 15:
            risk_score += 1
    

    if pd.notna(row['steps']):
        if row['steps'] < 3000:
            risk_score += 1
    
   
    if pd.notna(row['screen_time_min']):
        if row['screen_time_min'] > 360:
            risk_score += 1
    
    return risk_score

print("\nCalculating fatigue risk scores...")
df['fatigue_risk_score'] = df.apply(calculate_fatigue_risk, axis=1)

def categorize_fatigue(score):
    """Categorize fatigue risk into three levels"""
    if score <= 3:
        return 'Low'
    elif score <= 7:
        return 'Medium'
    else:
        return 'High'

df['fatigue_risk_level'] = df['fatigue_risk_score'].apply(categorize_fatigue)

print(f"\n{'='*70}")
print("FATIGUE RISK SCORE DISTRIBUTION")
print(f"{'='*70}")
print(df['fatigue_risk_score'].describe())

print(f"\n{'='*70}")
print("FATIGUE RISK LEVEL DISTRIBUTION")
print(f"{'='*70}")
counts = df['fatigue_risk_level'].value_counts()
print(counts)
print("\nPercentages:")
percentages = df['fatigue_risk_level'].value_counts(normalize=True) * 100
for level, pct in percentages.items():
    print(f"{level}: {pct:.2f}%")

print(f"\n{'='*70}")
print("SAMPLE RECORDS WITH FATIGUE LEVELS")
print(f"{'='*70}")
sample_cols = ['user_id', 'date', 'sleep_duration_hours', 'stress_score', 
               'hrv_rmssd_ms', 'sleep_efficiency', 'fatigue_risk_score', 'fatigue_risk_level']
print(df[sample_cols].head(20))


fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].hist(df['fatigue_risk_score'], bins=15, color='skyblue', edgecolor='black')
axes[0].set_title('Fatigue Risk Score Distribution', fontweight='bold', fontsize=14)
axes[0].set_xlabel('Risk Score', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].grid(True, alpha=0.3)

colors = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}
risk_counts = df['fatigue_risk_level'].value_counts()
bars = axes[1].bar(risk_counts.index, risk_counts.values, 
                   color=[colors[x] for x in risk_counts.index],
                   edgecolor='black', linewidth=2)
axes[1].set_title('Fatigue Risk Level Distribution', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Risk Level', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].grid(True, alpha=0.3, axis='y')

for bar in bars:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
output_path = OUTPUT_DIR / 'fatigue_distribution.png'
plt.savefig(output_path, dpi=100, bbox_inches='tight')
print(f"\n Visualization saved to: {output_path}")

output_csv = OUTPUT_DIR / 'wearables_with_fatigue.csv'
df.to_csv(output_csv, index=False)
print(f" Data with fatigue labels saved to: {output_csv}")

print(f"\n{'='*70}")
print(" STEP 2 COMPLETE!")
print(f"{'='*70}")
print("\nNext step: Run step3_preprocessing.py")