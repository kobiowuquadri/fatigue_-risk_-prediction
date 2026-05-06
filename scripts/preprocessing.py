"""
STEP 3: FEATURE SELECTION, PREPROCESSING & NEXT-DAY TARGET CREATION
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle 
from pathlib import Path

OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

######### --------------------------------------------------
# Load data
######### --------------------------------------------------
print("Loading data...")
df = pd.read_csv(OUTPUT_DIR / 'wearables_with_fatigue.csv')

######## --------------------------------------------------
# 1. SORT & CREATE PREDICTIVE TARGET 
######## --------------------------------------------------
print("Creating next-day prediction target...")

# this is to Ensure data is in correct order for time-shifting
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['user_id', 'date'])

#  here shifting the target up by 1 day per user
# since We want today's features (Row T) to predict tomorrow's fatigue (Row T+1)
df['target_next_day'] = df.groupby('user_id')['fatigue_risk_level'].shift(-1)

# i drop the last row for each user (it has no "tomorrow" to predict)
df_clean = df.dropna(subset=['target_next_day']).copy()

print(f"Original rows: {len(df)}")
print(f"Rows after shifting (removing last day per user): {len(df_clean)}")

# --------------------------------------------------
# Feature Selection
# --------------------------------------------------
feature_cols = [
    'resting_hr_bpm',
    'avg_hr_day_bpm',
    'hrv_rmssd_ms',
    'sleep_duration_hours',
    'sleep_efficiency',
    'stress_score',
    'steps',
    'age',
    'bmi'
]

target_col = 'target_next_day'

######## --------------------------------------------------
# Handle missing values (ie median imputation)
######## --------------------------------------------------
for col in feature_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

######### --------------------------------------------------
# Encoding target labels
######## --------------------------------------------------
print("Encoding targets...")
label_encoder = LabelEncoder()
df_clean[target_col] = label_encoder.fit_transform(df_clean[target_col])

# Save label encoder using pickle
with open(OUTPUT_DIR / 'label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

######### --------------------------------------------------
# USER-WISE TRAIN / VAL / TEST SPLIT
######### --------------------------------------------------
print("Splitting data by user...")
unique_users = df_clean['user_id'].unique()
np.random.seed(42)
np.random.shuffle(unique_users)

n_users = len(unique_users)
train_users = unique_users[:int(0.7 * n_users)]
val_users   = unique_users[int(0.7 * n_users):int(0.85 * n_users)]
test_users  = unique_users[int(0.85 * n_users):]

train_df = df_clean[df_clean['user_id'].isin(train_users)]
val_df   = df_clean[df_clean['user_id'].isin(val_users)]
test_df  = df_clean[df_clean['user_id'].isin(test_users)]

########## --------------------------------------------------
# Split features and labels
########## --------------------------------------------------
X_train = train_df[feature_cols].values
y_train = train_df[target_col].values

X_val = val_df[feature_cols].values
y_val = val_df[target_col].values

X_test = test_df[feature_cols].values
y_test = test_df[target_col].values

######## --------------------------------------------------
# Feature scaling (fit on TRAIN only)
######## --------------------------------------------------
print("Scaling features...")
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# here save scaler using pickle
with open(OUTPUT_DIR / 'scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

############ --------------------------------------------------
# i save outputs for training step
############ --------------------------------------------------
np.save(OUTPUT_DIR / 'X_train.npy', X_train)
np.save(OUTPUT_DIR / 'y_train.npy', y_train)

np.save(OUTPUT_DIR / 'X_val.npy', X_val)
np.save(OUTPUT_DIR / 'y_val.npy', y_val)

np.save(OUTPUT_DIR / 'X_test.npy', X_test)
np.save(OUTPUT_DIR / 'y_test.npy', y_test)

# here i save X_test_scaled for Step 5 to use directly
np.save(OUTPUT_DIR / 'X_test_scaled.npy', X_test)

print(f"\n Preprocessing complete!")
print(f"Target: Predicting '{target_col}' (Tomorrow's Fatigue)")
print(f"Train samples: {X_train.shape[0]}")
print(f"Validation samples: {X_val.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")
print(f"Scaler and LabelEncoder saved to '{OUTPUT_DIR}' ")