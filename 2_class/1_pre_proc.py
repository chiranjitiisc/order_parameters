import os, sys
# ---- op_pipeline: run from anywhere; all outputs go to 2_classification/output ----
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from oppipe.settings import Settings
SETTINGS = Settings()
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)
# -----------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle, os
os.makedirs('artifacts', exist_ok=True)

CMAP_CATEG = [
    '#2980b9', '#c0392b', '#27ae60', '#8e44ad',
    '#d35400', '#f39c12', '#2c3e50', '#7f8c8d',
]
COMBINED = os.path.join(os.path.dirname(HERE), '1_reference_ops', 'output', 'combined.csv')
if not os.path.isfile(COMBINED):
    sys.exit(f'{COMBINED} not found: run section 1 first')
df = pd.read_csv(COMBINED)
print(f'Input: {COMBINED}')
print(f"Shape: {df.shape}")
print(f"\nClass distribution:\n{df['Class'].value_counts()}")
X = df.drop('Class', axis=1)
print(f"feature matrix shape: {X.shape}")
feature_cols = [c for c in df.columns if c != 'Class']
X_raw = df[feature_cols].values
y_str = df['Class'].values
assert np.isfinite(X_raw).all(), "NaN/inf in descriptors"
le = LabelEncoder()
y_true = le.fit_transform(y_str)   
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
print(f"Samples : {len(X_raw)}")
print("Scaler fitted on the full dataset.")
preprocessed = dict(
    df=df,
    feature_cols=feature_cols,
    X_raw=X_raw,
    y_str=y_str,
    y_true=y_true,
    le=le,
    scaler=scaler,
    X_scaled=X_scaled,
    CMAP_CATEG=CMAP_CATEG,
)
with open('artifacts/preprocessed_data.pkl', 'wb') as f:
    pickle.dump(preprocessed, f)
print("Saved -> artifacts/preprocessed_data.pkl")