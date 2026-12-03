import subprocess
import xgboost as xgb
print(xgb.__version__)
# FIX: the GPU check no longer crashes on a machine without a GPU (or without torch).
try:
    _smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    HAS_GPU = (_smi.returncode == 0)
    print(_smi.stdout)
except (FileNotFoundError, OSError):
    HAS_GPU = False
XGB_DEVICE = 'cuda' if HAS_GPU else 'cpu'
print(f"XGBoost device: {XGB_DEVICE}")
import matplotlib
matplotlib.use('Agg')
import os, sys
# ---- op_pipeline: run from anywhere; all outputs go to 2_classification/output ----
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from oppipe.settings import Settings
from oppipe.progress import bar
SETTINGS = Settings()
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)
# -----------------------------------------------------------------------------------

import os
import sys
import pandas as pd
import numpy as np
from time import time
import xgboost as xgb
import matplotlib.pyplot as plt
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import RandomizedSearchCV
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs
DATA_PATH  = 'combined_labelled_umap.csv'
OUTPUT_DIR = '.'

# ── Phases to classify ────────────────────────────────────
# Add or remove entries. Script adapts everything else.
# Labels must match the 'Class' column in your CSV exactly.
# FIX: None = use EVERY cluster label found in the CSV.  Before, a fixed list
# (c0..c3) silently dropped c4 and c5 (47 % of the data).
CLASSES = None

# ── Scatter plot axes ─────────────────────────────────────
PLOT_X = 'LQ_3avg'
PLOT_Y = 'Q_4avg'

# ── Feature selection knobs ───────────────────────────────
top_f     = 4               # shortlist top-N features from 40
SFS_RANGE = list(range(1, top_f + 1))  # automatically [1,2,3,4]

# ── Colours (optional) ───────────────────────────────────
# Any class not listed here gets a colour auto-assigned.
CLASS_COLORS = {
    'c0':   'blue',
    'c1':   'red',
    'c2':   'green',
    'c3':   'purple',
    'c4':   'orange',
    'c5':   'brown'
}
if CLASSES is None:
    CLASSES = sorted(pd.read_csv(DATA_PATH, usecols=['cluster_label'])['cluster_label']
                     .dropna().astype(str).unique())
# ── Auto-derived names (do not edit) ─────────────────────
n_phases   = len(CLASSES)
_tag       = f"{n_phases}class"          # e.g. "3class"
LOG_FILE   = os.path.join(OUTPUT_DIR, f'classifier_{_tag}.log')
# ============================================================
# TEE LOGGER
# Mirrors every print() to both terminal and the log file.
# Uses errors='replace' so stray Unicode never crashes on
# Windows cp1252 terminals.
# ============================================================
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except UnicodeEncodeError:
                s.write(data.encode('ascii', errors='replace').decode('ascii'))
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

# ============================================================
# HELPER — assign colours to classes not listed in CLASS_COLORS
# ============================================================
_AUTO_PALETTE = [
    'tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple',
    'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan',
]

def get_color(cls, auto_idx):
    if cls in CLASS_COLORS:
        return CLASS_COLORS[cls], auto_idx
    color = _AUTO_PALETTE[auto_idx % len(_AUTO_PALETTE)]
    return color, auto_idx + 1

# ============================================================
# STARTUP
# ============================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)

_log_fh    = open(LOG_FILE, 'w', buffering=1, encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, _log_fh)

start = time()
print("=" * 70)
print(f"CrCl3 Phase Classifier  —  {n_phases} classes: {CLASSES}")
print(f"Log  : {os.path.abspath(LOG_FILE)}")
print(f"Data : {os.path.abspath(DATA_PATH)}")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

# Drop stray index columns
df.drop([c for c in df.columns if 'Unnamed:' in c], axis=1, inplace=True)

# Drop the original ground-truth 'Class' column, use cluster_label instead
if 'Class' in df.columns:
    df.drop('Class', axis=1, inplace=True)

df.rename(columns={'cluster_label': 'Class'}, inplace=True)

# Drop NaN labels
df = df[df['Class'].notna()].copy()

# Keep ONLY the requested phases
df['Class'] = df['Class'].astype(str)   # ensure '0','1','2','3' not 0,1,2,3
_n_before = len(df)
df = df[df['Class'].isin(CLASSES)].copy()
if len(df) < _n_before:
    print(f"WARNING: {_n_before - len(df)} rows have labels not in CLASSES and were DROPPED.")
df.reset_index(drop=True, inplace=True)

print(f"\nRows after filtering to {CLASSES}: {len(df)}")

if df.empty:
    sys.exit("ERROR: No rows remain after filtering. "
             "Check that CLASSES match the 'Class' column in your CSV.")

# Drop mol_id — not a feature
if 'mol_id' in df.columns:
    df.drop('mol_id', axis=1, inplace=True)

X = df.drop('Class', axis=1).copy()
X.dropna(inplace=True)
df = df.loc[X.index].copy()

feature_names = list(X.columns)
print(f"\nFeature matrix : {X.shape[0]} rows x {X.shape[1]} features")

y_raw = df['Class'].copy()
print(f"\nClass distribution:\n{y_raw.value_counts().to_string()}")

# Warn about any CLASSES entries missing from the filtered data
present = set(y_raw.unique())
for cls in CLASSES:
    if cls not in present:
        print(f"WARNING: '{cls}' listed in CLASSES but absent from CSV. "
              f"Add labelled data or remove it from CLASSES.")

Ly      = LabelEncoder()
y       = Ly.fit_transform(y_raw)
n_cls   = len(Ly.classes_)
mapping = dict(zip(Ly.classes_, Ly.transform(Ly.classes_)))
print(f"\nClass encoding : {mapping}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True
)
print(f"\nTrain: {len(X_train)}   Test: {len(X_test)}")


# ── Shared XGBoost keyword args ───────────────────────────
_xgb_base = dict(
    objective    = 'multi:softmax',
    num_class    = n_cls,
    eval_metric  = 'mlogloss',
    random_state = 42,
    device       = XGB_DEVICE,
    tree_method  = 'hist',
)

print("\n" + "=" * 70)
print(f"STAGE 1: XGBoost on all {len(feature_names)} Steinhardt OPs")
print("=" * 70)

t1 = time()
model_all = xgb.XGBClassifier(**_xgb_base)
model_all.fit(X_train, y_train)
print(f"Training time  : {(time()-t1)/60:.2f} min")

pred_tr = model_all.predict(X_train)
pred_te = model_all.predict(X_test)
print(f"Train acc      : {accuracy_score(y_train, pred_tr)*100:.2f}%")
print(f"Test  acc      : {accuracy_score(y_test,  pred_te)*100:.2f}%")
print(f"Balanced test  : {balanced_accuracy_score(y_test, pred_te)*100:.2f}%")
print(f"Confusion matrix (all OPs):\n{confusion_matrix(y_test, pred_te)}")

print("\n" + "=" * 70)
print(f"STAGE 2: XGBoost on top {top_f} features by importance")
print("=" * 70)

imp_series = pd.Series(model_all.feature_importances_, index=X_train.columns)
top_cols   = imp_series.sort_values(ascending=False).index[:top_f]
top_names  = list(top_cols)
print(f"Top {top_f} features: {top_names}")

X_train_top = X_train[top_cols]
X_test_top  = X_test[top_cols]

t2 = time()
model_top = xgb.XGBClassifier(**_xgb_base)
model_top.fit(X_train_top, y_train)
print(f"Training time  : {(time()-t2)/60:.2f} min")

pred_tr2 = model_top.predict(X_train_top)
pred_te2 = model_top.predict(X_test_top)
print(f"Train acc      : {accuracy_score(y_train, pred_tr2)*100:.2f}%")
print(f"Test  acc      : {accuracy_score(y_test,  pred_te2)*100:.2f}%")
print(f"Balanced test  : {balanced_accuracy_score(y_test, pred_te2)*100:.2f}%")
print(f"Confusion matrix (top {top_f} OPs):\n{confusion_matrix(y_test, pred_te2)}")

# Feature importance bar chart
fig, ax = plt.subplots(figsize=(10, 6))
imp_series.sort_values(ascending=False)[:top_f].plot(kind='bar', ax=ax)
ax.set_title(f'Top {top_f} Feature Importances  [{_tag}]', fontsize=14)
ax.set_xlabel('Order Parameter', fontsize=12)
ax.set_ylabel('Importance', fontsize=12)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
_imp_path = os.path.join(OUTPUT_DIR, f'CrCr_feature_importances_{_tag}.png')
plt.savefig(_imp_path, dpi=300)
plt.close()
print(f"Feature importance plot saved -> {_imp_path}")

print("\n" + "=" * 70)
print("STAGE 3: Hyperparameter tuning (RandomizedSearchCV, cv=3)")
print("=" * 70)

param_grid = {
    'n_estimators':  [20, 50, 100, 150, 200, 300, 400, 500],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth':     [3, 5, 8, 10, 15],
    'subsample':     [0.6, 0.7, 0.8],
}

R_search = RandomizedSearchCV(
    xgb.XGBClassifier(**_xgb_base),
    param_grid, cv=3, n_jobs=1,  # n_jobs=1 required for GPU
    verbose=1,
    n_iter=10, random_state=42
)
R_search.fit(X_train_top, y_train)
best_params = R_search.best_params_
print(f"Best hyperparameters: {best_params}")

print("\n" + "=" * 70)
print("STAGE 4: Sequential Forward Selection (SFS)")
print("=" * 70)

tic = time()
train_accs, test_accs = [], []

sfs_models = {}
for n in bar(SFS_RANGE, desc='SFS feature sets', unit='set'):
    model_iter = xgb.XGBClassifier(
        **best_params, **{k: v for k, v in _xgb_base.items()
                          if k not in best_params}
    )

    sfs = SFS(
        model_iter,
        k_features=n,
        forward=True,
        floating=False,
        verbose=0,
        scoring='accuracy',
        cv=5,
        n_jobs=1          # n_jobs=1: avoids WSL2/Windows deadlock
    )
    sfs.fit(X_train_top, y_train)

    X_tr_sel = sfs.transform(X_train_top)
    X_te_sel = sfs.transform(X_test_top)

    model_iter.fit(X_tr_sel, y_train)

    # Save model
    _pkl = os.path.join(OUTPUT_DIR, f'XgbCrCr_{_tag}_{n}feat.pkl')
    with open(_pkl, 'wb') as fh:
        pickle.dump(model_iter, fh)
    # FIX: also save a self-describing bundle: model + feature names in the
    # training order + class names.  identify_phases.py reads the features from
    # it, so MODEL_FEATURES can no longer get out of sync with the model.
    _bundle = os.path.join(OUTPUT_DIR, f'XgbCrCr_{_tag}_{n}feat_bundle.pkl')
    with open(_bundle, 'wb') as fh:
        pickle.dump({'model': model_iter,
                     'features': [top_names[i] for i in sfs.k_feature_idx_],
                     'classes': [str(c) for c in Ly.classes_]}, fh)

    tr_acc  = accuracy_score(y_train, model_iter.predict(X_tr_sel))
    te_acc  = accuracy_score(y_test,  model_iter.predict(X_te_sel))
    bal_acc = balanced_accuracy_score(y_test, model_iter.predict(X_te_sel))
    train_accs.append(tr_acc)
    test_accs.append(te_acc)

    cm_sel   = confusion_matrix(y_test, model_iter.predict(X_te_sel))
    selected = [top_names[i] for i in sfs.k_feature_idx_]
    sfs_models[n] = (model_iter, selected)

    print(f"\n--- {n} feature(s) ---")
    print(f"Selected         : {selected}")
    print(f"Train accuracy   : {tr_acc*100:.2f}%")
    print(f"Test  accuracy   : {te_acc*100:.2f}%")
    print(f"Balanced test    : {bal_acc*100:.2f}%")
    print(f"Confusion matrix :\n{cm_sel}")

    # Confusion matrix plot
    fig_cm, ax_cm = plt.subplots(figsize=(max(5, n_cls + 2), max(4, n_cls + 1)))
    ConfusionMatrixDisplay(confusion_matrix=cm_sel,
                           display_labels=Ly.classes_).plot(
        ax=ax_cm, colorbar=False, cmap='Blues')
    ax_cm.set_title(f'Confusion Matrix [{_tag}] — {n} feature(s)', fontsize=12)
    plt.tight_layout()
    _cm_path = os.path.join(OUTPUT_DIR, f'CrCr_CM_{_tag}_{n}feat.png')
    plt.savefig(_cm_path, dpi=300)
    plt.close()

    # SFS progression plot
    fig_sfs = plot_sfs(sfs.get_metric_dict(confidence_interval=0.95),
                       kind='std_dev')
    plt.title(f'SFS Progression [{_tag}] — {n} feature(s)', fontsize=13)
    plt.grid()
    plt.tight_layout()
    _sfs_path = os.path.join(OUTPUT_DIR, f'CrCr_SFS_{_tag}_{n}.png')
    plt.savefig(_sfs_path, dpi=300)
    plt.close()

print(f"\nTotal SFS time: {(time()-tic)/3600:.3f} hours")

# ── Interactive 3D view of the classifier -> artifacts/xgboost.html ──────────
# Model with 3 features (or the largest one available); every row is drawn in
# the space of its features, coloured by cluster.
try:
    import plotly.graph_objects as go
    os.makedirs('artifacts', exist_ok=True)
    n_show = 3 if 3 in sfs_models else max(sfs_models)
    model_show, feats_show = sfs_models[n_show]
    axes3 = list(feats_show[:3])
    for f_ in top_names:                     # fewer than 3 features -> fill with top ones
        if len(axes3) == 3:
            break
        if f_ not in axes3:
            axes3.append(f_)
    pred_show = Ly.inverse_transform(model_show.predict(df[feats_show].to_numpy()))
    fig3 = go.Figure()
    auto_idx = 0
    for cls in Ly.classes_:
        m_ = (df['Class'] == cls).to_numpy()
        col_, auto_idx = get_color(cls, auto_idx)
        fig3.add_trace(go.Scatter3d(
            x=df.loc[m_, axes3[0]], y=df.loc[m_, axes3[1]], z=df.loc[m_, axes3[2]],
            mode='markers', name=f'{cls} (n={int(m_.sum())})',
            marker=dict(size=1.5, opacity=0.5, color=col_.replace('tab:', ''))))
    wrong = pred_show != df['Class'].to_numpy()
    fig3.update_layout(
        title=f'XGBoost {n_show}-feature model {feats_show}  -  all {len(df)} rows, '
              f'{100 * (1 - wrong.mean()):.2f}% correct',
        scene=dict(xaxis_title=axes3[0], yaxis_title=axes3[1], zaxis_title=axes3[2]),
        legend=dict(itemsizing='constant'), width=900, height=700)
    fig3.write_html(os.path.join('artifacts', 'xgboost.html'))
    print("3D view of the classifier saved -> artifacts/xgboost.html")
except Exception as e:                       # never stop the run for a plot
    print(f"WARNING: could not write artifacts/xgboost.html ({e})")

plt.figure(figsize=(8, 5))
plt.plot(SFS_RANGE, [a*100 for a in train_accs], marker='o', label='Train')
plt.plot(SFS_RANGE, [a*100 for a in test_accs],  marker='s', label='Test')
plt.xlabel('Number of selected features', fontsize=13)
plt.ylabel('Accuracy (%)', fontsize=13)
plt.title(f'CrCl3 [{_tag}]: accuracy vs feature count', fontsize=13)
plt.legend(fontsize=12)
plt.grid()
plt.tight_layout()
_acc_path = os.path.join(OUTPUT_DIR, f'CrCr_accuracy_vs_features_{_tag}.png')
plt.savefig(_acc_path, dpi=300)
plt.close()
print(f"Accuracy curve saved -> {_acc_path}")

print(f"\nCluster plot: {PLOT_X} vs {PLOT_Y}")

for col in [PLOT_X, PLOT_Y]:
    if col not in df.columns:
        print(f"WARNING: '{col}' not found in CSV — skipping cluster plot.\n"
              f"Set PLOT_X / PLOT_Y to one of: {list(df.columns)}")
        break
else:
    fig, ax = plt.subplots(figsize=(10, 8))
    auto_idx = 0
    for cls in Ly.classes_:
        mask  = df['Class'] == cls
        n_cls_rows = int(mask.sum())
        color, auto_idx = get_color(cls, auto_idx)
        print(f"  '{cls}': {n_cls_rows} rows  (color: {color})")
        ax.scatter(
            df.loc[mask, PLOT_X],
            df.loc[mask, PLOT_Y],
            label=f'{cls} (n={n_cls_rows})',
            color=color,
            alpha=0.3, s=5, rasterized=True
        )
    ax.set_xlabel(PLOT_X, fontsize=14)
    ax.set_ylabel(PLOT_Y, fontsize=14)
    ax.set_title(f'CrCl3 [{_tag}]: {PLOT_X} vs {PLOT_Y}', fontsize=14)
    ax.legend(fontsize=12, markerscale=4)
    ax.grid(True, linestyle='--', alpha=0.35)
    plt.tight_layout()
    _scatter_path = os.path.join(OUTPUT_DIR, f'CrCr_cluster_{_tag}.png')
    plt.savefig(_scatter_path, dpi=300)
    plt.close()
    print(f"Cluster plot saved -> {_scatter_path}")

    print(f"\nTotal script time : {(time()-start)/60:.2f} min")
print(f"Full log written  -> {os.path.abspath(LOG_FILE)}")

sys.stdout = sys.__stdout__
_log_fh.close()