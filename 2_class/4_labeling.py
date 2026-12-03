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
import pickle, os
os.makedirs('artifacts', exist_ok=True)
with open('artifacts/preprocessed_data.pkl', 'rb') as f:
    prep = pickle.load(f)
with open('artifacts/umap_embedding.pkl', 'rb') as f:
    umap_out = pickle.load(f)
with open('artifacts/gmm_results.pkl', 'rb') as f:
    gmm_out = pickle.load(f)
df       = prep['df']
X_raw    = prep['X_raw']
scaler   = prep['scaler']
reducer  = umap_out['reducer']
gmm_init = gmm_out['gmm_init']      # the INIT_K-component GMM
comp_map = gmm_out['comp_map']      # GMM component -> merged cluster id
k_final  = gmm_out['k_final']

# Same rows that UMAP/GMM were fitted on -> reuse the fitted embedding.
# Only new/other rows need reducer.transform().
if len(X_raw) == len(umap_out['X_umap']):
    X_full_umap = umap_out['X_umap']
else:
    X_full_umap = reducer.transform(scaler.transform(X_raw))

# FIX: gmm.predict() returns the raw INIT_K components (c0..c5 before), NOT the
# merged clusters.  Sum the component probabilities inside each merged cluster.
P  = gmm_init.predict_proba(X_full_umap)
Pm = np.stack([P[:, comp_map == c].sum(axis=1) for c in range(k_final)], axis=1)
full_clusters = Pm.argmax(axis=1)
confidence    = Pm.max(axis=1)

df_full = df.copy()
df_full['cluster_label'] = [f'c{c}' for c in full_clusters]
print(df_full['cluster_label'].value_counts().sort_index())
print(f"Points with merged-cluster confidence < 0.9: {(confidence < 0.9).mean():.2%}")

# Which reference simulation each cluster came from (only to help you name them)
if 'Class' in df_full.columns:
    comp = pd.crosstab(df_full['cluster_label'], df_full['Class'])
    print("\nCluster composition (rows from each reference simulation):")
    print(comp)
    comp.to_csv('cluster_composition.csv')
    print("Saved -> cluster_composition.csv")

df_full.drop(columns=['Class'], errors='ignore').to_csv('combined_labelled_umap.csv', index=False)
print(f"\nSaved -> combined_labelled_umap.csv  ({len(df_full)} rows)")
with open('artifacts/full_clusters.pkl', 'wb') as f:
    pickle.dump(dict(full_clusters=full_clusters, confidence=confidence,
                     X_full_umap=X_full_umap), f)
print("Saved -> artifacts/full_clusters.pkl")
