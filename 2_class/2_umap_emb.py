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
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import umap
import pickle, os
os.makedirs('artifacts', exist_ok=True)
with open('artifacts/preprocessed_data.pkl', 'rb') as f:
    prep = pickle.load(f)
le          = prep['le']
CMAP_CATEG  = prep['CMAP_CATEG']
X_scaled = prep['X_scaled']
y = prep.get('y_true')
N_NEIGHBORS  = 40
MIN_DIST     = 0.05
N_COMPONENTS = 3
N_EPOCHS     = 300
RANDOM_SEED  = 42
reducer = umap.UMAP(
    n_neighbors  = N_NEIGHBORS,
    min_dist     = MIN_DIST,
    n_components = N_COMPONENTS,
    n_epochs     = N_EPOCHS,
    random_state = RANDOM_SEED,
    metric       = 'euclidean',
    verbose      = True,          # progress of the optimisation (tqdm bar)
)
print("Fitting UMAP on full dataset...")
X_umap = reducer.fit_transform(X_scaled)
print(f"\nUMAP output shape  — {X_umap.shape}")
print(f"Embedding range    — min: {X_umap.min():.3f}  max: {X_umap.max():.3f}")
umap_out = dict(
    reducer=reducer,
    X_umap=X_umap,
    y=y,
    umap_params=dict(
        n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
        n_components=N_COMPONENTS, n_epochs=N_EPOCHS,
        random_state=RANDOM_SEED,
    ),
)

with open('artifacts/umap_embedding.pkl', 'wb') as f:
    pickle.dump(umap_out, f)

print("Saved -> artifacts/umap_embedding.pkl")