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
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
from itertools import combinations
from scipy.special import xlogy
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
import plotly.graph_objects as go
import plotly.express as px
import pickle, os

os.makedirs('artifacts', exist_ok=True)
with open('artifacts/preprocessed_data.pkl', 'rb') as f:
    prep = pickle.load(f)
with open('artifacts/umap_embedding.pkl', 'rb') as f:
    umap_out = pickle.load(f)
CMAP_CATEG  = prep['CMAP_CATEG']
X_umap      = umap_out['X_umap']
RANDOM_SEED = umap_out['umap_params']['random_state']
# ── USER SETTINGS ─────────────────────────────────────────────────────
K_MAX   = 12   # largest k tried in the AIC/BIC scan
INIT_K  = SETTINGS.init_k       # GMM components to fit (elbow of the AIC/BIC plot)  -> INIT_K in settings.py
K_FINAL = SETTINGS.k_final      # None = auto (see below)                            -> K_FINAL in settings.py
ENTROPY_TOL = SETTINGS.entropy_tol
# FIX: plots are now also SAVED to artifacts/.  Set SHOW_PLOTS=0 (env var) to skip windows.
SHOW_PLOTS = os.environ.get('SHOW_PLOTS', '1') == '1'
# ──────────────────────────────────────────────────────────────────────
k_list = list(range(1, K_MAX + 1))
aic_scores, bic_scores = [], []
for k in bar(k_list, desc='GMM scan (AIC/BIC)', unit='k'):
    gmm = GaussianMixture(
        n_components    = k,
        covariance_type = 'full',
        random_state    = RANDOM_SEED,
        max_iter        = 300,
        n_init          = 3,
    )
    gmm.fit(X_umap)
    if not gmm.converged_:
        print(f"warning: k={k} did not converge")
    aic_scores.append(gmm.aic(X_umap))
    bic_scores.append(gmm.bic(X_umap))
    print(f"k={k:2d}  AIC={aic_scores[-1]:>12.2f}  BIC={bic_scores[-1]:>12.2f}")
norm = lambda a: (np.array(a) - np.min(a)) / (np.max(a) - np.min(a))
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(k_list, norm(aic_scores), marker='o', ms=4, color='#2980b9', lw=2, label='AIC')
ax.plot(k_list, norm(bic_scores), marker='s', ms=4, color='#c0392b', lw=2, label='BIC')
ax.axvline(INIT_K, linestyle='--', color='gray', alpha=0.7, label=f'elbow = {INIT_K}')
ax.set_title('GMM model selection — UMAP embedding', fontsize=13)
ax.set_xlabel('k')
ax.set_ylabel('Normalised information criterion')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('artifacts/aic-bic.png', dpi=200)
plt.show() if SHOW_PLOTS else plt.close()
def baudry_merge(gmm, Z):
    P = gmm.predict_proba(Z)                    # computed once
    K = P.shape[1]
    hard = np.bincount(P.argmax(1), minlength=K)
    M    = {k: P[:, k].copy() for k in range(K)}
    size = {k: int(hard[k]) for k in range(K)}
    term = lambda p: -xlogy(p, p).sum()         # entropy contribution of one group
    S = sum(term(M[k]) for k in M)
    ent, history = [S], []
    while len(M) > 1:
        t = {g: term(M[g]) for g in M}
        (a, b), inc = min(
            ((pair, term(M[pair[0]] + M[pair[1]]) - t[pair[0]] - t[pair[1]])
             for pair in combinations(M, 2)),
            key=lambda x: x[1])
        M[a] = M[a] + M[b]; del M[b]
        size[a] += size[b]; S += inc
        ent.append(S); history.append((a, b, inc, size[a]))
    sizes = [h[3] for h in history]
    x_loc = np.zeros(K)
    for n in range(2, K + 1):
        x_loc[n - 1] = x_loc[n - 2] + sizes[K - n]   # spacing ∝ #points merged (Baudry et al.)
    return history, np.array(ent[::-1]), x_loc

def comp_map_for(history, K, n):
    """Original GMM component -> merged cluster id, for n clusters."""
    comp = np.arange(K)
    for a, b, _, _ in history[:K - n]:
        comp[comp == b] = a
    return np.unique(comp, return_inverse=True)[1]

gmm_init = GaussianMixture(
    n_components    = INIT_K,
    covariance_type = 'full',
    random_state    = RANDOM_SEED,
    max_iter        = 300,
    n_init          = 10,
).fit(X_umap)
print("converged:", gmm_init.converged_)
history, entropies, x_loc = baudry_merge(gmm_init, X_umap)
N = len(X_umap)
entropies_norm = entropies / N
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(
    x_loc,
    entropies_norm,
    'o-',
    color='#2980b9',
    linewidth=1.8,
    markersize=5
)
ax.set_xticks(x_loc)
ax.set_xticklabels(range(1, INIT_K + 1), fontsize=8)
ax.set_xlabel('Number of clusters (spacing ∝ points merged)')
ax.set_ylabel('Normalized entropy (H/N)')
ax.set_title('Normalized Entropy after Successive Merging')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('artifacts/normalized_entropy.png', dpi=200)
plt.show() if SHOW_PLOTS else plt.close()
# ---- choose the number of clusters ----------------------------------------------
# H/N stays ~0 while the remaining clusters do not overlap at all.  Merging two
# clusters that do not overlap costs nothing, so going BELOW that number joins
# separate groups in an arbitrary way (this is how sheet atoms once ended up in
# the chain cluster).  'auto' takes the largest k with H/N <= ENTROPY_TOL.
k_sep = max(k for k in range(1, INIT_K + 1) if entropies_norm[k - 1] <= ENTROPY_TOL)
print("normalised entropy H/N for k = 1..%d:" % INIT_K, np.round(entropies_norm, 4))
print(f"fully separated groups (H/N <= {ENTROPY_TOL}): {k_sep}")
if K_FINAL is None:
    k_final = k_sep
    print(f"k_final = auto -> {k_final}")
else:
    k_final = K_FINAL
    print(f"k_final = {k_final} (from settings.py)")
    if k_final < k_sep:
        print(f"WARNING: k_final={k_final} is below the {k_sep} fully separated groups. "
              "Groups that do not overlap will be merged arbitrarily. Use auto.")
if k_sep == INIT_K:
    print(f"NOTE: all {INIT_K} GMM components are fully separated; consider a larger init_k.")
comp_map   = comp_map_for(history, INIT_K, k_final)
P          = gmm_init.predict_proba(X_umap)
Pm         = np.stack([P[:, comp_map == c].sum(axis=1) for c in range(k_final)], axis=1)
clusters   = Pm.argmax(axis=1)       # hard label
confidence = Pm.max(axis=1)          # soft-assignment confidence
gmm_final = gmm_init
print("cluster sizes:", np.bincount(clusters))
palette = CMAP_CATEG + px.colors.qualitative.Alphabet
fig = go.Figure()
for i in range(k_final):
    mask = clusters == i
    fig.add_trace(go.Scatter3d(
        x=X_umap[mask, 0], y=X_umap[mask, 1], z=X_umap[mask, 2],
        mode='markers',
        name=f'Cluster {i}',
        marker=dict(size=2, color=palette[i], opacity=0.5),
    ))
fig.update_layout(
    title=f'GMM clustering (k={k_final}) — UMAP embedding',
    scene=dict(xaxis_title='UMAP-1', yaxis_title='UMAP-2', zaxis_title='UMAP-3'),
    legend=dict(itemsizing='constant'),
    width=800, height=600,
)
fig.write_html(f'artifacts/gmm_clustering_k{k_final}.html')
if SHOW_PLOTS: fig.show()
from scipy.stats import chi2
REGION_MODE        = 'ellipsoid'   # 'ellipsoid' | 'territory' | 'none'
REGION_OPACITY     = 0.12          # lower = more see-through, higher = more solid
ELLIPSOID_LEVEL    = 0.95          # probability mass inside each ellipsoid
GRID_N             = 32            # 'territory' only: grid points per axis
SUPPORT_PERCENTILE = 2             # 'territory' only: ignore the lowest-density 2% region
palette = CMAP_CATEG + px.colors.qualitative.Alphabet     # no IndexError for k_final > 8
assert X_umap.shape[1] == 3, "region plot assumes a 3D embedding"
fig = go.Figure()
# ── points ───────────────────────────────────────────────────────
for i in range(k_final):
    mask = clusters == i
    fig.add_trace(go.Scatter3d(
        x=X_umap[mask, 0], y=X_umap[mask, 1], z=X_umap[mask, 2],
        mode='markers', name=f'Cluster {i}', legendgroup=f'c{i}',
        marker=dict(size=2, color=palette[i], opacity=0.5),
    ))
# ── regions ──────────────────────────────────────────────────────
if REGION_MODE == 'ellipsoid':
    r = np.sqrt(chi2.ppf(ELLIPSOID_LEVEL, df=3))
    u = np.linspace(0, 2 * np.pi, 28); v = np.linspace(0, np.pi, 28)
    sphere = np.vstack([np.outer(np.cos(u), np.sin(v)).ravel(),
                        np.outer(np.sin(u), np.sin(v)).ravel(),
                        np.outer(np.ones_like(u), np.cos(v)).ravel()])
    for j in range(gmm_init.n_components):
        L   = np.linalg.cholesky(gmm_init.covariances_[j])
        pts = gmm_init.means_[j][:, None] + r * (L @ sphere)
        c   = int(comp_map[j])
        fig.add_trace(go.Mesh3d(
            x=pts[0], y=pts[1], z=pts[2], alphahull=0,
            color=palette[c], opacity=REGION_OPACITY, flatshading=True,
            legendgroup=f'c{c}', showlegend=False,
            hoverinfo='text',
            hovertext=f'GMM component {j} -> cluster {c} (weight {gmm_init.weights_[j]:.3f})',
        ))
elif REGION_MODE == 'territory':
    lo, hi = X_umap.min(0), X_umap.max(0); pad = 0.05 * (hi - lo)
    ax_ = [np.linspace(lo[d] - pad[d], hi[d] + pad[d], GRID_N) for d in range(3)]
    gx, gy, gz = np.meshgrid(*ax_, indexing='ij')
    G   = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    Pg  = gmm_init.predict_proba(G)
    Pmg = np.stack([Pg[:, comp_map == c].sum(axis=1) for c in range(k_final)], axis=1)
    thr = np.percentile(gmm_init.score_samples(X_umap), SUPPORT_PERCENTILE)
    supported = gmm_init.score_samples(G) >= thr
    for c in range(k_final):
        others = np.delete(Pmg, c, axis=1).max(axis=1) if k_final > 1 else 0.0
        margin = np.where(supported, Pmg[:, c] - others, -1.0)     # > 0 where cluster c wins
        if not (margin > 0).any():
            continue
        fig.add_trace(go.Isosurface(
            x=np.round(G[:, 0], 3), y=np.round(G[:, 1], 3), z=np.round(G[:, 2], 3),
            value=np.round(margin, 3), isomin=0, isomax=0, surface_count=1,
            caps=dict(x_show=False, y_show=False, z_show=False),
            colorscale=[[0, palette[c]], [1, palette[c]]], showscale=False,
            opacity=REGION_OPACITY, legendgroup=f'c{c}', showlegend=False,
            name=f'region {c}', hoverinfo='skip',
        ))
fig.update_layout(
    title=f'GMM clustering (k={k_final}) with model regions ({REGION_MODE}) — UMAP embedding',
    scene=dict(xaxis_title='UMAP-1', yaxis_title='UMAP-2', zaxis_title='UMAP-3'),
    legend=dict(itemsizing='constant'),
    width=900, height=700,
)
fig.write_html(f'artifacts/gmm_clustering_k{k_final}_regions.html')
if SHOW_PLOTS: fig.show()
# Silhouette is O(N^2): use a random subsample
sil = silhouette_score(X_umap, clusters, sample_size=10000, random_state=RANDOM_SEED)
print(f"Silhouette (10k sample): {sil:.4f}")

print("\nCluster sizes and mean confidence:")
for c in range(k_final):
    m = clusters == c
    print(f"  cluster {c}: n={m.sum():6d} ({m.mean():6.1%})   mean confidence={confidence[m].mean():.3f}")
print(f"\nPoints with confidence < 0.9: {(confidence < 0.9).mean():.1%}")
for seed in bar(range(3), desc='stability check', unit='seed'):
    g = GaussianMixture(INIT_K, covariance_type='full', n_init=5, max_iter=300,
                        random_state=100 + seed).fit(X_umap)
    h, _, _ = baudry_merge(g, X_umap)
    cm  = comp_map_for(h, INIT_K, k_final)
    Ps  = g.predict_proba(X_umap)
    lab = np.stack([Ps[:, cm == c].sum(axis=1) for c in range(k_final)], axis=1).argmax(axis=1)
    print(f"seed {100+seed}: ARI vs final = {adjusted_rand_score(clusters, lab):.4f}")
gmm_out = dict(
    gmm_final=gmm_final,          # = gmm_init; use comp_map to get merged cluster ids
    gmm_init=gmm_init,
    comp_map=comp_map,
    history=history,
    init_k=INIT_K,
    k_final=k_final,
    clusters=clusters,
    confidence=confidence,
    mapping=None,                 # kept for compatibility (no ground truth)
    model_selection=dict(
        aic_scores=aic_scores, bic_scores=bic_scores, k_list=k_list,
        entropies=entropies, x_loc=x_loc,
    ),
)

with open('artifacts/gmm_results.pkl', 'wb') as f:
    pickle.dump(gmm_out, f)

print("Saved -> artifacts/gmm_results.pkl")