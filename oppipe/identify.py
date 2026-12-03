"""
identify.py  --  label every Cr atom with the trained model  (was identify_phases.py)
====================================================================================
* loads a *_bundle.pkl (model + feature names in training order + class names)
* predicts the cluster (c0, c1, ...) of every Cr atom in every frame
* frames before the nucleation onset are labelled 'unstructured' (gas):
  onset = first frame from which the fraction of under-coordinated Cr
  (Q_4avg > 0.99) stays below 0.30 for 10 frames in a row
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .progress import bar

UNSTRUCTURED = "unstructured"
GAS_PROXY_COL = "Q_4avg"
GAS_PROXY_ABOVE = 0.99
GAS_ONSET_MAXFRAC = 0.30
GAS_ONSET_SUSTAIN = 10
ROLE_COLORS = {"chain_segment": "tab:blue", "sheet": "tab:red", "junction": "tab:green",
               UNSTRUCTURED: "0.6"}


def load_bundle(path):
    """Load a *_bundle.pkl written by 5_xboost.py."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"model not found: {path}\n"
                                "Run section 2 (5_xboost.py) or fix MODEL in settings.py")
    with open(path, "rb") as fh, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = pickle.load(fh)
    if not (isinstance(obj, dict) and {"model", "features", "classes"} <= set(obj)):
        raise ValueError(f"{os.path.basename(path)} is not a bundle (model + features + classes). "
                         "Use one of the *_bundle.pkl files from 5_xboost.py.")
    model = obj["model"]
    if hasattr(model, "set_params") and "device" in model.get_params():
        model.set_params(device="cpu")          # trained on a GPU -> predict on the CPU
    n_feat = getattr(model, "n_features_in_", None)
    if n_feat is not None and n_feat != len(obj["features"]):
        raise ValueError(f"model expects {n_feat} features but the bundle lists {obj['features']}")
    return {"model": model, "features": list(obj["features"]),
            "classes": [str(c) for c in obj["classes"]]}


def predict(df, bundle):
    X = df[bundle["features"]].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("NaN/inf in the order parameters")
    raw = np.empty(len(X), dtype=int)
    step = 200_000
    for a in bar(range(0, len(X), step), desc="  model labels", unit="chunk"):
        raw[a:a + step] = np.asarray(bundle["model"].predict(X[a:a + step])).astype(int)
    return np.asarray(bundle["classes"])[raw]


def detect_onset(df):
    """Timestep of the nucleation onset (see module docstring), or None."""
    if GAS_PROXY_COL not in df.columns:
        print(f"  WARNING: no {GAS_PROXY_COL} column; the pre-nucleation gas cannot be detected.")
        return None
    per = (df.assign(_uc=df[GAS_PROXY_COL] > GAS_PROXY_ABOVE)
             .groupby("timestep")["_uc"].mean())
    t = per.index.values
    ok = per.values < GAS_ONSET_MAXFRAC
    for i in range(len(ok) - GAS_ONSET_SUSTAIN + 1):
        if ok[i:i + GAS_ONSET_SUSTAIN].all():
            return t[i]
    print("  WARNING: nucleation onset not detected; every frame is classified.")
    return None


def run(ops_csv, bundle, roles, out_dir, tag, use_onset=True):
    """Label the atoms; write <tag>_labeled.csv, _phase_fractions.csv, _phase_evolution.png."""
    df = pd.read_csv(ops_csv, float_precision="round_trip")
    missing = [f for f in bundle["features"] if f not in df.columns]
    if missing:
        raise ValueError(f"{ops_csv} lacks the model features {missing}")
    unknown = [c for c in bundle["classes"] if c not in roles]
    if unknown:
        raise ValueError(f"CLUSTER_ROLES in settings.py has no role for {unknown}; "
                         f"model classes are {bundle['classes']}")
    df["phase"] = predict(df, bundle)
    df["role"] = df["phase"].map(roles)
    onset = detect_onset(df) if use_onset else None
    n_pre = 0
    if onset is not None:
        pre = df["timestep"] < onset
        n_pre = int(df.loc[pre, "timestep"].nunique())
        df.loc[pre, ["phase", "role"]] = UNSTRUCTURED
        print(f"  nucleation onset at timestep {onset}: {n_pre} earlier frames set to '{UNSTRUCTURED}'")

    p_lab = os.path.join(out_dir, f"{tag}_labeled.csv")
    df.to_csv(p_lab, index=False)

    cats = [roles[c] for c in bundle["classes"]] + [UNSTRUCTURED]
    counts = (df.groupby(["timestep", "role"]).size().unstack("role", fill_value=0)
                .reindex(columns=cats, fill_value=0))
    frames = df.groupby("timestep")["frame"].first()
    fr = pd.DataFrame({"timestep": counts.index, "frame": frames.reindex(counts.index).values,
                       "n_labelled_cr": counts.sum(axis=1).values})
    for c in cats:
        fr[f"frac_{c}"] = (counts[c] / counts.sum(axis=1)).values
    p_fr = os.path.join(out_dir, f"{tag}_phase_fractions.csv")
    fr.to_csv(p_fr, index=False)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c in cats:
        ax.plot(fr["timestep"], fr[f"frac_{c}"], label=c, color=ROLE_COLORS.get(c, None),
                lw=1.0, ls="--" if c == UNSTRUCTURED else "-")
    ax.set_xlabel("timestep"); ax.set_ylabel("fraction of labelled Cr"); ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"{tag} - model labels per atom" + (f" (onset {onset})" if onset is not None else ""))
    ax.legend(loc="upper right", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{tag}_phase_evolution.png"), dpi=150)
    plt.close(fig)

    post = df[df["role"] != UNSTRUCTURED]
    comp = post["role"].value_counts(normalize=True)
    print("  model labels (after onset): " +
          ", ".join(f"{c} {100 * comp.get(c, 0):.1f}%" for c in cats[:-1]))
    return p_lab, onset
