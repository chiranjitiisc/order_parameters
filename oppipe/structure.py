"""
structure.py  --  final label of every Cr: sheet / chain / connected chains
===========================================================================
(was network_phases.py)

The model gives a LOCAL label per Cr atom:
    chain_segment  2 Cr neighbours along a chain (and chain ends)
    sheet          3 Cr neighbours at ~120 deg inside a sheet
    junction       where chains are connected, and the Cr next to them
The model cannot see that sheet EDGE atoms belong to a sheet (their
neighbours are not all sheet), so it often calls them junction.  A sheet is a
honeycomb of flat 6-membered Cr rings, and every edge atom still sits in one.

FINAL LABEL (column final_label)
    unstructured      no Cr neighbour, or a frame before the nucleation onset
    small_cluster     its connected Cr cluster has fewer than MIN_SIZE Cr
    sheet             in a honeycomb patch: >= SHEET_MIN_RINGS flat 6-rings
                      sharing edges (all Cr-Cr-Cr angles 120 +/- RING_MAX_ANGLE_DEV,
                      RMS out-of-plane <= RING_MAX_OOP, mean bond >= RING_MIN_BOND);
                      plus any Cr bonded to >= 2 patch Cr (edge of an unfinished ring)
    chain             otherwise, model role chain_segment
    connected_chains  otherwise, model role junction (or sheet outside a patch)
A single 6-ring on its own is NOT a sheet: such rings form where 3 chains meet.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .lammps import read_frames
from .progress import bar

RING_MAX_ANGLE_DEV = 35.0   # deg
RING_MAX_OOP = 0.60         # Angstrom
RING_MIN_BOND = 3.30        # Angstrom (sheet Cr-Cr ~3.5 A, chain Cr-Cr ~3.1 A)
SHEET_MIN_RINGS = 2
MIN_SIZE = 4
COS_LO = np.cos(np.radians(120.0 + RING_MAX_ANGLE_DEV))
COS_HI = np.cos(np.radians(120.0 - RING_MAX_ANGLE_DEV))

LABELS = ["sheet", "chain", "connected_chains", "small_cluster", "unstructured"]
COLORS = {"sheet": "tab:red", "chain": "tab:blue", "connected_chains": "tab:green",
          "small_cluster": "tab:orange", "unstructured": "0.6"}
R_NONE, R_SEG, R_SHEET, R_JUNC = 0, 1, 2, 3
ROLE_CODE = {"chain_segment": R_SEG, "sheet": R_SHEET, "junction": R_JUNC, "unstructured": R_NONE}


def bonds(r, H, periodic, rcut):
    """Adjacency matrix and minimum-image vectors d[i, j] = r_i - r_j (periodic axes only)."""
    d = r[:, None, :] - r[None, :, :]
    f = d @ np.linalg.inv(H)
    per = np.asarray(periodic, bool)
    f[..., per] -= np.round(f[..., per])
    d = f @ H
    A = (d * d).sum(-1) < rcut * rcut
    np.fill_diagonal(A, False)
    return A, d


def honeycomb_rings(A, d):
    """Flat 6-membered Cr rings with all Cr-Cr-Cr angles near 120 deg and long bonds."""
    n = len(A)
    nbrs = [np.flatnonzero(A[i]) for i in range(n)]
    ok = {}                                       # ok[(p, c)] = q with angle p-c-q ~ 120 deg
    for c in range(n):
        nb = nbrs[c]
        if len(nb) < 2:
            continue
        u = -d[c, nb]
        u = u / np.linalg.norm(u, axis=1)[:, None]
        cosm = u @ u.T
        good = (cosm >= COS_LO) & (cosm <= COS_HI)
        for a, p in enumerate(nb):
            ok[(int(p), c)] = [int(q) for q in nb[good[a]]]
    rings = {}
    for s in range(n):
        for n1 in nbrs[s]:
            n1 = int(n1)
            if n1 <= s:
                continue
            stack = [[s, n1]]
            while stack:
                path = stack.pop()
                p, c = path[-2], path[-1]
                for q in ok.get((p, c), ()):
                    if len(path) == 6:
                        if q == s and n1 in ok.get((c, s), ()):
                            rings.setdefault(tuple(sorted(path)), path)
                        continue
                    if q <= s or q in path:
                        continue
                    stack.append(path + [q])
    out = []
    for path in rings.values():
        xyz = np.array([d[k, path[0]] for k in path])
        bond = np.mean([np.linalg.norm(d[path[k], path[(k + 1) % 6]]) for k in range(6)])
        xyz -= xyz.mean(0)
        flat = np.linalg.svd(xyz, compute_uv=False)[-1] / np.sqrt(6) <= RING_MAX_OOP
        if flat and bond >= RING_MIN_BOND:
            out.append(path)
    return out


def sheet_patches(rings, n):
    """Group rings that share an edge into patches; keep those with >= SHEET_MIN_RINGS rings."""
    R = [set(x) for x in rings]
    parent = list(range(len(R)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            if len(R[i] & R[j]) >= 2:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(R)):
        groups.setdefault(root(i), []).append(i)
    patch = np.full(n, -1, int)
    pid = 0
    for members in groups.values():
        if len(members) < SHEET_MIN_RINGS:
            continue
        patch[sorted(set().union(*[R[i] for i in members]))] = pid
        pid += 1
    return patch


def classify_frame(A, d, code, pre_onset):
    n = len(A)
    lab = np.full(n, "unstructured", object)
    in_ring = np.zeros(n, bool)
    patch = np.full(n, -1, int)
    nc, comp = connected_components(csr_matrix(A), directed=False)
    csize = np.bincount(comp, minlength=nc)[comp]
    if pre_onset:
        return lab, in_ring, patch, np.zeros(n, int), csize, 0
    rings = honeycomb_rings(A, d)
    for R in rings:
        in_ring[R] = True
    patch = sheet_patches(rings, n)
    for _ in range(2):                            # edge Cr of an unfinished ring
        free = np.flatnonzero((patch < 0) & (code >= 0))
        added = False
        for i in free:
            nb = patch[A[i]]
            nb = nb[nb >= 0]
            if len(nb) >= 2:
                patch[i] = np.bincount(nb).argmax()
                added = True
        if not added:
            break
    psize = np.zeros(n, int)
    if (patch >= 0).any():
        cnt = np.bincount(patch[patch >= 0])
        psize[patch >= 0] = cnt[patch[patch >= 0]]
    deg = A.sum(1)
    lab[:] = "connected_chains"
    lab[code == R_SEG] = "chain"
    lab[patch >= 0] = "sheet"
    lab[csize < MIN_SIZE] = "small_cluster"
    lab[(deg == 0) | (code < 0)] = "unstructured"
    return lab, in_ring, patch, psize, csize, len(rings)


def run(traj, labeled_csv, out_dir, tag, cr_type, rcut):
    """Write <tag>_final_labeled.csv, _final_fractions.csv and _final_evolution.png."""
    from .steinhardt import lattice_from_bounds
    lab = pd.read_csv(labeled_csv, usecols=["timestep", "frame", "cr_index", "phase", "role"])
    ts_list = np.sort(lab["timestep"].unique())
    t_row = {t: i for i, t in enumerate(ts_list)}
    n_max = int(lab["cr_index"].max())
    CODE = np.full((len(ts_list), n_max), -1, np.int8)
    ROLE = np.full((len(ts_list), n_max), "isolated", object)
    ti = lab["timestep"].map(t_row).to_numpy()
    ci = lab["cr_index"].to_numpy() - 1
    CODE[ti, ci] = lab["role"].map(ROLE_CODE).to_numpy()
    ROLE[ti, ci] = lab["role"].to_numpy()
    pre = set(lab.loc[lab["role"] == "unstructured", "timestep"])
    wanted = set(lab["frame"].unique())

    cols = {k: [] for k in ["timestep", "frame", "cr_index", "role", "final_label",
                            "in_hex_ring", "sheet_patch", "sheet_patch_size", "cluster_size"]}
    rows = []
    pbar = bar(total=len(wanted), desc="  final labels", unit="frame")
    for fr in read_frames(traj, wanted):
        pbar.update(1)
        if fr.timestep not in t_row:
            continue
        types = fr.column("type").astype(int)
        r = fr.positions()[types == cr_type]
        H, _, _ = lattice_from_bounds(fr.box_header, fr.bounds)
        n = len(r)
        code = np.full(n, -1, np.int8); role = np.full(n, "isolated", object)
        m = min(n, n_max)
        code[:m] = CODE[t_row[fr.timestep], :m]; role[:m] = ROLE[t_row[fr.timestep], :m]
        A, d = bonds(r, H, fr.periodic(), rcut)
        out, ring, patch, psize, csize, nr = classify_frame(A, d, code, fr.timestep in pre)
        for k, v in (("timestep", np.full(n, fr.timestep)), ("frame", np.full(n, fr.number)),
                     ("cr_index", np.arange(1, n + 1)), ("role", role), ("final_label", out),
                     ("in_hex_ring", ring.astype(np.int8)), ("sheet_patch", patch),
                     ("sheet_patch_size", psize), ("cluster_size", csize)):
            cols[k].append(v)
        row = {"timestep": fr.timestep, "frame": fr.number, "n_cr": n, "n_hex_rings": nr,
               "n_sheet_patches": int(patch.max() + 1), "largest_sheet_patch": int(psize.max())}
        for k in LABELS:
            row[f"frac_{k}"] = float((out == k).mean())
        rows.append(row)

    pbar.close()
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    p1 = os.path.join(out_dir, f"{tag}_final_labeled.csv")
    df.to_csv(p1, index=False)
    fr_df = pd.DataFrame(rows)
    fr_df.to_csv(os.path.join(out_dir, f"{tag}_final_fractions.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in LABELS:
        ax.plot(fr_df["timestep"], fr_df[f"frac_{k}"], label=k, color=COLORS[k], lw=1.0,
                ls="--" if k == "unstructured" else "-")
    ax.set_xlabel("timestep"); ax.set_ylabel("fraction of all Cr"); ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"{tag} - final labels (cutoff {rcut} A)")
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{tag}_final_evolution.png"), dpi=150)
    plt.close(fig)

    post = fr_df[~fr_df["timestep"].isin(pre)]
    print("  final labels (mean after onset): " +
          ", ".join(f"{k} {100 * post[f'frac_{k}'].mean():.1f}%" for k in LABELS))
    return p1
