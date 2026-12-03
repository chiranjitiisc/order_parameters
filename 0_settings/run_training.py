#!/usr/bin/env python3
"""
run_training.py  --  run section 1 and section 2 one after the other
====================================================================
    section 1   1_reference_ops/compute_reference_ops.py   order parameters + combined.csv
    section 2   2_classification/1_pre_proc.py              scale the data
                2_classification/2_umap_emb.py              UMAP
                2_classification/3_gmm.py                   GMM clusters
                2_classification/4_labeling.py              cluster label of every row
                2_classification/5_xboost.py                XGBoost models (+ artifacts/xgboost.html)
                2_classification/6_plots.py                 extra plots (only with --plots)

Usage (Windows Command Prompt, from the op_pipeline folder):
    python run_training.py               use the paths written in settings.py
    python run_training.py --ask         ask for the reference trajectory paths first
    python run_training.py --start umap  start at a later step (earlier outputs must exist)
    python run_training.py --plots       also run 6_plots.py
    python run_training.py --show        open the plot windows (they are always saved)

Steps for --start:  ops, pre_proc, umap, gmm, labeling, xgboost, plots
"""

import os
import re
import sys
import time
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from oppipe.settings import Settings, SETTINGS_FILE     # noqa: E402

STEPS = [
    ("ops",      "section 1: reference order parameters", os.path.join("1_reference_ops", "compute_reference_ops.py")),
    ("pre_proc", "section 2: scale the data",             os.path.join("2_classification", "1_pre_proc.py")),
    ("umap",     "section 2: UMAP",                       os.path.join("2_classification", "2_umap_emb.py")),
    ("gmm",      "section 2: GMM clusters",               os.path.join("2_classification", "3_gmm.py")),
    ("labeling", "section 2: cluster labels",             os.path.join("2_classification", "4_labeling.py")),
    ("xgboost",  "section 2: XGBoost",                    os.path.join("2_classification", "5_xboost.py")),
    ("plots",    "section 2: extra plots",                os.path.join("2_classification", "6_plots.py")),
]


def clean_path(txt):
    """Accept pasted paths with quotes or backslashes; return a path with '/'."""
    return txt.strip().strip('"').strip("'").replace("\\", "/")


def ask_references(s):
    """Ask for each reference trajectory (Enter keeps the current one)."""
    refs = s.references()
    print("\nReference trajectories (press Enter to keep the current value)")
    new = {}
    for name, traj, frames in refs:
        print(f"\n  [{name}]")
        t = input(f"    trajectory [{traj}]: ")
        f = input(f"    frames     [{frames}]: ")
        new[name] = (clean_path(t) if t.strip() else traj.replace("\\", "/"),
                     f.strip() or frames)
    for name, (t, _) in new.items():
        if not os.path.isfile(t):
            sys.exit(f"\nfile not found for '{name}': {t}")
    ans = input("\nSave these paths in settings.py for next time? [Y/n]: ").strip().lower()
    if ans in ("", "y", "yes"):
        text = open(SETTINGS_FILE, encoding="utf-8").read()
        for name, (t, f) in new.items():
            pat_t = r'("%s"\s*:\s*\{\s*"trajectory"\s*:\s*)r?"[^"]*"' % re.escape(name)
            pat_f = r'("%s"\s*:\s*\{[^{}]*?"frames"\s*:\s*)"[^"]*"' % re.escape(name)
            text, n1 = re.subn(pat_t, lambda m: m.group(1) + f'"{t}"', text)
            text, n2 = re.subn(pat_f, lambda m: m.group(1) + f'"{f}"', text)
            if n1 != 1 or n2 != 1:
                sys.exit(f"could not update '{name}' in settings.py automatically; please edit it by hand")
        with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("settings.py updated.")
        return None
    # use the paths for this run only: a copy of settings.py with REFERENCES replaced
    tmp = os.path.join(ROOT, "1_reference_ops", "output", "settings_this_run.py")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(open(SETTINGS_FILE, encoding="utf-8").read())
        fh.write("\n\n# ---- paths entered in run_training.py (this run only) ----\nREFERENCES = {\n")
        for name, (t, f) in new.items():
            fh.write(f'    "{name}": {{"trajectory": "{t}", "frames": "{f}"}},\n')
        fh.write("}\n")
    print(f"using these paths for this run only ({tmp})")
    return tmp


def summary():
    out = os.path.join(ROOT, "2_classification", "output")
    comp = os.path.join(out, "cluster_composition.csv")
    if os.path.isfile(comp):
        print("\ncluster_composition.csv (rows of each reference in each cluster):")
        print(open(comp).read())
    logs = [f for f in os.listdir(out) if f.startswith("classifier_") and f.endswith(".log")] \
        if os.path.isdir(out) else []
    for lg in logs:
        txt = open(os.path.join(out, lg), encoding="utf-8", errors="replace").read()
        blocks = re.findall(r"--- (\d+) feature\(s\) ---\s*Selected\s*:\s*(\[.*?\]).*?Test\s+accuracy\s*:\s*([\d.]+%)",
                            txt, flags=re.S)
        if blocks:
            print(f"models in {lg}:")
            for n, feats, acc in blocks:
                print(f"  {n} feature(s): {feats:<45s} test accuracy {acc}")
    print("\nNext: check the cluster numbers above, then set CLUSTER_ROLES and MODEL in settings.py.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ask", action="store_true", help="ask for the reference trajectory paths")
    ap.add_argument("--start", choices=[k for k, _, _ in STEPS], default="ops", help="first step to run")
    ap.add_argument("--plots", action="store_true", help="also run 6_plots.py")
    ap.add_argument("--show", action="store_true", help="open plot windows (they are always saved)")
    a = ap.parse_args()

    s = Settings()
    env = dict(os.environ)
    env["SHOW_PLOTS"] = "1" if a.show else "0"
    if a.ask:
        tmp = ask_references(s)
        if tmp:
            env["OPPIPE_SETTINGS"] = tmp
        s = Settings(env.get("OPPIPE_SETTINGS", SETTINGS_FILE))

    print("\nsettings :", s.path)
    print(f"cutoff   : {s.rcut} A     Cr type : {s.cr_type}")
    for name, traj, frames in s.references():
        ok = "ok" if os.path.isfile(traj) else "NOT FOUND"
        print(f"  {name:<20s} {frames:<10s} {traj}   [{ok}]")
    first = [k for k, _, _ in STEPS].index(a.start)
    if first == 0 and not all(os.path.isfile(t) for _, t, _ in s.references()):
        sys.exit("\nA reference trajectory was not found. Fix the path in settings.py (or use --ask).")

    todo = [st for st in STEPS[first:] if st[0] != "plots" or a.plots]
    t_all = time.time()
    for i, (key, label, script) in enumerate(todo, 1):
        print(f"\n{'=' * 70}\n[{i}/{len(todo)}] {label}   ({script})\n{'=' * 70}", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(ROOT, script)], cwd=ROOT, env=env)
        if r.returncode != 0:
            sys.exit(f"\nSTOPPED: {script} failed (exit code {r.returncode}). "
                     f"Fix the problem, then continue with:  python run_training.py --start {key}")
        print(f"-- {key} done in {time.time() - t0:.0f} s")
    print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} min.")
    summary()


if __name__ == "__main__":
    main()
