#!/usr/bin/env python3
"""
SECTION 3  --  colour a new trajectory
======================================
One command per trajectory:

    python run_testing.py  PATH\\TO\\traj.lammpstrj  --name 900K

Steps (results in 3_testing/results/<name>/):
  1. order parameters for the model's features (+ Q_4avg for gas detection)
       -> <name>_ops_avg.csv           (same code as section 1; same cutoff)
  2. model label of every Cr atom (chain_segment / sheet / junction)
       -> <name>_labeled.csv, <name>_phase_fractions.csv, <name>_phase_evolution.png
  3. final label of every Cr (sheet / chain / connected_chains / small_cluster)
       -> <name>_final_labeled.csv, <name>_final_fractions.csv, <name>_final_evolution.png
  4. coloured trajectories for OVITO
       -> <name>_final_labels.xyz   (species = final label)
       -> <name>_model_labels.xyz   (species = model label)

Options:
  --model PATH     another *_bundle.pkl (default: MODEL in settings.py)
  --frames SPEC    all | last N | first N | range A B [step]  (default: TEST_FRAMES in settings.py)
  --recompute      recompute the order parameters even if the file exists
  --no-xyz         skip step 4 (the .xyz files are large)
  --step N         run only step N (1-4); earlier steps must have been run before
"""

import os
import sys
import time
import argparse
import platform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from oppipe.settings import Settings              # noqa: E402
from oppipe.opcalc import compute_ops               # noqa: E402
from oppipe import identify, structure, colour      # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectory", help="LAMMPS dump file (.lammpstrj)")
    ap.add_argument("--name", help="name of the results folder (default: file name)")
    ap.add_argument("--model", help="*_bundle.pkl to use (default: MODEL in settings.py)")
    ap.add_argument("--frames", help="frame selection (default: TEST_FRAMES in settings.py)")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--no-xyz", action="store_true")
    ap.add_argument("--step", type=int, choices=[1, 2, 3, 4], help="run only this step")
    a = ap.parse_args()

    t0 = time.time()
    s = Settings()
    traj = os.path.abspath(a.trajectory)
    if not os.path.isfile(traj):
        sys.exit(f"trajectory not found: {traj}")
    name = a.name or os.path.splitext(os.path.basename(traj))[0]
    out = os.path.join(HERE, "results", name)
    os.makedirs(out, exist_ok=True)
    model_path = os.path.abspath(a.model) if a.model else s.model
    frames = a.frames or s.test_frames
    roles = s.cluster_roles

    print(f"=== {name} ===")
    print(f"results  : {out}")
    bundle = identify.load_bundle(model_path)
    print(f"model    : {model_path}")
    print(f"           features {bundle['features']}, classes {bundle['classes']}")
    print(f"roles    : {roles}")

    def want(k):
        return a.step is None or a.step == k
    labeled = os.path.join(out, f"{name}_labeled.csv")
    final = os.path.join(out, f"{name}_final_labeled.csv")
    onset = None

    # 1. order parameters
    print("\n[1/4] order parameters")
    feats = list(bundle["features"])
    if identify.GAS_PROXY_COL not in feats:
        feats.append(identify.GAS_PROXY_COL)
    prefix = os.path.join(out, f"{name}_ops")
    ops_csv = prefix + "_avg.csv"
    reuse = False
    if os.path.isfile(ops_csv) and not a.recompute:
        import pandas as pd
        have = pd.read_csv(ops_csv, nrows=0).columns
        reuse = all(f in have for f in feats)
    if not want(1):
        print("  skipped")
    elif reuse:
        print(f"  reusing {os.path.basename(ops_csv)} (use --recompute to redo)")
    else:
        compute_ops(traj, prefix, cr_type=s.cr_type, rcut=s.rcut, ops=feats, frames=frames,
                    number_format=s.number_format, write_local=False)

    # 2. model labels
    print("\n[2/4] model labels")
    if want(2):
        labeled, onset = identify.run(ops_csv, bundle, roles, out, name, use_onset=s.gas_onset)
    else:
        print("  skipped")

    # 3. final labels
    print("\n[3/4] final labels (sheet patches, chains, connected chains)")
    if want(3):
        final = structure.run(traj, labeled, out, name, s.cr_type, s.rcut)
    else:
        print("  skipped")

    # 4. coloured trajectories
    if not a.no_xyz and want(4):
        print("\n[4/4] coloured trajectories")
        colour.write_xyz(traj, final, "final_label", os.path.join(out, f"{name}_final_labels.xyz"), s.cr_type)
        colour.write_xyz(traj, labeled, "role", os.path.join(out, f"{name}_model_labels.xyz"), s.cr_type)

    with open(os.path.join(out, "run_info.txt"), "a") as fh:
        fh.write(f"--- run {time.strftime('%Y-%m-%d %H:%M:%S')}  step {a.step or 'all'}\n")
        fh.write(f"trajectory   : {traj}\nframes       : {frames}\nmodel        : {model_path}\n"
                 f"features     : {bundle['features']}\nclasses      : {bundle['classes']}\n"
                 f"roles        : {roles}\ncutoff (A)   : {s.rcut}\ncr_type      : {s.cr_type}\n"
                 f"onset        : {onset}\npython       : {platform.python_version()}\n")
    print(f"\ndone in {time.time() - t0:.0f} s  ->  {out}")


if __name__ == "__main__":
    main()
