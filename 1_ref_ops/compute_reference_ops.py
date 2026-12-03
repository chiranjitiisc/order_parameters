#!/usr/bin/env python3
"""
SECTION 1  --  order parameters of the reference simulations
============================================================
Replaces: crcrop.f90 (one copy per phase) + combine.py

For every phase in REFERENCES in ../settings.py:
  * computes the 40 Steinhardt order parameters (Q, W, LQ, LW for
    l = 2, 3, 4, 5, 6, 8, 10, 12, 14, 16) of every Cr atom
    -> output/<name>_avg.csv  and  output/<name>_local.csv
Then stacks all <name>_avg.csv files
    -> output/combined.csv   (40 OP columns + 'Class'), the input of section 2.

Usage (from anywhere):
    python compute_reference_ops.py              # all phases, then combine
    python compute_reference_ops.py --only sheet # one phase, then combine
    python compute_reference_ops.py --combine    # only re-combine existing files
"""

import os
import sys
import argparse
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from oppipe.settings import Settings              # noqa: E402
from oppipe.opcalc import compute_ops             # noqa: E402
from oppipe.steinhardt import ALL40               # noqa: E402

OUT = os.path.join(HERE, "output")


def combine(refs):
    parts = []
    for name, _, _ in refs:
        p = os.path.join(OUT, f"{name}_avg.csv")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{p} is missing; compute it first")
        df = pd.read_csv(p, float_precision="round_trip")   # exact values, no parser rounding
        missing = [c for c in ALL40 if c not in df.columns]
        if missing:
            raise ValueError(f"{p} lacks columns {missing}")
        df = df[ALL40].copy()
        if df.isna().any().any():
            raise ValueError(f"{p} contains NaN values")
        df["Class"] = name
        parts.append(df)
    combined = pd.concat(parts, ignore_index=True)
    path = os.path.join(OUT, "combined.csv")
    combined.to_csv(path, index=False)
    print("\ncombined.csv:")
    for name, n in combined["Class"].value_counts(sort=False).items():
        print(f"  {name:<20s} rows : {n}")
    print(f"  {'Total':<20s} rows : {len(combined)}")
    print(f"  -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", help="phase name(s) to (re)compute")
    ap.add_argument("--combine", action="store_true", help="only combine existing files")
    args = ap.parse_args()

    s = Settings()
    refs = s.references()
    names = [n for n, _, _ in refs]
    if args.only:
        bad = set(args.only) - set(names)
        if bad:
            sys.exit(f"unknown phase(s) {sorted(bad)}; settings.py has {names}")
    os.makedirs(OUT, exist_ok=True)

    print(f"settings : {s.path}")
    print(f"cutoff   : {s.rcut} A    Cr type : {s.cr_type}    number format : {s.number_format}")
    if not args.combine:
        for name, traj, frames in refs:
            if args.only and name not in args.only:
                continue
            print(f"\n=== {name} ===")
            if not os.path.isfile(traj):
                sys.exit(f"trajectory not found: {traj}")
            compute_ops(traj, os.path.join(OUT, name), cr_type=s.cr_type, rcut=s.rcut,
                        ops="all", frames=frames, number_format=s.number_format)
        # record the settings used, next to the results
        with open(os.path.join(OUT, "settings_used.txt"), "w") as fh:
            fh.write(f"rcut = {s.rcut}\ncr_type = {s.cr_type}\nnumber_format = {s.number_format}\n")
            for name, traj, frames in refs:
                fh.write(f"{name}: {traj} | frames = {frames}\n")
    combine(refs)


if __name__ == "__main__":
    main()
