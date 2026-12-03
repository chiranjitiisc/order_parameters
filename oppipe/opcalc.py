"""
opcalc.py  --  order parameters for a whole trajectory  (replaces crcrop.f90)
============================================================================
Writes two CSV files, like crcrop.f90:
    <prefix>_avg.csv     timestep, frame, cr_index, Q_2avg, ...   (Fortran %avg)
    <prefix>_local.csv   timestep, frame, cr_index, Q_2, ...      (Fortran %local)
  frame    = 1-based frame number in the dump file
  cr_index = 1-based index of the Cr atom among all Cr atoms (file order)
Cr atoms with no Cr neighbour inside the cutoff are left out (two-pass
zero-neighbour removal, as in crcrop.f90).

Number format: "fortran" writes 5 significant digits (same as es15.4 in
crcrop.f90); "full" writes all 17 digits.
"""

import os
import time
import numpy as np
import pandas as pd

from .lammps import count_frames, select_frames, read_frames
from .steinhardt import lattice_from_bounds, compute_frame, parse_op_names, ALL40
from .progress import bar, note

FORMATS = {"fortran": "%.4E", "full": "%.17g"}


def op_list(spec):
    """'all' -> the 40 reference OPs; otherwise a list/comma string of names."""
    if isinstance(spec, str):
        if spec.strip().lower() in ("all", "all40", "reference"):
            return list(ALL40)
        spec = [s for s in spec.replace(",", " ").split() if s]
    names = []
    for s in spec:
        names.append(s if s.endswith("avg") else s + "avg")
    return names


def compute_ops(traj, out_prefix, cr_type=2, rcut=4.2, ops="all", frames="all",
                number_format="fortran", write_local=True, verbose=True):
    """Compute the order parameters and write <out_prefix>_avg.csv (+ _local.csv)."""
    t0 = time.time()
    names = op_list(ops)
    parsed = parse_op_names(names)
    local_names = [n[:-3] for n in names]
    fmt = FORMATS.get(number_format, number_format)

    n_total = count_frames(traj)
    sel = select_frames(frames, n_total)
    if len(sel) == 0:
        raise ValueError("no frames selected")
    if verbose:
        print(f"  trajectory : {traj}")
        print(f"  frames     : {len(sel)} of {n_total} ({frames})")
        print(f"  Cr type    : {cr_type}    cutoff : {rcut} A")
        print(f"  OPs        : {len(names)}  ({', '.join(names[:6])}{' ...' if len(names) > 6 else ''})")

    rows_avg, rows_loc = [], []
    first_box = None
    warned_ff = False
    n_done = 0
    pbar = bar(total=len(sel), desc=f"  {os.path.basename(out_prefix)} OPs", unit="frame",
               disable=not verbose)
    for fr in read_frames(traj, sel):
        types = fr.column("type").astype(int)
        r = fr.positions()[types == cr_type]
        L, R, tric = lattice_from_bounds(fr.box_header, fr.bounds)
        if first_box is None:
            first_box = "TRICLINIC" if tric else "ORTHOGONAL"
            if verbose:
                note(f"  box        : {first_box}   Cr atoms/frame : {len(r)}")
            if len(r) == 0:
                raise ValueError(f"no atoms of type {cr_type} in the first frame; check cr_type")
        if not warned_ff:
            per = fr.periodic()
            if len(r) and not all(per):
                frac = r @ R                       # fractional coordinates (row convention)
                span = frac.max(axis=0) - frac.min(axis=0)
                for ax_ in range(3):
                    if not per[ax_] and span[ax_] > 0.5:
                        note(f"  WARNING: frame {fr.number}: the Cr atoms span {span[ax_]:.2f} of the box "
                              f"along the non-periodic axis {'abc'[ax_]}.  Like crcrop.f90, this code "
                              f"wraps ALL axes, so neighbours across that axis would be wrong.  "
                              f"Make the box taller along that axis.")
                        warned_ff = True
        idx, loc, avg = compute_frame(r, L, R, rcut, parsed)
        if len(idx):
            meta = np.column_stack([np.full(len(idx), fr.timestep), np.full(len(idx), fr.number), idx])
            rows_avg.append((meta, avg))
            if write_local:
                rows_loc.append((meta, loc))
        n_done += 1
        pbar.update(1)
    pbar.close()

    def write(rows, cols, path):
        if rows:
            meta = np.vstack([m for m, _ in rows]).astype(np.int64)
            vals = np.vstack([v for _, v in rows])
        else:
            meta = np.zeros((0, 3), np.int64)
            vals = np.zeros((0, len(cols)))
        df = pd.DataFrame(vals, columns=cols)
        df.insert(0, "cr_index", meta[:, 2])
        df.insert(0, "frame", meta[:, 1])
        df.insert(0, "timestep", meta[:, 0])
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        df.to_csv(path, index=False, float_format=fmt)
        return len(df)

    n = write(rows_avg, names, out_prefix + "_avg.csv")
    if write_local:
        write(rows_loc, local_names, out_prefix + "_local.csv")
    if verbose:
        print(f"  wrote {os.path.basename(out_prefix)}_avg.csv ({n:,} rows)"
              f"{' and _local.csv' if write_local else ''}  in {time.time() - t0:.1f} s")
    return out_prefix + "_avg.csv"
