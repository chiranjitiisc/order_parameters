"""
colour.py  --  write an extended-XYZ trajectory coloured by label  (was color_trajectory.py)
===========================================================================================
Every Cr atom gets its label as its 'species'; every other atom is 'Cl'.
Cr atoms with no label (no Cr neighbour, or before nucleation) are 'gas'.
Open the .xyz in OVITO, set a colour per particle type, hide 'Cl'.
"""

import numpy as np
import pandas as pd

from .lammps import read_frames
from .steinhardt import lattice_from_bounds
from .progress import bar
import os

OTHER = "Cl"
GAS = "gas"


def write_xyz(traj, labels_csv, column, out_path, cr_type, rename=None):
    """labels_csv has timestep, cr_index and <column>; one .xyz frame per labelled frame."""
    rename = rename or {}
    lab = pd.read_csv(labels_csv, usecols=["timestep", "frame", "cr_index", column])
    lab[column] = lab[column].astype(str).map(lambda v: rename.get(v, v))
    lab.loc[lab[column].isin(["unstructured", "isolated", "nan"]), column] = GAS
    bad = [v for v in lab[column].unique() if not v or any(ch.isspace() for ch in v)]
    if bad:
        raise ValueError(f"labels must not contain spaces: {bad}")
    table = {ts: (g["cr_index"].to_numpy(), g[column].to_numpy())
             for ts, g in lab.groupby("timestep")}
    wanted = set(lab["frame"].unique())

    tally, n_frames = {}, 0
    pbar = bar(total=len(wanted), desc=f"  {os.path.basename(out_path)}", unit="frame")
    with open(out_path, "w") as out:
        for fr in read_frames(traj, wanted):
            pbar.update(1)
            if fr.timestep not in table:
                continue
            types = fr.column("type").astype(int)
            pos = fr.positions()
            species = np.full(len(types), OTHER, dtype=object)
            is_cr = types == cr_type
            cr_sp = np.full(int(is_cr.sum()), GAS, dtype=object)
            idx, val = table[fr.timestep]
            ok = idx <= len(cr_sp)
            cr_sp[idx[ok] - 1] = val[ok]
            species[is_cr] = cr_sp
            for s in species:
                tally[s] = tally.get(s, 0) + 1
            L, _, _ = lattice_from_bounds(fr.box_header, fr.bounds)
            origin = fr.box_origin()
            pbc = " ".join("T" if p else "F" for p in fr.periodic())
            out.write(f"{len(types)}\n")
            out.write('Lattice="' + " ".join(f"{v:.6f}" for v in L.ravel()) + '" '
                      'Origin="' + " ".join(f"{v:.6f}" for v in origin) + '" '
                      f'pbc="{pbc}" Properties=species:S:1:pos:R:3 '
                      f"Time={fr.timestep} frame={fr.number}\n")
            out.write("\n".join(f"{s} {x:.5f} {y:.5f} {z:.5f}"
                                for s, (x, y, z) in zip(species, pos)))
            out.write("\n")
            n_frames += 1
    pbar.close()
    cr_total = sum(v for k, v in tally.items() if k != OTHER)
    share = {k: round(100 * v / cr_total, 2) for k, v in sorted(tally.items()) if k != OTHER}
    print(f"  wrote {os.path.basename(out_path)}: {n_frames} frames;  Cr %: {share}")
    return out_path
