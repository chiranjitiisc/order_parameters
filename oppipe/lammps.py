"""
lammps.py  --  read LAMMPS text dump files (.lammpstrj) one frame at a time
==========================================================================
Works for orthogonal and triclinic boxes, any column order, and a number of
atoms that may change from frame to frame.  Only one frame is in memory.
"""

import numpy as np


def count_frames(path, chunk=1 << 26):
    """Number of frames (counts 'ITEM: TIMESTEP' lines)."""
    key = b"ITEM: TIMESTEP"
    n, prev = 0, b""
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                return n
            data = prev + buf
            n += data.count(key)
            prev = data[-(len(key) - 1):]      # shorter than the key: never counted twice


def select_frames(spec, n_total):
    """
    Frame selection (1-based dump frame numbers).
      "all"              every frame
      "last N"           the last N frames   (Fortran: NumberOfConfigurations = N)
      "first N"          the first N frames
      "range A B [S]"    frames A..B (inclusive), every S-th
    """
    s = str(spec).strip().lower().split()
    if not s or s[0] == "all":
        return range(1, n_total + 1)
    if s[0] == "last":
        k = int(s[1])
        if k > n_total:
            raise ValueError(f"asked for the last {k} frames but the file has {n_total}")
        return range(n_total - k + 1, n_total + 1)
    if s[0] == "first":
        k = int(s[1])
        return range(1, min(k, n_total) + 1)
    if s[0] == "range":
        a, b = int(s[1]), int(s[2])
        st = int(s[3]) if len(s) > 3 else 1
        return range(a, min(b, n_total) + 1, st)
    raise ValueError(f"unknown frame selection: {spec!r}")


class Frame:
    __slots__ = ("number", "timestep", "box_header", "bounds", "columns", "data")

    def column(self, name):
        return self.data[:, self.columns.index(name)]

    def positions(self):
        """Cartesian positions (n, 3).  Prefers xu yu zu, then x y z, then scaled."""
        c = self.columns
        for trio in (("xu", "yu", "zu"), ("x", "y", "z")):
            if all(t in c for t in trio):
                return self.data[:, [c.index(t) for t in trio]]
        for trio in (("xsu", "ysu", "zsu"), ("xs", "ys", "zs")):
            if all(t in c for t in trio):
                from .steinhardt import lattice_from_bounds
                L, _, _ = lattice_from_bounds(self.box_header, self.bounds)
                lo = self.box_origin()
                return lo + self.data[:, [c.index(t) for t in trio]] @ L
        raise ValueError(f"no position columns in dump header: {c}")

    def box_origin(self):
        b = self.bounds
        if "xy" in self.box_header:
            (xlb, _, xy), (ylb, _, xz), (zlo, _, yz) = b
            return np.array([xlb - min(0.0, xy, xz, xy + xz), ylb - min(0.0, yz), zlo])
        return np.array([b[0][0], b[1][0], b[2][0]])

    def periodic(self):
        """Periodic flags from the BOX BOUNDS line (pp pp ff -> True True False)."""
        f = [t for t in self.box_header.split()[3:] if t not in ("xy", "xz", "yz")]
        return [t.startswith("p") for t in f[:3]] if len(f) >= 3 else [True, True, True]


def read_frames(path, wanted=None):
    """
    Yield Frame objects.  'wanted' = iterable of 1-based frame numbers to keep
    (others are skipped quickly); None = all frames.
    """
    wanted = None if wanted is None else set(wanted)
    last = max(wanted) if wanted else None
    with open(path, "rb") as fh:
        number = 0
        while True:
            line = fh.readline()
            if not line:
                return
            if not line.startswith(b"ITEM: TIMESTEP"):
                continue
            number += 1
            timestep = int(fh.readline())
            item = fh.readline()
            if not item.startswith(b"ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"frame {number}: expected 'ITEM: NUMBER OF ATOMS'")
            n = int(fh.readline())
            box_header = fh.readline().decode().strip()
            if not box_header.startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"frame {number}: expected 'ITEM: BOX BOUNDS'")
            bounds = [[float(x) for x in fh.readline().split()] for _ in range(3)]
            atoms_header = fh.readline().decode().split()
            if atoms_header[:2] != ["ITEM:", "ATOMS"]:
                raise ValueError(f"frame {number}: expected 'ITEM: ATOMS'")
            cols = atoms_header[2:]
            keep = wanted is None or number in wanted
            if not keep:
                for _ in range(n):
                    fh.readline()
                if last is not None and number >= last:
                    return
                continue
            block = b"".join(fh.readline() for _ in range(n))
            data = np.array(block.split(), dtype=float).reshape(n, len(cols))
            fr = Frame()
            fr.number, fr.timestep, fr.box_header = number, timestep, box_header
            fr.bounds, fr.columns, fr.data = bounds, cols, data
            yield fr
            if last is not None and number >= last:
                return
