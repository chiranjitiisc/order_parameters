"""
steinhardt.py  --  exact Python port of the Fortran order-parameter code
=========================================================================
Ported line by line from (fixed versions):
    spherical_harmonics.f90   sp_hrmcs, plgndr_s, arth, threej, factorial, SteinhardtW
    order_parameters.f90      ComputeConnectionMatrix, ComputeOrderParameters,
                              ComputeSteinhardt_qlm, ComputeSteinhardt_q,
                              ComputeUnaveragedOrderParameters,
                              ComputeAveragedOrderParameters, ApplyPBC (fixed)
    crcrop.f90                box reading, two-pass zero-neighbour removal

Rules followed so the numbers match the Fortran to floating-point round-off:
  * every formula is evaluated in the SAME order as the Fortran expression
    (left to right, same brackets), with complex numbers kept as separate
    real and imaginary arrays so each multiply/add is the same IEEE operation;
  * every sum is accumulated SEQUENTIALLY in the same loop order
    (neighbours in increasing index order, m from -l to l, ...);
  * Fortran intrinsics are reproduced: anint (half away from zero),
    x**n for integer n (libgcc __powidf2), the analytic 3x3 inverse;
  * the same thresholds: r^2 < rcut^2, |rij| < 0.1 A rejected,
    q_l < 1e-14 guards in W and LQ.

Definitions (per Cr atom i, with neighbours j inside the cutoff):
  q_lm(i)   = (1/N_i) sum_j Y_lm(r_i - r_j)            N_i = number of neighbours
  Q_l       = sqrt(4 pi/(2l+1)) * |q_l(i)|
  W_l       = sum_{m1+m2+m3=0} (l l l; m1 m2 m3) q_lm1 q_lm2 q_lm3 / |q_l|^3
  *avg      : q_lm averaged over i and its neighbours (i included), then Q, W
  LQ_l avg  = (1/N_i) sum_j Re[ q_l(i) . q_l(j)* ] / (|q_l(i)| |q_l(j)|)
  LW_l avg  = W built from the vector lq_lm(i) = (1/N_i) sum_j q_lm(i) q_lm(j)* /(|q_l(i)||q_l(j)|)
  The Fortran "local" file has Q_l and W_l; its LQ and LW columns are 0.
"""

import numpy as np

PI = 3.141592653589793238462643383279502884197     # consts.f90
VALID_L = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16)
REF_L = (2, 3, 4, 5, 6, 8, 10, 12, 14, 16)           # crcrop.f90 (reference, 40 OPs)
OP_TYPES = ("Q", "W", "LQ", "LW")
ALL40 = [f"{t}_{l}avg" for l in REF_L for t in OP_TYPES]
Q_GUARD = 1.0e-14
SELF_REJECT = 0.1


# ----------------------------------------------------------------------------
# small exact helpers
# ----------------------------------------------------------------------------
def _anint(x):
    """Fortran ANINT: nearest integer, halfway cases away from zero."""
    r = np.round(x)                                   # exact except at .5 ties
    frac = x - np.trunc(x)
    tie = np.abs(frac) == 0.5
    if np.any(tie):
        r = np.where(tie, np.trunc(x) + np.sign(x), r)
    return r


def _powi(x, m):
    """x**m for integer m > 0, as libgcc __powidf2 (gfortran x**n, n variable)."""
    n = m
    y = x.copy() if n % 2 else np.ones_like(x)
    x = x.copy()
    n >>= 1
    while n:
        x = x * x
        if n % 2:
            y = y * x
        n >>= 1
    return y


def _factorials(nmax=50):
    """spherical_harmonics.f90 factorial(): a(1)=1, a(j+1)=j*a(j)."""
    a = [1.0]
    for j in range(1, nmax):
        a.append(float(j) * a[j - 1])
    return a


_FACT = _factorials()


def _fact(n):
    if n < 0 or n >= 50:
        raise ValueError("argument in factorial out of range")
    return _FACT[n]


def threej(j1, j2, j3, m1, m2, m3):
    """Wigner 3-j symbol, same formula and operation order as threej() in Fortran."""
    t1 = j2 - m1 - j3
    t2 = j1 + m2 - j3
    t3 = j1 + j2 - j3
    t4 = j1 - m1
    t5 = j2 + m2
    tmin = max(0, max(t1, t2))
    tmax = min(t3, min(t4, t5))
    f = _fact
    s = 0.0
    for t in range(tmin, tmax + 1):
        den = f(t) * f(t - t1) * f(t - t2) * f(t3 - t) * f(t4 - t) * f(t5 - t)
        s = s + float((-1) ** t) / den
    inner = (f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3) / f(j1 + j2 + j3 + 1)
             * f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3))
    sign = 1.0 if (j1 - j2 - m3) % 2 == 0 else -1.0
    return s * sign * np.sqrt(inner)


# W terms for each l, in the Fortran loop order (m1 outer, m2 inner)
_W_TERMS = {}


def _w_terms(l):
    if l not in _W_TERMS:
        i1, i2, i3, c = [], [], [], []
        for m1 in range(-l, l + 1):
            for m2 in range(-l, l + 1):
                m3 = -(m1 + m2)
                if abs(m3) > l:
                    continue
                i1.append(m1 + l); i2.append(m2 + l); i3.append(m3 + l)
                c.append(threej(l, l, l, m1, m2, m3))
        _W_TERMS[l] = (np.array(i1), np.array(i2), np.array(i3), np.array(c))
    return _W_TERMS[l]


def steinhardt_w(l, re, im, ql):
    """SteinhardtW(l, qlm, ql) for many atoms at once.  re, im: (n, 2l+1); ql: (n,)."""
    n = re.shape[0]
    out = np.zeros(n)
    if n == 0:
        return out
    i1, i2, i3, c = _w_terms(l)
    tr = c[None, :] * re[:, i1]                    # threej * qlm(m1)   (real * complex)
    ti = c[None, :] * im[:, i1]
    ur = tr * re[:, i2] - ti * im[:, i2]           # * qlm(m2)
    ui = tr * im[:, i2] + ti * re[:, i2]
    vr = ur * re[:, i3] - ui * im[:, i3]           # * qlm(m3)  (only the real part is used)
    wsum = np.cumsum(vr, axis=1)[:, -1]            # sequential sum, Fortran loop order
    ok = ql >= Q_GUARD
    out[ok] = wsum[ok] / (ql[ok] * ql[ok] * ql[ok])
    return out


def _abs_seq(re, im):
    """sqrt(real(dot_product(a, a))) with a sequential sum over m."""
    t = re * re + im * im
    return np.sqrt(np.cumsum(t, axis=1)[:, -1])


# ----------------------------------------------------------------------------
# spherical harmonics (sp_hrmcs + plgndr_s)
# ----------------------------------------------------------------------------
def _odd_product(m):
    """product(arth(1, 2, m)) = 1*3*5*...*(2m-1), sequential."""
    p = 1.0
    a = 1.0
    for _ in range(m):
        p = p * a
        a = a + 2.0
    return p


def plgndr(l, m, x):
    """Associated Legendre P_l^m(x), Numerical Recipes recursion as in plgndr_s."""
    pmm = np.ones_like(x)
    if m > 0:
        somx2 = np.sqrt((1.0 - x) * (1.0 + x))
        pmm = _odd_product(m) * _powi(somx2, m)
        if m % 2 == 1:
            pmm = -pmm
    if l == m:
        return pmm
    pmmp1 = x * float(2 * m + 1) * pmm
    if l == m + 1:
        return pmmp1
    pll = None
    for ll in range(m + 2, l + 1):
        pll = (x * float(2 * ll - 1) * pmmp1 - float(ll + m - 1) * pmm) / float(ll - m)
        pmm = pmmp1
        pmmp1 = pll
    return pll


_YPREF = {}


def _ypref(l, m):
    """Real prefactors of sp_hrmcs: (sqrt(fx*fy/fz), extra factor for m < 0)."""
    key = (l, m)
    if key not in _YPREF:
        fx = float(2 * l + 1) / 4.0 / PI
        fy = 1.0
        for i in range(1, l - m + 1):
            fy = fy * float(i)
        fz = 1.0
        for i in range(1, l + m + 1):
            fz = fz * float(i)
        pref = float(np.sqrt(fx * fy / fz))
        neg = None
        if m < 0:
            mc = abs(m)
            neg = (float((-1) ** mc) * fz) / fy
        _YPREF[key] = (pref, neg)
    return _YPREF[key]


def ylm_all(l, theta, phi):
    """Y_lm(theta, phi) for m = -l..l.  Returns re, im with shape (nbonds, 2l+1)."""
    z = np.cos(theta)
    nb = theta.shape[0]
    re = np.empty((nb, 2 * l + 1))
    im = np.empty((nb, 2 * l + 1))
    plg = {}
    for m in range(-l, l + 1):
        mc = abs(m)
        if mc not in plg:
            plg[mc] = plgndr(l, mc, z)
        pref, neg = _ypref(l, m)
        if m >= 0:
            a = pref * plg[mc]
        else:
            a = pref * (neg * plg[mc])
        arg = float(m) * phi
        re[:, m + l] = a * np.cos(arg)
        im[:, m + l] = a * np.sin(arg)
    return re, im


# ----------------------------------------------------------------------------
# box and periodic boundaries
# ----------------------------------------------------------------------------
def lattice_from_bounds(header, bounds):
    """crcrop.f90 box reading.  Returns LatVecs (rows = a, b, c) and RLatVecs."""
    is_tric = "xy" in header
    if is_tric:
        (xlo_b, xhi_b, xy), (ylo_b, yhi_b, xz), (zlo_b, zhi_b, yz) = bounds
        xlo = xlo_b - min(0.0, xy, xz, xy + xz)
        xhi = xhi_b - max(0.0, xy, xz, xy + xz)
        ylo = ylo_b - min(0.0, yz)
        yhi = yhi_b - max(0.0, yz)
        zlo, zhi = zlo_b, zhi_b
        lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
        L = np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]])
    else:
        (xlo, xhi), (ylo, yhi), (zlo, zhi) = [b[:2] for b in bounds]
        lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
        L = np.array([[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz]])
    return L, invert3x3(L), is_tric


def invert3x3(a):
    """Invert3x3Matrix from crcrop.f90 (analytic adjugate / determinant)."""
    b = np.empty((3, 3))
    b[0, 0] = a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1]
    b[1, 0] = a[1, 2] * a[2, 0] - a[1, 0] * a[2, 2]
    b[2, 0] = a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]
    b[0, 1] = a[2, 1] * a[0, 2] - a[2, 2] * a[0, 1]
    b[1, 1] = a[2, 2] * a[0, 0] - a[2, 0] * a[0, 2]
    b[2, 1] = a[2, 0] * a[0, 1] - a[2, 1] * a[0, 0]
    b[0, 2] = a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]
    b[1, 2] = a[0, 2] * a[1, 0] - a[0, 0] * a[1, 2]
    b[2, 2] = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    d = a[0, 0] * b[0, 0] + a[0, 1] * b[1, 0] + a[0, 2] * b[2, 0]
    if abs(d) < 1.0e-20:
        raise ValueError("singular LatVecs matrix")
    return b / d


def apply_pbc(vx, vy, vz, L, R):
    """Fixed ApplyPBC: s = vec . RLatVecs ; s -= anint(s) ; vec = s . LatVecs.
    NOTE (same as Fortran): applied on all three axes, also a non-periodic one."""
    sx = vx * R[0, 0] + vy * R[1, 0] + vz * R[2, 0]
    sy = vx * R[0, 1] + vy * R[1, 1] + vz * R[2, 1]
    sz = vx * R[0, 2] + vy * R[1, 2] + vz * R[2, 2]
    sx = sx - _anint(sx); sy = sy - _anint(sy); sz = sz - _anint(sz)
    ox = sx * L[0, 0] + sy * L[1, 0] + sz * L[2, 0]
    oy = sx * L[0, 1] + sy * L[1, 1] + sz * L[2, 1]
    oz = sx * L[0, 2] + sy * L[1, 2] + sz * L[2, 2]
    return ox, oy, oz


def pair_vectors(r, L, R, block=512):
    """r_i - r_j with PBC for all ordered pairs; returns vx, vy, vz, rsq (n, n)."""
    n = r.shape[0]
    vx = np.empty((n, n)); vy = np.empty((n, n)); vz = np.empty((n, n))
    for a in range(0, n, block):
        b = min(n, a + block)
        dx = r[a:b, 0][:, None] - r[None, :, 0]
        dy = r[a:b, 1][:, None] - r[None, :, 1]
        dz = r[a:b, 2][:, None] - r[None, :, 2]
        vx[a:b], vy[a:b], vz[a:b] = apply_pbc(dx, dy, dz, L, R)
    rsq = vx * vx + vy * vy + vz * vz
    return vx, vy, vz, rsq


# ----------------------------------------------------------------------------
# one frame
# ----------------------------------------------------------------------------
def parse_op_names(names):
    """'Q_4avg' / 'Q_4' -> ('Q', 4).  Same rules as the selected-OP crcrop.f90."""
    out = []
    for name in names:
        tok = name.strip()
        if tok.endswith("avg"):
            tok = tok[:-3]
        if "_" not in tok:
            raise ValueError(f"OP name has no underscore: {name}")
        typ, l = tok.split("_", 1)
        l = int(l)
        if typ not in OP_TYPES:
            raise ValueError(f"unknown OP type in: {name}")
        if l not in VALID_L:
            raise ValueError(f"unsupported l-value in: {name}")
        out.append((typ, l))
    return out


def compute_frame(r, L, R, rcut, ops):
    """
    Order parameters for the Cr atoms of one frame.
      r    : (n, 3) Cr positions in file order
      L, R : LatVecs and RLatVecs
      rcut : Cr-Cr cutoff (Angstrom)
      ops  : list of (type, l) pairs, e.g. [('Q', 2), ('LW', 2)]
    Returns (orig_idx, local, avg): orig_idx = 1-based Cr index of the active
    atoms; local/avg = (n_active, len(ops)) arrays (the Fortran %local / %avg).
    """
    n = r.shape[0]
    rcutsq = rcut ** 2
    nops = len(ops)
    if n == 0:
        return np.zeros(0, int), np.zeros((0, nops)), np.zeros((0, nops))

    # ---- pass 1: full connection matrix, keep atoms with >= 1 neighbour ----
    vx, vy, vz, rsq = pair_vectors(r, L, R)
    conn = rsq < rcutsq
    np.fill_diagonal(conn, True)
    active = conn.sum(axis=1) > 1
    idx = np.flatnonzero(active)
    na = len(idx)
    if na == 0:
        return idx + 1, np.zeros((0, nops)), np.zeros((0, nops))

    # ---- pass 2: active subset (same coordinates -> same vectors) ----
    conn = conn[np.ix_(idx, idx)]
    vx = vx[np.ix_(idx, idx)]; vy = vy[np.ix_(idx, idx)]; vz = vz[np.ix_(idx, idx)]
    rsq = rsq[np.ix_(idx, idx)]
    rij_m = np.sqrt(rsq)
    bond = conn & ~(rij_m < SELF_REJECT)            # ComputeOrderParameters loop body
    N = bond.sum(axis=1)

    # neighbour tables in increasing index order (Fortran loop order)
    def table(mask):
        deg = mask.sum(axis=1)
        k = int(deg.max()) if len(deg) else 0
        tab = np.zeros((na, max(k, 1)), int)
        valid = np.zeros((na, max(k, 1)), bool)
        rows, cols = np.nonzero(mask)               # row-major -> cols ascending per row
        pos = np.zeros(na, int)
        for a_, b_ in zip(rows, cols):
            tab[a_, pos[a_]] = b_
            valid[a_, pos[a_]] = True
            pos[a_] += 1
        return tab, valid

    btab, bval = table(bond)                        # bonds used for q_lm
    ctab, cval = table(conn)                        # connection incl. self (averaging)
    nn = conn.sum(axis=1) - 1                       # NumberOfNeighbors

    # bond angles for every (center, k-th bond)
    ai, ki = np.nonzero(bval)
    bj = btab[ai, ki]
    bx, by, bz = vx[ai, bj], vy[ai, bj], vz[ai, bj]
    theta = np.arctan2(np.sqrt(bx * bx + by * by), bz)
    phi = np.arctan2(by, bx)

    ls = sorted({l for _, l in ops})
    q_re, q_im, q_l = {}, {}, {}
    qa_re, qa_im, qa_l = {}, {}, {}
    lq_re, lq_im, lq_l = {}, {}, {}
    for l in ls:
        yre, yim = ylm_all(l, theta, phi)
        nm = 2 * l + 1
        Yre = np.zeros((na, bval.shape[1], nm)); Yim = np.zeros_like(Yre)
        Yre[ai, ki] = yre; Yim[ai, ki] = yim
        # q_lm accumulation: sequential over neighbours
        re = np.zeros((na, nm)); im = np.zeros((na, nm))
        for k in range(bval.shape[1]):
            m_ = bval[:, k]
            re[m_] = re[m_] + Yre[m_, k]
            im[m_] = im[m_] + Yim[m_, k]
        # ComputeSteinhardt_q
        ql = np.zeros(na)
        has = N > 0
        Nf = N[has].astype(float)[:, None]
        re[has] = re[has] / Nf
        im[has] = im[has] / Nf
        ql[has] = _abs_seq(re[has], im[has])
        q_re[l], q_im[l], q_l[l] = re, im, ql

        # ComputeAveragedOrderParameters
        ar = np.zeros((na, nm)); aim = np.zeros((na, nm))
        lr = np.zeros((na, nm)); lim = np.zeros((na, nm))
        for k in range(cval.shape[1]):
            m_ = cval[:, k]
            j = ctab[m_, k]
            a_rows = np.flatnonzero(m_)
            ar[a_rows] = ar[a_rows] + re[j]
            aim[a_rows] = aim[a_rows] + im[j]
            # LQ term, skipped for the atom itself and for q_l < 1e-14
            use = (j != a_rows) & ~(ql[a_rows] < Q_GUARD) & ~(ql[j] < Q_GUARD)
            if np.any(use):
                ia = a_rows[use]; jb = j[use]
                br, bi = re[jb], -im[jb]                       # conjg(q(mol2))
                pr = re[ia] * br - im[ia] * bi                 # q(mol1) * conjg(q(mol2))
                pi_ = re[ia] * bi + im[ia] * br
                den = (ql[ia] * ql[jb])[:, None]
                lr[ia] = lr[ia] + pr / den
                lim[ia] = lim[ia] + pi_ / den
        d1 = (nn + 1).astype(float)[:, None]
        ar = ar / d1; aim = aim / d1
        qa = _abs_seq(ar, aim)
        lql = np.zeros(na)
        ok = nn > 0
        dn = nn[ok].astype(float)[:, None]
        lr[ok] = lr[ok] / dn; lim[ok] = lim[ok] / dn
        lql[ok] = _abs_seq(lr[ok], lim[ok])
        qa_re[l], qa_im[l], qa_l[l] = ar, aim, qa
        lq_re[l], lq_im[l], lq_l[l] = lr, lim, lql

    local = np.zeros((na, nops))
    avg = np.zeros((na, nops))
    for c, (typ, l) in enumerate(ops):
        norm = np.sqrt(4.0 * PI / float(2 * l + 1))
        if typ == "Q":
            local[:, c] = norm * q_l[l]
            avg[:, c] = norm * qa_l[l]
        elif typ == "W":
            local[:, c] = steinhardt_w(l, q_re[l], q_im[l], q_l[l])
            avg[:, c] = steinhardt_w(l, qa_re[l], qa_im[l], qa_l[l])
        elif typ == "LQ":
            avg[:, c] = np.cumsum(lq_re[l], axis=1)[:, -1]
        elif typ == "LW":
            avg[:, c] = steinhardt_w(l, lq_re[l], lq_im[l], lq_l[l])
    return idx + 1, local, avg
