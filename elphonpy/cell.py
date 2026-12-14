"""
Quantum ESPRESSO Bravais lattices (ibrav / celldm) and the basis they imply.

With ibrav != 0, pw.x does not read the cell vectors: it builds them from ibrav and celldm(1..6)
(Modules/latgen.f90), in a fixed basis and orientation. Everything given in crystal coordinates
(ATOMIC_POSITIONS crystal, K_POINTS crystal, k/q grids, matdyn q-points, Wannier k-paths) is then
read in *that* basis, which need not be the basis of the structure you started from.

This module

* builds QE's lattice vectors from ibrav/celldm exactly as latgen.f90 does   -> latgen()
* finds the ibrav/celldm that describe a structure's own lattice (the cell is kept: the number of
  atoms never changes) and the integer matrix M that turns the structure's basis into QE's
  (QE vectors = M @ structure vectors, up to a rotation)                       -> qe_cell()
* converts crystal coordinates and Monkhorst-Pack grids to QE's basis          -> QECell methods

Units: structures in angstrom, celldm(1) in bohr (QE's constant, below).
"""
from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np
from pymatgen.core import Lattice, Structure

BOHR_TO_ANGSTROM = 0.529177210903  # QE Modules/constants.f90: BOHR_RADIUS_SI (CODATA 2018)

_SR2 = 1.414213562373  # latgen.f90 uses these truncated constants
_SR3 = 1.732050807569

IBRAVS = (1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)

# Lattice families, highest symmetry first (holohedry orders 48, 24, 16, 12, 8, 4, 2).
# Within a family the order breaks the ties left by the orientation and basis rules of _Fits.best.
FAMILIES = (
    ('cubic', (1, 2, 3, -3)),
    ('hexagonal', (4,)),
    ('tetragonal', (6, 7)),
    ('rhombohedral', (5, -5)),
    ('orthorhombic', (8, 9, -9, 91, 10, 11)),
    ('monoclinic', (12, -12, 13, -13)),
    ('triclinic', (14,)),
)
FAMILY_OF = {ibrav: name for name, members in FAMILIES for ibrav in members}

# celldm entries each ibrav uses (QE ignores the rest)
CELLDM_USED = {1: (1,), 2: (1,), 3: (1,), -3: (1,), 4: (1, 3), 5: (1, 4), -5: (1, 4),
               6: (1, 3), 7: (1, 3), 8: (1, 2, 3), 9: (1, 2, 3), -9: (1, 2, 3), 91: (1, 2, 3),
               10: (1, 2, 3), 11: (1, 2, 3), 12: (1, 2, 3, 4), -12: (1, 2, 3, 5),
               13: (1, 2, 3, 4), -13: (1, 2, 3, 5), 14: (1, 2, 3, 4, 5, 6)}

# Default tolerances, as the largest deviation of the metric tensor (G_ij = a_i . a_j) in units
# of s^2, where s^3 is the cell volume: about 2x the relative error of a lattice vector of length s,
# or the angle error in radians between two such vectors. Using one scale for the whole lattice
# (not each candidate vector's own length) keeps long, skewed bases from "nearly" fitting.
EXACT_TOL = 1e-4   # counts as exactly this lattice (~5e-5 relative length, ~0.006 deg: CIF rounding)
NEAR_TOL = 5e-3    # "close to" this lattice (~0.25 % length, ~0.3 deg): an error unless exact
ROTATION_TOL = 1e-3  # largest |R - I| entry for "QE keeps the structure's orientation" (~0.06 deg)


# --------------------------------------------------------------------------------------------
# latgen
# --------------------------------------------------------------------------------------------
def _celldm_array(celldm):
    """celldm as a length-6 float array from a list/tuple/array or a dict with 'celldm(i)' keys."""
    if isinstance(celldm, dict):
        out = np.zeros(6)
        for i in range(1, 7):
            out[i - 1] = float(celldm.get(f'celldm({i})', 0.0))
        return out
    out = np.zeros(6)
    vals = np.asarray(celldm, dtype=float).ravel()
    out[:len(vals)] = vals
    return out


def _latgen_array(ibrav, cd):
    """
    Vectorised port of latgen_lib for ibrav != 0. cd: (K, 6) celldm. Returns (K, 3, 3) lattice
    vectors as rows, in the units of celldm(1). Entries whose celldm QE would reject are NaN.
    """
    cd = np.asarray(cd, dtype=float)
    K = cd.shape[0]
    a = np.zeros((K, 3, 3))
    c1, c2, c3, c4, c5, c6 = (cd[:, i] for i in range(6))
    bad = c1 <= 0
    with np.errstate(invalid='ignore', divide='ignore'):
        if ibrav == 1:
            a[:, 0, 0] = c1; a[:, 1, 1] = c1; a[:, 2, 2] = c1
        elif ibrav == 2:
            t = c1 / 2
            a[:, 0, 0] = -t; a[:, 0, 2] = t
            a[:, 1, 1] = t; a[:, 1, 2] = t
            a[:, 2, 0] = -t; a[:, 2, 1] = t
        elif abs(ibrav) == 3:
            t = c1 / 2
            a[:, :, :] = t[:, None, None]
            if ibrav < 0:
                a[:, 0, 0] *= -1; a[:, 1, 1] *= -1; a[:, 2, 2] *= -1
            else:
                a[:, 1, 0] *= -1; a[:, 2, 0] *= -1; a[:, 2, 1] *= -1
        elif ibrav == 4:
            bad |= c3 <= 0
            a[:, 0, 0] = c1
            a[:, 1, 0] = -c1 / 2; a[:, 1, 1] = c1 * _SR3 / 2
            a[:, 2, 2] = c1 * c3
        elif abs(ibrav) == 5:
            bad |= (c4 <= -0.5) | (c4 >= 1.0)
            t1 = np.sqrt(1 + 2 * c4)
            t2 = np.sqrt(1 - c4)
            if ibrav == 5:
                a[:, 1, 1] = _SR2 * c1 * t2 / _SR3
                a[:, 1, 2] = c1 * t1 / _SR3
                a[:, 0, 0] = c1 * t2 / _SR2
                a[:, 0, 1] = -a[:, 0, 0] / _SR3
                a[:, 0, 2] = a[:, 1, 2]
                a[:, 2, 0] = -a[:, 0, 0]
                a[:, 2, 1] = a[:, 0, 1]
                a[:, 2, 2] = a[:, 1, 2]
            else:
                u = c1 * (t1 - 2 * t2) / 3
                v = c1 * (t1 + t2) / 3
                a[:, 0] = np.stack([u, v, v], axis=1)
                a[:, 1] = np.stack([v, u, v], axis=1)
                a[:, 2] = np.stack([v, v, u], axis=1)
        elif ibrav == 6:
            bad |= c3 <= 0
            a[:, 0, 0] = c1; a[:, 1, 1] = c1; a[:, 2, 2] = c1 * c3
        elif ibrav == 7:
            bad |= c3 <= 0
            h = c1 / 2
            a[:, 1] = np.stack([h, h, c3 * c1 / 2], axis=1)
            a[:, 0] = np.stack([h, -h, c3 * c1 / 2], axis=1)
            a[:, 2] = np.stack([-h, -h, c3 * c1 / 2], axis=1)
        elif ibrav == 8:
            bad |= (c2 <= 0) | (c3 <= 0)
            a[:, 0, 0] = c1; a[:, 1, 1] = c1 * c2; a[:, 2, 2] = c1 * c3
        elif abs(ibrav) == 9:
            bad |= (c2 <= 0) | (c3 <= 0)
            h = 0.5 * c1
            if ibrav == 9:
                a[:, 0, 0] = h; a[:, 0, 1] = h * c2
                a[:, 1, 0] = -h; a[:, 1, 1] = h * c2
            else:
                a[:, 0, 0] = h; a[:, 0, 1] = -h * c2
                a[:, 1, 0] = h; a[:, 1, 1] = h * c2
            a[:, 2, 2] = c1 * c3
        elif ibrav == 91:
            bad |= (c2 <= 0) | (c3 <= 0)
            a[:, 0, 0] = c1
            a[:, 1, 1] = c1 * c2 * 0.5; a[:, 1, 2] = -c1 * c3 * 0.5
            a[:, 2, 1] = c1 * c2 * 0.5; a[:, 2, 2] = c1 * c3 * 0.5
        elif ibrav == 10:
            bad |= (c2 <= 0) | (c3 <= 0)
            h = 0.5 * c1
            a[:, 1, 0] = h; a[:, 1, 1] = h * c2
            a[:, 0, 0] = h; a[:, 0, 2] = h * c3
            a[:, 2, 1] = h * c2; a[:, 2, 2] = h * c3
        elif ibrav == 11:
            bad |= (c2 <= 0) | (c3 <= 0)
            h = 0.5 * c1
            a[:, 0] = np.stack([h, h * c2, h * c3], axis=1)
            a[:, 1] = np.stack([-h, h * c2, h * c3], axis=1)
            a[:, 2] = np.stack([-h, -h * c2, h * c3], axis=1)
        elif ibrav == 12:
            bad |= (c2 <= 0) | (c3 <= 0) | (np.abs(c4) >= 1)
            sen = np.sqrt(1 - c4 ** 2)
            a[:, 0, 0] = c1
            a[:, 1, 0] = c1 * c2 * c4; a[:, 1, 1] = c1 * c2 * sen
            a[:, 2, 2] = c1 * c3
        elif ibrav == -12:
            bad |= (c2 <= 0) | (c3 <= 0) | (np.abs(c5) >= 1)
            sen = np.sqrt(1 - c5 ** 2)
            a[:, 0, 0] = c1
            a[:, 1, 1] = c1 * c2
            a[:, 2, 0] = c1 * c3 * c5; a[:, 2, 2] = c1 * c3 * sen
        elif ibrav == 13:
            bad |= (c2 <= 0) | (c3 <= 0) | (np.abs(c4) >= 1)
            sen = np.sqrt(1 - c4 ** 2)
            a[:, 0, 0] = 0.5 * c1; a[:, 0, 2] = -0.5 * c1 * c3
            a[:, 1, 0] = c1 * c2 * c4; a[:, 1, 1] = c1 * c2 * sen
            a[:, 2, 0] = 0.5 * c1; a[:, 2, 2] = 0.5 * c1 * c3
        elif ibrav == -13:
            bad |= (c2 <= 0) | (c3 <= 0) | (np.abs(c5) >= 1)
            sen = np.sqrt(1 - c5 ** 2)
            a[:, 0, 0] = 0.5 * c1; a[:, 0, 1] = 0.5 * c1 * c2
            a[:, 1, 0] = -0.5 * c1; a[:, 1, 1] = 0.5 * c1 * c2
            a[:, 2, 0] = c1 * c3 * c5; a[:, 2, 2] = c1 * c3 * sen
        elif ibrav == 14:
            bad |= (c2 <= 0) | (c3 <= 0) | (np.abs(c4) >= 1) | (np.abs(c5) >= 1) | (np.abs(c6) >= 1)
            singam = np.sqrt(1 - c6 ** 2)
            term = 1 + 2 * c4 * c5 * c6 - c4 ** 2 - c5 ** 2 - c6 ** 2
            bad |= term < 0
            term = np.sqrt(term / (1 - c6 ** 2))
            a[:, 0, 0] = c1
            a[:, 1, 0] = c1 * c2 * c6; a[:, 1, 1] = c1 * c2 * singam
            a[:, 2, 0] = c1 * c3 * c5
            a[:, 2, 1] = c1 * c3 * (c4 - c5 * c6) / singam
            a[:, 2, 2] = c1 * c3 * term
        else:
            raise ValueError(f'ibrav = {ibrav} is not a QE Bravais lattice (0 or one of {IBRAVS})')
    bad |= ~np.isfinite(a).all(axis=(1, 2))
    a[bad] = np.nan
    return a


def latgen(ibrav, celldm):
    """
    QE's lattice vectors (rows, in bohr) for ibrav != 0 and celldm (list of 6, or a dict with
    'celldm(i)' keys), as Modules/latgen.f90 builds them. Raises ValueError where pw.x would stop.
    """
    if ibrav == 0:
        raise ValueError('ibrav = 0 has no implied lattice: the cell is given in CELL_PARAMETERS')
    a = _latgen_array(int(ibrav), _celldm_array(celldm)[None, :])[0]
    if not np.isfinite(a).all():
        raise ValueError(f'pw.x would reject celldm {[float(x) for x in _celldm_array(celldm)]} '
                         f'for ibrav = {ibrav}')
    return a


def abc_to_celldm(ibrav, A, B=0.0, C=0.0, cosAB=0.0, cosAC=0.0, cosBC=0.0):
    """QE's conversion (Modules/latgen.f90, abc2celldm) of A, B, C [angstrom] and cosines to celldm."""
    cd = np.zeros(6)
    cd[0] = A / BOHR_TO_ANGSTROM
    cd[1] = B / A
    cd[2] = C / A
    if ibrav == 14:
        cd[3], cd[4], cd[5] = cosBC, cosAC, cosAB
    elif ibrav in (-12, -13):
        cd[4] = cosAC
    else:
        cd[3] = cosAB
    return cd


# --------------------------------------------------------------------------------------------
# fitting a structure's lattice
# --------------------------------------------------------------------------------------------
def _celldm_from_metric(ibrav, g):
    """
    celldm (K, 6; celldm(1) in bohr) that the basis with metric g (K, 3, 3, angstrom^2) would have
    if it were QE's basis for this ibrav. NaN where impossible.
    """
    g11, g22, g33 = g[:, 0, 0], g[:, 1, 1], g[:, 2, 2]
    g12, g13, g23 = g[:, 0, 1], g[:, 0, 2], g[:, 1, 2]
    K = g.shape[0]
    a2 = b2 = c2 = None
    c4 = c5 = c6 = np.zeros(K)
    if ibrav == 1:
        a2 = g11
    elif ibrav == 2:
        a2 = 2 * g11
    elif abs(ibrav) == 3:
        a2 = 4 * g11 / 3
    elif ibrav in (4, 6):
        a2, c2 = g11, g33
    elif abs(ibrav) == 5:
        a2 = g11
        with np.errstate(invalid='ignore', divide='ignore'):
            c4 = g12 / g11
    elif ibrav == 7:
        c2 = 4 * g12
        a2 = 2 * (g11 - g12)
    elif ibrav == 8:
        a2, b2, c2 = g11, g22, g33
    elif ibrav == 9:
        a2, b2, c2 = 2 * (g11 - g12), 2 * (g11 + g12), g33
    elif ibrav == -9:
        a2, b2, c2 = 2 * (g11 + g12), 2 * (g11 - g12), g33
    elif ibrav == 91:
        a2, b2, c2 = g11, 2 * (g22 + g23), 2 * (g22 - g23)
    elif ibrav == 10:
        a2 = 2 * (g11 + g22 - g33)
        b2 = 2 * (g22 + g33 - g11)
        c2 = 2 * (g11 + g33 - g22)
    elif ibrav == 11:
        a2, b2, c2 = 2 * (g11 - g12), 2 * (g11 - g23), 2 * (g11 + g13)
    elif ibrav in (12, -12, 14):
        a2, b2, c2 = g11, g22, g33
    elif ibrav == 13:
        a2, b2, c2 = 2 * (g11 + g13), g22, 2 * (g11 - g13)
    elif ibrav == -13:
        a2, b2, c2 = 2 * (g11 - g12), 2 * (g11 + g12), g33
    with np.errstate(invalid='ignore', divide='ignore'):
        def root(x):
            return np.full(K, np.nan) if x is None else np.sqrt(np.where(x > 0, x, np.nan))
        a, b, c = root(a2), root(b2), root(c2)
        if ibrav == 12:
            c4 = g12 / (a * b)
        elif ibrav == -12:
            c5 = g13 / (a * c)
        elif ibrav == 13:
            c4 = 2 * g12 / (a * b)
        elif ibrav == -13:
            c5 = 2 * g13 / (a * c)
        elif ibrav == 14:
            c4, c5, c6 = g23 / (b * c), g13 / (a * c), g12 / (a * b)
        cd = np.zeros((K, 6))
        cd[:, 0] = a / BOHR_TO_ANGSTROM
        if ibrav in (8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14):
            cd[:, 1] = b / a
        if ibrav in (4, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14):
            cd[:, 2] = c / a
        cd[:, 3], cd[:, 4], cd[:, 5] = c4, c5, c6
    return cd


def _metric_deviation(g, g_ref, scale2):
    """Largest |g - g_ref| entry in units of scale2 (= s^2). Shape (K,)."""
    with np.errstate(invalid='ignore'):
        dev = np.abs(g - g_ref).reshape(len(g), -1).max(axis=1) / scale2
    return np.where(np.isfinite(dev), dev, np.inf)


@lru_cache(maxsize=None)
def _small_unimodular():
    """All integer 3x3 matrices with entries in [-2, 2] and determinant +1 (67704 of them)."""
    r = np.arange(-2, 3)
    rows = np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T
    cross = np.cross(rows[:, None, :], rows[None, :, :]).reshape(-1, 3)
    det = cross @ rows.T  # det([row_k; row_i; row_j]) = row_k . (row_i x row_j)
    ij, k = np.nonzero(det == 1)
    i, j = np.divmod(ij, len(rows))
    mats = np.stack([rows[k], rows[i], rows[j]], axis=1)
    # identity first, so that ties resolve towards "no change of basis"
    eye = np.all(mats == np.eye(3, dtype=int), axis=(1, 2))
    return np.concatenate([mats[eye], mats[~eye]]).astype(np.int64)


@lru_cache(maxsize=16)
def _candidates(matrix_bytes):
    """
    Integer matrices M (|det| = 1) to try, small ones applied to the given basis and to its Niggli
    cell, with the metric of each candidate basis and det(M). Cached per lattice.
    """
    matrix = np.frombuffer(matrix_bytes).reshape(3, 3)
    small = _small_unimodular()
    cands = [small]
    niggli = Lattice(matrix).get_niggli_reduced_lattice().matrix
    N = np.linalg.solve(matrix.T, niggli.T).T  # niggli = N @ matrix
    Nr = np.rint(N)
    if np.allclose(N, Nr, atol=1e-6) and abs(round(np.linalg.det(Nr))) == 1:
        cands.append(small @ Nr.astype(np.int64))
    Ms = np.concatenate(cands)
    B = Ms @ matrix  # candidate bases (duplicates are harmless: they select identically)
    Gc = B @ B.transpose(0, 2, 1)
    detM = np.rint(np.linalg.det(Ms)).astype(int)
    # "short" bases: no vector longer than 1.2x the longest Niggli vector. Only these count for
    # "close to a lattice" (a near-fit in a long, skewed basis is a coincidence, not a distortion).
    longest = np.sqrt(np.einsum('kii->ki', Gc)).max(axis=1)
    short = longest <= 1.2 * np.linalg.norm(niggli, axis=1).max() + 1e-9
    return Ms, Gc, detM, short


@dataclass
class _Fit:
    ibrav: int
    M: np.ndarray       # QE basis = M @ structure basis (up to rotation), det(rotation) = +1
    celldm: np.ndarray  # length 6, celldm(1) in bohr
    deviation: float


class _Fits:
    """Fits of several ibravs over all candidate bases, as flat arrays."""

    def __init__(self, ibrav, M, celldm, deviation, rank, short, matrix, ops):
        self.ibrav, self.M, self.celldm, self.deviation = ibrav, M, celldm, deviation
        self.rank, self.short, self.matrix, self.ops = rank, short, matrix, ops

    def best(self, tol, short_only=False):
        """
        Within tol, in this order:
        1. QE's crystal where the structure is: the rotation R from the structure's Cartesian frame
           to QE's is the identity or one of the crystal's own point-group operations, so Cartesian
           output (forces, stress, eigenvectors) is in the structure's frame. This is what picks
           ibrav -13 over 13 for a monoclinic cell with its unique axis along y;
        2. no change of basis (M = identity);
        3. R exactly the identity;
        4. preference rank (the order of `ibravs`);
        5. smallest change of basis, then a fixed order of M.
        """
        ok = np.nonzero((self.deviation <= tol) & (self.short | (not short_only)))[0]
        if len(ok) == 0:
            return None
        M = self.M[ok]
        eye = np.eye(3, dtype=np.int64)
        not_identity = ~np.all(M == eye, axis=(1, 2))
        change = np.abs(M - eye).sum(axis=(1, 2))
        rot_tol = max(ROTATION_TOL, tol)
        R = self._rotations(ok)
        rotated = np.abs(R - np.eye(3)).max(axis=(1, 2)) > rot_tol
        moved = np.abs(R[:, None] - self.ops[None]).max(axis=(2, 3)).min(axis=1) > rot_tol
        keys = [M[:, 2, 2], M[:, 2, 1], M[:, 2, 0], M[:, 1, 2], M[:, 1, 1], M[:, 1, 0],
                M[:, 0, 2], M[:, 0, 1], M[:, 0, 0], change, self.rank[ok], rotated, not_identity, moved]
        return self._fit(ok[np.lexsort(keys)[0]])

    def _rotations(self, idx):
        """Rotation R (v_QE = R v) of each fit in idx."""
        R = np.empty((len(idx), 3, 3))
        for ibrav in np.unique(self.ibrav[idx]):
            sel = self.ibrav[idx] == ibrav
            k = idx[sel]
            A = _latgen_array(int(ibrav), np.asarray(self.celldm)[k]) * BOHR_TO_ANGSTROM
            R[sel] = _rotations(self.M[k] @ self.matrix, A)
        return R

    def closest(self, short_only=False):
        dev = np.where(self.short, self.deviation, np.inf) if short_only else self.deviation
        if len(dev) == 0 or not np.isfinite(dev.min()):
            return None
        return self._fit(int(np.argmin(dev)))

    def _fit(self, k):
        return _Fit(int(self.ibrav[k]), self.M[k].copy(), np.array(self.celldm[k]), float(self.deviation[k]))


def _fits(matrix, ibravs, celldm=None, shape_only=False, ops=None):
    """
    Fit each ibrav in `ibravs` (in order of preference) to the lattice `matrix` (rows, angstrom),
    over all candidate changes of basis. With celldm given the QE lattice is fixed and only the
    basis is searched; shape_only compares metrics scaled to equal volume. ops: the crystal's
    Cartesian point-group rotations (default: the identity only), for _Fits.best.
    """
    matrix = np.ascontiguousarray(matrix, dtype=float)
    Ms, Gc, detM, short = _candidates(matrix.tobytes())
    det_user = np.linalg.det(matrix)
    scale2 = abs(det_user) ** (2 / 3)
    parts = []
    for rank, ibrav in enumerate(ibravs):
        if celldm is None:
            cd = _celldm_from_metric(ibrav, Gc)
        else:
            cd = np.broadcast_to(_celldm_array(celldm), (len(Ms), 6))
        A = _latgen_array(ibrav, cd) * BOHR_TO_ANGSTROM
        Gq = A @ A.transpose(0, 2, 1)
        with np.errstate(invalid='ignore'):
            det_q = np.linalg.det(A)
        if shape_only:
            with np.errstate(invalid='ignore', divide='ignore'):
                Gq = Gq * ((abs(det_user) / np.abs(det_q)) ** (2 / 3))[:, None, None]
        dev = _metric_deviation(Gc, Gq, scale2)
        keep = np.isfinite(dev)
        # proper rotation: sign(det(M) det(user)) must equal sign(det(QE)); otherwise use -M
        sign = np.where(np.sign(detM * det_user) == np.sign(det_q), 1, -1)
        parts.append((np.full(keep.sum(), ibrav), Ms[keep] * sign[keep, None, None],
                      np.asarray(cd)[keep], dev[keep], np.full(keep.sum(), rank), short[keep]))
    cat = [np.concatenate([p[i] for p in parts]) for i in range(6)]
    return _Fits(*cat, matrix=matrix, ops=np.eye(3)[None] if ops is None else ops)


# --------------------------------------------------------------------------------------------
# QECell
# --------------------------------------------------------------------------------------------
@dataclass
class QECell:
    """
    How a structure is written to QE.

    Attributes:
        ibrav (int), celldm (dict 'celldm(i)' -> value, only the entries QE uses for this ibrav).
        M (3x3 int array): QE basis vectors = M @ structure basis vectors (up to a rotation).
            The identity when the structure is already in QE's basis (always for ibrav = 0).
        structure (Structure): the same crystal in QE's basis and orientation (lattice from
            latgen), with the same atoms in the same order.
        input_structure (Structure): the structure the cell was made from.
        deviation (float): largest metric deviation between the structure's lattice and QE's.
        rotation (3x3 array): Cartesian rotation R with v_QE = R v (column vectors), for vectors
            of the input structure.
    """
    ibrav: int
    celldm: dict
    M: np.ndarray
    structure: Structure
    input_structure: Structure
    deviation: float = 0.0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    @property
    def system(self):
        """{'ibrav': ..., 'celldm(i)': ...} for the &SYSTEM namelist."""
        out = {'ibrav': self.ibrav}
        out.update(self.celldm)
        return out

    @property
    def is_identity(self):
        return bool(np.array_equal(self.M, np.eye(3, dtype=int)))

    def frac_coords(self, frac):
        """Crystal (fractional) positions in the input structure's basis -> QE's basis."""
        frac = np.asarray(frac, dtype=float)
        if self.is_identity:
            return frac
        return _wrap(np.linalg.solve(self.M.T, frac.T).T)  # x' = x @ M^-1

    def kpoints(self, kpts):
        """Crystal k-points (reciprocal basis of the input structure) -> QE's reciprocal basis."""
        kpts = np.asarray(kpts, dtype=float)
        if self.is_identity:
            return kpts
        return _clean(kpts @ self.M.T)

    def grid(self, grid, shift=(0, 0, 0)):
        """Monkhorst-Pack grid and shift (0/1 per direction) in the input basis -> QE's basis."""
        return convert_mp_grid(grid, shift, self.M)


def _clean(x, eps=1e-10):
    x = np.where(np.abs(x) < eps, 0.0, x)
    r = np.rint(x)
    return np.where(np.abs(x - r) < eps, r, x)


def _wrap(frac, eps=1e-10):
    frac = _clean(frac, eps)
    frac = frac - np.floor(frac)
    return np.where(np.abs(frac - 1) < eps, 0.0, frac)


def convert_mp_grid(grid, shift, M):
    """
    Express the Monkhorst-Pack grid (grid, shift) given in a structure's reciprocal basis in the
    basis of M @ structure (QE's). Uniform unshifted grids never change (up to order); other grids
    are converted when the same set of k-points is a Monkhorst-Pack grid in the new basis, and a
    ValueError is raised otherwise.
    """
    n = np.array([int(g) for g in grid])
    s = np.array([int(x) for x in shift])
    M = np.asarray(M)
    if np.array_equal(M, np.eye(3, dtype=int)):
        return [int(x) for x in n], [int(x) for x in s]
    Mt = M.T
    Minv_t = np.rint(np.linalg.inv(Mt)).astype(np.int64)
    # grid lattice in the new basis: rows of diag(1/n) @ M^T. e_j/m is in it iff m | gcd(row_j(M^-T) * n)
    v = Minv_t * n[None, :]
    n_new = np.array([math.gcd(*[abs(int(x)) for x in row]) for row in v])
    if np.prod(n_new) != np.prod(n):
        raise ValueError(f'The {[int(x) for x in n]} k-point grid of your cell is not a Monkhorst-Pack grid in '
                         f"QE's basis for this ibrav. Use a uniform grid (n, n, n), or ibrav = 0.")
    k0 = (s / (2 * n)) @ Mt
    D_inv = np.linalg.inv(np.diag(1 / n) @ Mt)
    for cand in np.ndindex(2, 2, 2):
        d = (k0 - np.array(cand) / (2 * n_new)) @ D_inv
        if np.allclose(d, np.rint(d), atol=1e-8):
            return [int(x) for x in n_new], [int(x) for x in cand]
    raise ValueError(f'The {[int(x) for x in n]} k-point grid with shift {[int(x) for x in s]} is not a shifted Monkhorst-Pack '
                     f"grid in QE's basis for this ibrav. Use an unshifted grid, or ibrav = 0.")


def _system_ibrav_celldm(system):
    """(ibrav or None, celldm array or None, celldm keys given) from a &SYSTEM dict."""
    system = system or {}
    ibrav = system.get('ibrav')
    given = sorted(k for k in system if k.startswith('celldm('))
    abc = [k for k in ('A', 'B', 'C', 'cosAB', 'cosAC', 'cosBC') if k in system]
    if given and abc:
        raise ValueError('Give either celldm or A, B, C, cosAB, cosAC, cosBC, not both (as in pw.x).')
    if ibrav is None:
        if given or abc:
            raise ValueError(f"{(given + abc)[0]} is given without 'ibrav'.")
        return None, None, []
    ibrav = int(ibrav)
    if abc:
        if 'A' not in system:
            raise ValueError("'A' is required when the cell is given with A, B, C, ...")
        cd = abc_to_celldm(ibrav, system['A'], system.get('B', 0.0), system.get('C', 0.0),
                           system.get('cosAB', 0.0), system.get('cosAC', 0.0), system.get('cosBC', 0.0))
        return ibrav, cd, ['abc']
    if given:
        return ibrav, _celldm_array({k: system[k] for k in given}), given
    return ibrav, None, []


def _point_group(structure, symprec=1e-3):
    """The crystal's point-group rotations in Cartesian coordinates (at least the identity)."""
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        ops = SpacegroupAnalyzer(structure, symprec=symprec).get_symmetry_operations(cartesian=True)
        rots = np.array([op.rotation_matrix for op in ops], dtype=float).reshape(-1, 3, 3)
    except Exception:  # e.g. a disordered structure: only "no rotation" then counts
        rots = np.empty((0, 3, 3))
    return np.concatenate([np.eye(3)[None], rots])


def _rotations(B, A):
    """R (K, 3, 3) with A[k].T = R[k] @ B[k].T (bases as rows), made exactly orthogonal."""
    R = np.swapaxes(A, -1, -2) @ np.linalg.inv(np.swapaxes(B, -1, -2))
    u, _, vt = np.linalg.svd(R)
    return u @ vt


def _rotation(M, user_matrix, qe_matrix):
    """R with qe_matrix.T = R @ (M @ user_matrix).T, made exactly orthogonal."""
    return _rotations((M @ user_matrix)[None], np.asarray(qe_matrix)[None])[0]


def _build(structure, ibrav, celldm_vec, M, deviation):
    keys = CELLDM_USED[ibrav]
    celldm = {f'celldm({i})': float(celldm_vec[i - 1]) for i in keys}
    A = latgen(ibrav, celldm_vec) * BOHR_TO_ANGSTROM
    M = np.asarray(M, dtype=np.int64)
    frac = structure.frac_coords
    if not np.array_equal(M, np.eye(3, dtype=int)):
        frac = _wrap(np.linalg.solve(M.T, frac.T).T)
    qe_structure = Structure(Lattice(A), structure.species, frac,
                             site_properties=structure.site_properties or None)
    return QECell(ibrav=ibrav, celldm=celldm, M=M, structure=qe_structure, input_structure=structure,
                  deviation=deviation, rotation=_rotation(M, structure.lattice.matrix, A))


def _describe(fit):
    cd = {f'celldm({i})': round(float(fit.celldm[i - 1]), 6) for i in CELLDM_USED[fit.ibrav]}
    return f'ibrav = {fit.ibrav} ({FAMILY_OF[fit.ibrav]}), celldm {cd}'


_DECISIONS = {}


def qe_cell(structure, system=None, symmetrize=False, exact_tol=EXACT_TOL, near_tol=NEAR_TOL):
    """
    How `structure` is written to QE: ibrav, celldm, and the basis change to QE's vectors.

    The structure's own cell is kept (same atoms, same number of atoms); only its lattice decides
    the ibrav. The atoms only decide, among equivalent QE settings, which one puts QE's crystal
    where the structure is (see below).

    Args:
        structure (Structure): the crystal.
        system (dict): the &SYSTEM namelist as you would pass it (only ibrav, celldm(i) and
            A, B, C, cosAB, cosAC, cosBC are looked at). Without 'ibrav' the ibrav is detected:
            the most symmetric Bravais lattice that the lattice matches exactly; where several
            QE settings fit (13 and -13, 12 and -12, 3 and -3, ...) the one that puts the crystal
            where the structure has it is preferred (QE's vectors are the structure's up to a
            change of basis and a rotation that is the identity or a symmetry of the crystal), so
            Cartesian output (forces, stress, eigenvectors) is in the structure's frame; then the
            one without a change of basis. ibrav = 0 keeps
            the cell as it is. An ibrav without celldm gets celldm from the structure (an error if
            the lattice is not of that type). ibrav with celldm: the given values are used as they
            are and only the basis is matched; a ValueError if the shape does not fit at all.
            With a given ibrav the basis is chosen the same way.
        symmetrize (bool): accept a lattice that is only close (within near_tol) to the detected
            Bravais lattice and snap it to the ideal one, keeping the volume and the atoms'
            crystal coordinates. Default False: raise a ValueError instead.
        exact_tol, near_tol (float): metric tolerances (see EXACT_TOL, NEAR_TOL).

    Returns:
        QECell. qe_cell(qe_cell(s).structure) gives the same ibrav and celldm with M = identity.
    """
    # the decision depends only on the crystal and these settings: cache it (generators ask often)
    keys = ('ibrav', 'A', 'B', 'C', 'cosAB', 'cosAC', 'cosBC') + tuple(f'celldm({i})' for i in range(1, 7))
    key = (np.ascontiguousarray(structure.lattice.matrix, dtype=float).tobytes(),
           tuple(str(sp) for sp in structure.species),
           np.ascontiguousarray(structure.frac_coords, dtype=float).tobytes(),
           tuple((k, float((system or {})[k])) for k in keys if k in (system or {})),
           bool(symmetrize), float(exact_tol), float(near_tol))
    if key in _DECISIONS:
        ibrav, cd, M, dev = _DECISIONS[key]
        if ibrav == 0:
            return QECell(ibrav=0, celldm={}, M=np.eye(3, dtype=np.int64), structure=structure,
                          input_structure=structure)
        return _build(structure, ibrav, cd, M, dev)
    cell = _qe_cell(structure, system, symmetrize, exact_tol, near_tol)
    cd = np.zeros(6)
    for k, v in cell.celldm.items():
        cd[int(k[7]) - 1] = v
    if len(_DECISIONS) > 256:
        _DECISIONS.clear()
    _DECISIONS[key] = (cell.ibrav, cd, cell.M.copy(), cell.deviation)
    return cell


def _qe_cell(structure, system, symmetrize, exact_tol, near_tol):
    ibrav, celldm_vec, given = _system_ibrav_celldm(system)
    matrix = structure.lattice.matrix

    if ibrav == 0:
        if given:
            raise ValueError('celldm/A with ibrav = 0 is not supported here: the cell is written '
                             'in angstrom from the structure.')
        return QECell(ibrav=0, celldm={}, M=np.eye(3, dtype=np.int64), structure=structure,
                      input_structure=structure)

    if ibrav is not None and ibrav not in IBRAVS:
        raise ValueError(f'ibrav = {ibrav} is not a QE Bravais lattice (0 or one of {IBRAVS})')
    ops = _point_group(structure)

    if ibrav is not None and celldm_vec is not None:
        fits = _fits(matrix, [ibrav], celldm=celldm_vec, shape_only=True, ops=ops)
        best = fits.best(near_tol)
        if best is None:
            closest = fits.closest().deviation if fits.closest() else float('inf')
            raise ValueError(
                f'The structure does not have the shape of the lattice given by ibrav = {ibrav} and '
                f'{_describe(_Fit(ibrav, np.eye(3, dtype=int), celldm_vec, 0.0)).split(", ", 1)[1]} '
                f'(closest match deviates by {closest:.2g}). Check ibrav/celldm, or use ibrav = 0.')
        absolute = _fits(matrix, [ibrav], celldm=celldm_vec)
        same = np.all(absolute.M == best.M, axis=(1, 2))
        dev = float(absolute.deviation[same].min()) if same.any() else float('inf')
        return _build(structure, ibrav, celldm_vec, best.M, dev)

    if ibrav is not None:
        fits = _fits(matrix, [ibrav], ops=ops)
        best = fits.best(exact_tol)
        if best is None:
            near = fits.best(near_tol, short_only=True)
            if near is not None and symmetrize:
                return _build(structure, ibrav, _keep_volume(near, matrix), near.M, near.deviation)
            closest = fits.closest().deviation if fits.closest() else float('inf')
            raise ValueError(
                f'The lattice of this structure is not ibrav = {ibrav} (closest match deviates by '
                f'{closest:.2g}, tolerance {exact_tol:g}). Give celldm explicitly, use '
                f'qe_cell(structure, {{"ibrav": {ibrav}}}, symmetrize=True) to snap the lattice, '
                'or use ibrav = 0.')
        return _build(structure, ibrav, best.celldm, best.M, best.deviation)

    # detection
    for family, members in FAMILIES:
        fits = _fits(matrix, members, ops=ops)
        best = fits.best(exact_tol)
        if best is not None:
            return _build(structure, best.ibrav, best.celldm, best.M, best.deviation)
        near = fits.closest(short_only=True)
        if near is None or near.deviation > near_tol:
            continue
        if symmetrize:
            near = fits.best(near_tol, short_only=True)
            return _build(structure, near.ibrav, _keep_volume(near, matrix), near.M, near.deviation)
        exact = None
        for _, lower in FAMILIES[[f for f, _ in FAMILIES].index(family) + 1:]:
            exact = _fits(matrix, lower, ops=ops).best(exact_tol)
            if exact is not None:
                break
        raise ValueError(
            f'The lattice is close to, but not exactly, {family}: {_describe(near)} fits with a '
            f'deviation of {near.deviation:.2g} (exact means below {exact_tol:g}); it is exactly '
            f"{FAMILY_OF[exact.ibrav]} (ibrav = {exact.ibrav}). Choose: 'ibrav': {exact.ibrav} to keep "
            f"the lattice as it is, 'ibrav': 0 for the cell vectors as they are, or symmetrize to "
            f'{family} with qe_cell(structure, symmetrize=True).structure (QE would otherwise strain '
            f'the structure; make k-paths from the symmetrized structure).')
    raise RuntimeError('No Bravais lattice fitted; ibrav = 14 always should.')  # pragma: no cover


def _keep_volume(fit, matrix):
    """celldm of a near fit with celldm(1) rescaled so the ideal cell has the structure's volume."""
    cd = np.array(fit.celldm, dtype=float)
    vol_q = abs(np.linalg.det(latgen(fit.ibrav, cd))) * BOHR_TO_ANGSTROM ** 3
    vol_u = abs(np.linalg.det(matrix))
    cd[0] *= (vol_u / vol_q) ** (1 / 3)
    return cd


# --------------------------------------------------------------------------------------------
# k-paths
# --------------------------------------------------------------------------------------------
def _rational(T, tol=0.02, denominators=(1, 2, 3, 4, 6, 8, 12)):
    """T rounded to the simplest rational matrix within tol (entries k/d), or None."""
    for d in denominators:
        R = np.rint(T * d) / d
        if np.abs(T - R).max() <= tol and abs(np.linalg.det(R)) > 1e-6:
            return R
    return None


def kpath_basis(kpath_dict, lattice_matrix):
    """
    Q with k (reciprocal basis of `lattice_matrix`) = k (basis of the k-path) @ Q.

    A k-path dict made by elphonpy records the real-space lattice its crystal coordinates refer to
    under 'lattice' (angstrom, Cartesian frame of the structure it was made from). Without that key
    the coordinates are taken to be in the structure's own basis, as before.
    """
    if 'lattice' not in kpath_dict:
        return np.eye(3)
    A_kp = np.asarray(kpath_dict['lattice'], dtype=float)
    A = np.asarray(lattice_matrix, dtype=float)
    R = _rational(A_kp @ np.linalg.inv(A))
    if R is None:
        raise ValueError("The k-path was made for a different lattice (or orientation) than this "
                         "structure's: make it with get_simple_kpath/get_custom_kpath from the same "
                         "structure you pass here.")
    return np.linalg.inv(R).T


def _map_kpoints(obj, Q):
    """Apply k -> k @ Q to every [x, y, z] in a (possibly nested) list; other entries unchanged."""
    if isinstance(obj, (list, tuple, np.ndarray)) and len(obj) == 3 and all(
            isinstance(x, (int, float, np.integer, np.floating)) for x in obj):
        return [float(x) for x in _clean(np.asarray(obj, dtype=float) @ Q)]
    if isinstance(obj, (list, tuple)):
        return [_map_kpoints(x, Q) for x in obj]
    return obj


def kpath_to_qe(kpath_dict, cell):
    """
    The k-path in QE's reciprocal basis for `cell` (a QECell): a copy of kpath_dict with
    'path_kpoints' and 'kpoints' converted and 'lattice' set to QE's. Returned unchanged (a shallow
    copy) when nothing needs converting. Use this for anything you write in crystal coordinates
    yourself, e.g. EPW filkf/filqf files.
    """
    Q = kpath_basis(kpath_dict, cell.input_structure.lattice.matrix) @ cell.M.T
    out = dict(kpath_dict)
    if np.allclose(Q, np.eye(3), atol=1e-12):
        return out
    for key in ('path_kpoints', 'kpoints'):
        if key in out:
            out[key] = _map_kpoints(out[key], Q)
    out['lattice'] = cell.structure.lattice.matrix.tolist()
    return out
