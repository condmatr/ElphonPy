#!/usr/bin/env python
"""Regression check for elphonpy.

Runs the package's public functions the way the notebooks call them, writes
everything they produce into ``tests/regression/_out/<case>/`` and compares it
against the stored known-good copy in ``tests/regression/golden/<case>/``.

What is compared for each case:

* every file a function writes (QE/EPW inputs, kpath.json, CIF, .dat, ...),
  token by token, with numbers compared to a small relative tolerance;
* ``results.json``: return values, the caller's parameter dicts *after* each
  call (so in-place modification is pinned), exceptions raised by known-broken
  calls, and a structural summary of every matplotlib figure (lines, limits,
  labels, vertical-line positions);
* ``stdout.txt``: everything the functions print;
* PNG files: only that they exist (pixels are not compared).

Usage (from anywhere)::

    python tests/regression/check.py            # compare against golden
    python tests/regression/check.py -k nb_     # only cases containing "nb_"
    python tests/regression/check.py --update   # accept current output as golden

Exit status is 0 when everything matches, 1 otherwise. Only run --update when
every reported difference is an intended, approved change.
"""
import argparse
import contextlib
import copy
import io
import json
import math
import os
import platform
import re
import shutil
import sys
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIX = HERE / 'fixtures'
GOLD = HERE / 'golden'
OUT = HERE / '_out'

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Import elphonpy from *this* repository, never from another copy on sys.path.
sys.path.insert(0, str(REPO))
import elphonpy  # noqa: E402

assert Path(elphonpy.__file__).resolve().parent == REPO / 'elphonpy', elphonpy.__file__

from pymatgen.core import Lattice, Structure  # noqa: E402
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer  # noqa: E402

REL_TOL = 1e-7
ABS_TOL = 1e-10


# --------------------------------------------------------------------------
# Serialisation helpers
# --------------------------------------------------------------------------

def jsonable(obj):
    """Convert results (numpy, pandas, pymatgen, ...) to plain JSON data."""
    if isinstance(obj, (str, bool)) or obj is None:
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f):
            return 'nan'
        if math.isinf(f):
            return 'inf' if f > 0 else '-inf'
        return f
    if isinstance(obj, Structure):
        return {
            'formula': obj.composition.reduced_formula,
            'lattice_matrix': jsonable(obj.lattice.matrix),
            'abc': jsonable(obj.lattice.abc),
            'angles': jsonable(obj.lattice.angles),
            'species': [str(s.specie) for s in obj],
            'frac_coords': jsonable(np.round(obj.frac_coords, 10)),
        }
    if isinstance(obj, pd.DataFrame):
        num = obj.select_dtypes(include='number')
        return {
            'shape': list(obj.shape),
            'columns': [str(c) for c in obj.columns],
            'head': jsonable(obj.head(3).values),
            'tail': jsonable(obj.tail(3).values),
            'column_sums': jsonable(num.sum(skipna=True).values),
            'n_nan': int(obj.isna().sum().sum()),
        }
    if isinstance(obj, pd.Series):
        return jsonable(obj.values)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, matplotlib.axes.Axes):
        return '<Axes>'
    return re.sub(r' at 0x[0-9a-fA-F]+', '', repr(obj))  # drop memory addresses


def summarize_figures():
    """Structural summary of all open figures, then close them."""
    figs = []
    for num in plt.get_fignums():
        fig = plt.figure(num)
        suptitle = fig._suptitle.get_text() if fig._suptitle is not None else None
        fdict = {'size_inches': jsonable(fig.get_size_inches()), 'suptitle': suptitle, 'axes': []}
        for ax in fig.axes:
            lines = []
            for ln in ax.lines:
                x = np.asarray(ln.get_xdata(), dtype=float)
                y = np.asarray(ln.get_ydata(), dtype=float)
                lines.append({
                    'n': int(len(y)),
                    'x_range': jsonable([np.nanmin(x), np.nanmax(x)]) if len(x) else None,
                    'y_min': jsonable(np.nanmin(y)) if len(y) else None,
                    'y_max': jsonable(np.nanmax(y)) if len(y) else None,
                    'y_sum': jsonable(np.nansum(y)),
                    'label': ln.get_label(),
                    'color': matplotlib.colors.to_hex(ln.get_color()),
                    'linestyle': ln.get_linestyle(),
                })
            collections = []
            for col in ax.collections:
                entry = {'type': type(col).__name__}
                if isinstance(col, matplotlib.collections.LineCollection):
                    entry['segments'] = jsonable([np.round(s, 8) for s in col.get_segments()])
                else:
                    offs = col.get_offsets()
                    entry['n_points'] = int(len(offs))
                    entry['offset_sum'] = jsonable(np.asarray(offs, dtype=float).sum(axis=0)) if len(offs) else None
                collections.append(entry)
            legend = ax.get_legend()
            fdict['axes'].append({
                'title': ax.get_title(),
                'xlabel': ax.get_xlabel(),
                'ylabel': ax.get_ylabel(),
                'xlim': jsonable(ax.get_xlim()),
                'ylim': jsonable(ax.get_ylim()),
                'xaxis_visible': ax.xaxis.get_visible(),
                'texts': [[t.get_text(), *jsonable(np.round(t.get_position(), 8))] for t in ax.texts],
                'lines': lines,
                'collections': collections,
                'legend': [t.get_text() for t in legend.get_texts()] if legend else None,
            })
        figs.append(fdict)
    plt.close('all')
    return figs


# --------------------------------------------------------------------------
# Case machinery
# --------------------------------------------------------------------------

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


class Ctx:
    def __init__(self, name, outdir):
        self.name = name
        self.dir = outdir
        self.results = {}
        self.fixture_copies = []

    def fixture(self, src, dst=None):
        """Copy a fixture into the case directory (removed again afterwards)."""
        src_path = FIX / src
        dst_path = self.dir / (dst if dst is not None else Path(src).name)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_path, dst_path)
        self.fixture_copies.append(dst_path)
        return str(dst_path.relative_to(self.dir))

    def rec(self, key, value):
        assert key not in self.results, f'duplicate result key {key}'
        self.results[key] = jsonable(value)

    def call(self, key, fn, *args, figures=False, **kwargs):
        """Call fn, record its return value (or exception) and figures under key."""
        try:
            value = fn(*args, **kwargs)
            self.rec(key, {'return': value})
        except Exception as exc:  # noqa: BLE001 - pinning known failures is the point
            value = None
            self.rec(key, {'exception': f'{type(exc).__name__}: {exc}'})
        if figures:
            self.results[key]['figures'] = summarize_figures()
        else:
            plt.close('all')
        return value


def pseudos():
    """The fixture pseudopotential folder (header-only copies of the user's UPF files)."""
    return str(FIX / 'pseudo')


# --------------------------------------------------------------------------
# Structures (built in code so no CIF parsing differences creep in)
# --------------------------------------------------------------------------

def nb_structure():
    """Nb at 60 GPa: final cell of fixtures/nb/Nb_relax.out, as read_relax_output returns it."""
    a = 1.533137863
    lat = Lattice([[a, a, a], [a, -a, -a], [-a, a, -a]])
    return SpacegroupAnalyzer(Structure(lat, ['Nb'], [[0, 0, 0]])).find_primitive()


def ti_omega_structure():
    """omega-Ti (P6/mmm, 3 atoms), as the Ti notebook prepares it."""
    s = Structure(Lattice.hexagonal(4.60, 2.82), ['Ti'] * 3,
                  [[0, 0, 0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])
    return SpacegroupAnalyzer(s).get_primitive_standard_structure()


def mgb2_structure():
    return Structure(Lattice.hexagonal(3.086, 3.524), ['Mg', 'B', 'B'],
                     [[0, 0, 0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])


def labi3_structure():
    """AuCu3-type cubic (Pm-3m) LaBi3 with an illustrative lattice constant."""
    return Structure(Lattice.cubic(4.90), ['La', 'Bi', 'Bi', 'Bi'],
                     [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])


def triclinic_structure():
    return Structure(Lattice.from_parameters(3.0, 4.0, 5.0, 70, 80, 95), ['Nb', 'Ti'],
                     [[0, 0, 0], [0.4, 0.3, 0.6]])


NB_PATH_TEX = {'path_symbols': ['$\\Gamma$', 'H', 'N', '$\\Gamma$', 'P', 'H'],
               'path_kpoints': [[0.0, 0.0, 0.0], [0.5, -0.5, 0.5], [0.0, 0.0, 0.5],
                                [0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, -0.5, 0.5]]}
NB_PATH_PLAIN = {'path_symbols': ['GAMMA', 'H', 'N', 'GAMMA', 'P', 'H'],
                 'path_kpoints': copy.deepcopy(NB_PATH_TEX['path_kpoints'])}
HEX_PATH_TEX = {'path_symbols': ['$\\Gamma$', 'M', 'K', '$\\Gamma$', 'A', 'L', 'H', 'A'],
                'path_kpoints': [[0.0, 0.0, 0.0], [1 / 2, 0.0, 0.0], [1 / 3, 1 / 3, 0.0],
                                 [0.0, 0.0, 0.0], [0.0, 0.0, 1 / 2], [1 / 2, 0.0, 1 / 2],
                                 [1 / 3, 1 / 3, 1 / 2], [0.0, 0.0, 1 / 2]]}


# --------------------------------------------------------------------------
# Parameter dicts copied from the user's notebooks
# --------------------------------------------------------------------------

def nb_dicts(fermi_e=23.1588):
    """From QE_stuff/Nb/Nb_Pressure_EPW.ipynb (no ibrav -> automatic detection)."""
    prefix = 'Nb'
    relax = {'control': {'calculation': 'vc-relax', 'etot_conv_thr': 1.0E-7, 'forc_conv_thr': 1.0E-5,
                         'outdir': './out/', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo/',
                         'tprnfor': True, 'tstress': True, 'verbosity': 'low'},
             'system': {'degauss': 0.006, 'ecutwfc': 90, 'ecutrho': 90 * 4, 'nosym': False,
                        'occupations': 'smearing', 'smearing': 'gauss'},
             'electrons': {'conv_thr': 1.0E-10, 'electron_maxstep': 50, 'mixing_beta': 7.0E-01},
             'ions': {'ion_dynamics': 'bfgs', 'trust_radius_min': 1.0E-6},
             'cell': {'cell_dynamics': 'bfgs', 'press': 600, 'press_conv_thr': 0.1},
             'kpoint_grid': [24, 24, 24]}
    scf = {'control': {'calculation': 'scf', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo/',
                       'tprnfor': True, 'tstress': True, 'verbosity': 'low'},
           'system': {'degauss': 0.006, 'ecutwfc': 90.0, 'ecutrho': 90 * 4, 'nosym': False,
                      'occupations': 'smearing', 'smearing': 'gauss'},
           'electrons': {'conv_thr': 1.0E-10, 'electron_maxstep': 50, 'mixing_beta': 7.0E-01},
           'kpoint_grid': [24, 24, 24]}
    ph = {'inputph': {'reduce_io': True, 'fildvscf': 'dvscf', 'search_sym': True, 'ldisp': True,
                      'tr2_ph': 1.0E-16, 'nq1': 6, 'nq2': 6, 'nq3': 6}}
    bands = {'control': {'calculation': 'bands', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo/',
                         'verbosity': 'low'},
             'system': {'degauss': 0.006, 'ecutrho': 90 * 4, 'ecutwfc': 90.0, 'nosym': False,
                        'occupations': 'smearing', 'smearing': 'gauss', 'nbnd': 14},
             'electrons': {'conv_thr': 1.0E-10, 'electron_maxstep': 40, 'mixing_beta': 7.0E-01,
                           'diagonalization': 'davidson'}}
    nscf = {'control': {'calculation': 'nscf', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo',
                        'outdir': './'},
            'system': {'occupations': 'smearing', 'smearing': 'gauss', 'degauss': 0.005, 'nosym': False,
                       'ecutwfc': 90, 'ecutrho': 90 * 4, 'nbnd': 16},
            'electrons': {'mixing_beta': 0.7, 'electron_maxstep': 40, 'conv_thr': 1e-10},
            'kpoint_grid': [6, 6, 6]}
    epw = {'inputepw': {'outdir': './', 'prefix': prefix.lower(), 'elph': False, 'epbwrite': False,
                        'epbread': False, 'epwwrite': True, 'epwread': False, 'nbndsub': 12,
                        'wannierize': True, 'num_iter': 8000, 'proj(1)': 'Nb:s;d',
                        'dis_froz_min': fermi_e - 6, 'dis_froz_max': fermi_e + 3, 'iverbosity': 0,
                        'elecselfen': True, 'phonselfen': True, 'fsthick': 2, 'temps': 0.075,
                        'degaussw': 0.05, 'degaussq': 0.05, 'a2f': True,
                        'dvscf_dir': '../phonons/save'},
           'wannier_data': {'use_ws_distance': True, 'dis_num_iter': 200, 'conv_tol': 1e-4,
                            'conv_window': 5},
           'kq_grids': {'k_coarse': [6, 6, 6], 'q_coarse': [6, 6, 6],
                        'k_fine': [48, 48, 48], 'q_fine': [24, 24, 24]}}
    return dict(relax=relax, scf=scf, ph=ph, bands=bands, nscf=nscf, epw=epw)


def ti_dicts():
    """From calculations/QE/Ti/omega/omega_Pressure_EPW.ipynb (ibrav 0, explicit cutoffs)."""
    prefix = 'Ti'
    system = {'degauss': 0.015, 'ecutwfc': 100.0, 'ecutrho': 100 * 4, 'nosym': False, 'ibrav': 0,
              'occupations': 'smearing', 'smearing': 'mv', 'input_dft': 'pbesol'}
    relax = {'control': {'calculation': 'vc-relax', 'etot_conv_thr': 1.0E-7, 'forc_conv_thr': 1.0E-5,
                         'outdir': './', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo/',
                         'tprnfor': True, 'tstress': True, 'verbosity': 'low'},
             'system': dict(system, degauss=0.010),
             'electrons': {'conv_thr': 1.0E-10, 'electron_maxstep': 50, 'mixing_beta': 7.0E-01},
             'ions': {'ion_dynamics': 'bfgs', 'trust_radius_min': 1.0E-6},
             'cell': {'cell_dynamics': 'bfgs', 'press': 100 * 10, 'press_conv_thr': 0.1},
             'kpoint_grid': [24, 24, 32]}
    scf = {'control': {'calculation': 'scf', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo/',
                       'tprnfor': True, 'tstress': True, 'verbosity': 'low'},
           'system': dict(system),
           'electrons': {'conv_thr': 1.0E-10, 'electron_maxstep': 40, 'mixing_beta': 7.0E-01,
                         'diagonalization': 'davidson'},
           'kpoint_grid': [16, 16, 24]}
    ph = {'inputph': {'reduce_io': True, 'fildvscf': 'dvscf', 'search_sym': True, 'ldisp': True,
                      'tr2_ph': 1.0E-16, 'nmix_ph': 16, 'nq1': 4, 'nq2': 4, 'nq3': 6}}
    bands = {'control': {'calculation': 'bands', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo/',
                         'verbosity': 'low'},
             'system': dict(system, nbnd=30),
             'electrons': {'conv_thr': 1.0E-10, 'electron_maxstep': 40, 'mixing_beta': 7.0E-01,
                           'diagonalization': 'davidson'}}
    nscf_auto = {'control': {'calculation': 'nscf', 'prefix': prefix.lower(), 'pseudo_dir': '../../pseudo/',
                             'tprnfor': True, 'tstress': True, 'verbosity': 'low'},
                 'system': dict(system, occupations='tetrahedra', nbnd=40),
                 'electrons': {'conv_thr': 1.0E-10, 'electron_maxstep': 40, 'mixing_beta': 7.0E-01,
                               'diagonalization': 'davidson'},
                 'kpoint_grid': [32, 32, 48],
                 'kpoint_mode': 'automatic'}
    proj = {'prefix': prefix.lower(), 'outdir': './', 'filpdos': f'{prefix.lower()}-pdos.dat'}
    return dict(relax=relax, scf=scf, ph=ph, bands=bands, nscf_auto=nscf_auto, proj=proj)


def minimal_dicts(prefix, kgrid, **system):
    """No pseudo_dir: the generators write it relative to the workdir."""
    scf = {'control': {'calculation': 'scf', 'prefix': prefix.lower()},
           'system': {'occupations': 'smearing', 'smearing': 'mv', 'degauss': 0.02, **system},
           'electrons': {'conv_thr': 1e-10},
           'kpoint_grid': list(kgrid)}
    return scf


# --------------------------------------------------------------------------
# Cases: structure utilities
# --------------------------------------------------------------------------

@case
def structure_utils(ctx):
    from elphonpy.pw import (angs_to_bohr, automatic_kppa, get_cell_params, get_ibrav_celldm,
                             kpt_res_grid, to_str)

    structs = {'nb': nb_structure(), 'ti_omega': ti_omega_structure(), 'mgb2': mgb2_structure(),
               'labi3': labi3_structure(), 'triclinic': triclinic_structure()}
    for name, s in structs.items():
        ctx.rec(f'{name}.structure', s)
        ctx.call(f'{name}.get_ibrav_celldm', get_ibrav_celldm, s)
        ctx.call(f'{name}.get_ibrav_celldm.no_primitive', get_ibrav_celldm, s, get_primitive=False)
        ctx.call(f'{name}.get_cell_params', get_cell_params, s)
        for res in (0.07, 0.2, 0.3):
            ctx.call(f'{name}.kpt_res_grid.{res}', kpt_res_grid, s, res)
        for kppa in (1000, 8000):
            ctx.call(f'{name}.automatic_kppa.{kppa}', automatic_kppa, s, kppa)
    ctx.call('kpt_res_grid.zero', kpt_res_grid, structs['nb'], 0)
    ctx.call('angs_to_bohr', angs_to_bohr, 1.0)
    ctx.rec('to_str', {repr(v): to_str(v) for v in ['scf', 1e-10, 0.7, 2.0, True, False, 4, None]})



def qe_cell_orientation(cell):
    """Where QE's crystal is: 'kept' (no rotation), 'crystal symmetry' or 'rotated'."""
    from elphonpy.cell import _point_group
    if np.allclose(cell.rotation, np.eye(3), atol=1e-6):
        return 'kept'
    ops = _point_group(cell.input_structure)
    if np.abs(cell.rotation[None] - ops).max(axis=(1, 2)).min() < 1e-6:
        return 'crystal symmetry'
    return 'rotated'


def qe_cell_summary(cell):
    """What a QECell decides, in plain data."""
    return {'ibrav': cell.ibrav, 'celldm': cell.celldm, 'M': cell.M,
            'is_identity': cell.is_identity, 'deviation_below_1e-9': bool(cell.deviation < 1e-9),
            'orientation': qe_cell_orientation(cell), 'qe_structure': cell.structure}


@case
def qe_cell_lattices(ctx):
    """elphonpy.cell: QE's lattice vectors, ibrav detection, basis change, grid conversion."""
    from elphonpy.cell import latgen, qe_cell, convert_mp_grid, abc_to_celldm, BOHR_TO_ANGSTROM

    # latgen against QE's own ibrav2cell.x (fixture made by fixtures/make_ibrav2cell.py)
    ref = json.loads((FIX / 'ibrav2cell.json').read_text())['cases']
    worst = max(float(np.abs(latgen(c['ibrav'], c['celldm']) - np.array(c['vectors_bohr'])).max())
                for c in ref)
    ctx.rec('latgen_matches_ibrav2cell_1e-12_bohr', worst < 1e-12)
    ctx.rec('latgen_vectors', [latgen(c['ibrav'], c['celldm']) for c in ref])
    ctx.call('latgen.bad_celldm', latgen, 5, [10, 0, 0, -0.7, 0, 0])
    ctx.call('latgen.ibrav0', latgen, 0, [10])
    ctx.call('abc_to_celldm', abc_to_celldm, 14, 3.0, 4.0, 5.0, 0.1, 0.2, 0.3)

    hex60 = Structure(Lattice.from_parameters(3.086, 3.086, 3.524, 90, 90, 60), ['Mg', 'B', 'B'],
                      [[0, 0, 0], [1 / 3, 1 / 3, 0.5], [2 / 3, 2 / 3, 0.5]])
    bcc_conv = Structure(Lattice.cubic(3.06), ['Nb', 'Nb'], [[0, 0, 0], [0.5, 0.5, 0.5]])
    fcc_prim = SpacegroupAnalyzer(Structure(Lattice.cubic(4.05), ['Al'] * 4,
                                            [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])).find_primitive()
    bi_rhombo = SpacegroupAnalyzer(Structure.from_spacegroup(
        'R-3m', Lattice.hexagonal(4.546, 11.862), ['Bi'], [[0, 0, 0.2341]])).get_primitive_standard_structure()
    mono_c = SpacegroupAnalyzer(Structure.from_spacegroup(
        'C2/m', Lattice.monoclinic(5.1, 3.4, 4.7, 103.0), ['Ti', 'B'],
        [[0.1, 0, 0.3], [0.35, 0, 0.8]])).find_primitive()
    ortho_a = Structure(Lattice.orthorhombic(3.1, 4.4, 5.3), ['Ti', 'Ti', 'B', 'B'],
                        [[0, 0, 0], [0, 0.5, 0.5], [0.3, 0.1, 0.2], [0.3, 0.6, 0.7]]).get_primitive_structure()
    mono_p = Structure(Lattice.monoclinic(3.3, 4.1, 5.6, 98.0), ['Nb', 'B'], [[0, 0, 0], [0.3, 0.2, 0.7]])

    def rotated(s, R):
        return Structure(Lattice(s.lattice.matrix @ np.asarray(R).T), s.species, s.frac_coords)
    # mono_c has its unique axis along y (ibrav -13 without rotation); turned 90 deg about x it lies
    # along z (ibrav 13 without rotation); at an arbitrary orientation every fit needs a rotation
    c1, s1, c2, s2 = np.cos(0.3), np.sin(0.3), np.cos(0.7), np.sin(0.7)
    mono_c_axis_z = rotated(mono_c, [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    mono_c_arbitrary = rotated(mono_c, np.array([[c1, -s1, 0], [s1, c1, 0], [0, 0, 1]]) @
                               np.array([[1, 0, 0], [0, c2, -s2], [0, s2, c2]]))
    structs = {'nb': nb_structure(), 'ti_omega': ti_omega_structure(), 'mgb2': mgb2_structure(),
               'mgb2_gamma60': hex60, 'labi3': labi3_structure(), 'triclinic': triclinic_structure(),
               'bcc_conventional': bcc_conv, 'fcc_primitive': fcc_prim, 'bi_rhombohedral': bi_rhombo,
               'monoclinic_c_primitive': mono_c, 'orthorhombic_a_primitive': ortho_a,
               'monoclinic_p': mono_p, 'monoclinic_c_axis_z': mono_c_axis_z,
               'monoclinic_c_arbitrary': mono_c_arbitrary}
    for name, s in structs.items():
        cell = ctx.call(f'{name}.auto', qe_cell, s)
        if cell is not None:
            ctx.rec(f'{name}.auto.summary', qe_cell_summary(cell))
            again = qe_cell(cell.structure)
            ctx.rec(f'{name}.idempotent', again.is_identity and again.ibrav == cell.ibrav and all(
                abs(again.celldm[k] - v) < 1e-9 * max(1.0, abs(v)) for k, v in cell.celldm.items()))
            same = np.allclose(cell.M @ s.lattice.matrix @ cell.rotation.T, cell.structure.lattice.matrix,
                               atol=1e-8)
            ctx.rec(f'{name}.same_crystal_rotated', bool(same and abs(np.linalg.det(cell.rotation) - 1) < 1e-9))

    # close to, but not exactly, hexagonal
    near_hex = Structure(Lattice.from_parameters(3.086, 3.086, 3.524, 90, 90, 119.9), ['Mg'], [[0, 0, 0]])
    ctx.call('near_hex.auto', qe_cell, near_hex)
    sym = qe_cell(near_hex, symmetrize=True)
    if sym is not None:
        ctx.rec('near_hex.symmetrize.summary', qe_cell_summary(sym))
        ctx.rec('near_hex.symmetrize.volume_kept',
                bool(abs(sym.structure.volume - near_hex.volume) < 1e-9 * near_hex.volume))
    ctx.call('near_hex.ibrav14', lambda: qe_cell_summary(qe_cell(near_hex, {'ibrav': 14})))

    # explicit ibrav / celldm
    a, c = 3.086, 3.524
    explicit = {'ibrav6_on_cubic': (structs['labi3'], {'ibrav': 6}),
                'ibrav4_hand_celldm': (structs['mgb2'], {'ibrav': 4, 'celldm(1)': a * 1.88973, 'celldm(3)': c / a}),
                'ibrav4_hand_celldm_gamma60': (hex60, {'ibrav': 4, 'celldm(1)': a * 1.88973, 'celldm(3)': c / a}),
                'ibrav4_A_C': (structs['mgb2'], {'ibrav': 4, 'A': a, 'C': c}),
                'ibrav4_strained_celldm': (structs['mgb2'], {'ibrav': 4, 'celldm(1)': 1.02 * a / BOHR_TO_ANGSTROM, 'celldm(3)': c / a}),
                'ibrav4_wrong_shape': (structs['mgb2'], {'ibrav': 4, 'celldm(1)': 6.0, 'celldm(3)': 3.0}),
                'ibrav2_on_bcc': (structs['nb'], {'ibrav': 2}),
                'ibrav-13_on_monoclinic_c': (mono_c, {'ibrav': -13}),
                'ibrav13_on_monoclinic_c': (mono_c, {'ibrav': 13}),
                'ibrav13_on_monoclinic_c_axis_z': (mono_c_axis_z, {'ibrav': 13}),
                'ibrav0': (structs['mgb2'], {'ibrav': 0}),
                'celldm_without_ibrav': (structs['mgb2'], {'celldm(1)': 5.0}),
                'ibrav_99': (structs['mgb2'], {'ibrav': 99})}
    for name, (s, system) in explicit.items():
        ctx.call(f'explicit.{name}', lambda s=s, system=system: qe_cell_summary(qe_cell(s, system)))

    # conversions with a non-identity basis change
    cell = qe_cell(structs['nb'])
    ctx.rec('nb.kpoints_to_qe', cell.kpoints(NB_PATH_TEX['path_kpoints']))
    for grid, shift in [((6, 6, 6), (0, 0, 0)), ((6, 6, 6), (1, 1, 1)), ((4, 4, 2), (0, 0, 0))]:
        ctx.call(f'nb.grid.{grid}.{shift}', cell.grid, grid, shift)
    hcell = qe_cell(hex60)
    ctx.rec('mgb2_gamma60.frac_to_qe', hcell.frac_coords(hex60.frac_coords))
    for grid, shift in [((9, 9, 3), (0, 0, 0)), ((9, 9, 3), (1, 1, 1)), ((9, 6, 3), (0, 0, 0))]:
        ctx.call(f'mgb2_gamma60.grid.{grid}.{shift}', hcell.grid, grid, shift)
    ctx.call('grid.permutation', convert_mp_grid, (4, 6, 8), (1, 0, 1), [[0, 1, 0], [0, 0, 1], [1, 0, 0]])


@case
def util_energy(ctx):
    from elphonpy.util import conv_thresh, get_total_energy
    scf = ctx.fixture('nb/Nb_scf.out')
    ctx.call('get_total_energy', get_total_energy, scf)
    s = nb_structure()
    params = [40, 50, 60, 70, 80]
    ctx.call('conv_thresh.converges', conv_thresh, s, params,
             [-100.0, -100.01, -100.0101, -100.010101, -100.0101011], thresh=1e-5)
    ctx.call('conv_thresh.never', conv_thresh, s, params, [-100.0, -101.0, -102.0, -103.0, -104.0])


# --------------------------------------------------------------------------
# Cases: input generation
# --------------------------------------------------------------------------

@case
def nb_relax(ctx):
    from elphonpy.pw import relax_input_gen
    d = nb_dicts()
    ctx.call('relax_input_gen', relax_input_gen, 'Nb', nb_structure(), pseudos(), d['relax'],
             workdir='60_GPa/relax')
    ctx.rec('dict_after.relax', d['relax'])


@case
def nb_phonons(ctx):
    from elphonpy.bands import get_custom_kpath
    from elphonpy.ph import matdyn, phonon_input_gen, q2r
    d = nb_dicts()
    s = nb_structure()
    ctx.call('phonon_input_gen', phonon_input_gen, 'Nb', s, pseudos(), param_dict_scf=d['scf'],
             param_dict_ph=d['ph'], workdir='phonons')
    ctx.rec('dict_after.scf', d['scf'])
    ctx.rec('dict_after.ph', d['ph'])
    fc = ctx.call('q2r', q2r, 'Nb', [6, 6, 6], workdir='phonons')
    kpath = ctx.call('get_custom_kpath', get_custom_kpath, s, symbol_kpoints_dict=copy.deepcopy(NB_PATH_TEX),
                     line_density=50, filpath='kpath.json')
    ctx.call('matdyn', matdyn, 'Nb', structure=s, fc_file_str=fc,
             kpath_dict=kpath, workdir='phonons')


@case
def nb_bands(ctx):
    from elphonpy.bands import bands_input_gen, get_custom_kpath
    d = nb_dicts()
    s = nb_structure()
    kpath = ctx.call('get_custom_kpath', get_custom_kpath, s, copy.deepcopy(NB_PATH_TEX),
                     line_density=101, filpath='kpath.json')
    ctx.call('bands_input_gen', bands_input_gen, 'Nb', s, pseudos(), param_dict_scf=d['scf'],
             param_dict_bands=d['bands'], kpath_dict=kpath, workdir='bands')
    ctx.rec('dict_after.scf', d['scf'])
    ctx.rec('dict_after.bands', d['bands'])

    # ecutrho omitted: an error (cutoffs always come from the dicts)
    d2 = nb_dicts()
    for key in ('scf', 'bands'):
        d2[key]['system'].pop('ecutrho')
    ctx.call('bands_input_gen.no_ecutrho', bands_input_gen, 'Nb', s, pseudos(), param_dict_scf=d2['scf'],
             param_dict_bands=d2['bands'], kpath_dict=kpath,
             workdir='bands_auto_ecutrho')


@case
def nb_epw(ctx):
    from elphonpy.bands import get_custom_kpath, get_fermi_e
    from elphonpy.epw import epw_input_gen
    scf_out = ctx.fixture('nb/Nb_scf.out')
    fermi_e = ctx.call('get_fermi_e', get_fermi_e, scf_out)
    s = nb_structure()
    for workdir, path, coarse in (('epw', NB_PATH_TEX, False), ('epw_coarse', NB_PATH_PLAIN, True)):
        d = nb_dicts(fermi_e)
        kpath = ctx.call(f'{workdir}.get_custom_kpath', get_custom_kpath, s, copy.deepcopy(path),
                         line_density=101, filpath=f'{workdir}_kpath.json')
        ctx.call(f'{workdir}.epw_input_gen', epw_input_gen, 'Nb', s, pseudos(), d['scf'], d['nscf'],
                 d['epw'], kpath, wannier_plot=True, workdir=workdir, coarse_only=coarse)
        for key in ('scf', 'nscf', 'epw'):
            ctx.rec(f'{workdir}.dict_after.{key}', d[key])


@case
def epw_input_checks(ctx):
    from elphonpy.bands import get_custom_kpath
    from elphonpy.epw import epw_input_gen, epw_wdata
    s = nb_structure()
    kpath = get_custom_kpath(s, copy.deepcopy(NB_PATH_PLAIN), line_density=20, filpath='kpath.json')
    # string values in wannier_data go into the quoted wdata line without quotes of their own
    ctx.call('wdata.string_value', epw_wdata,
             {'wannier_data': {'bands_plot_format': 'gnuplot', 'guiding_centres': True}}, False, kpath)
    # a missing k/q grid raises before anything is written
    d = nb_dicts()
    del d['epw']['kq_grids']['q_fine']
    ctx.call('missing_grid', epw_input_gen, 'Nb', s, pseudos(), d['scf'], d['nscf'], d['epw'], kpath,
             workdir='epw_missing')
    ctx.rec('missing_grid.workdir_created', os.path.exists('epw_missing'))
    # an unused k/q grid key warns; the files are written as usual
    d = nb_dicts()
    d['epw']['kq_grids']['kfine'] = [10, 10, 10]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ctx.call('unknown_grid', epw_input_gen, 'Nb', s, pseudos(), d['scf'], d['nscf'], d['epw'], kpath,
                 workdir='epw_unknown', coarse_only=True)
    ctx.rec('unknown_grid.warnings', [str(w.message) for w in caught if 'kq_grids' in str(w.message)])
    ctx.rec('unknown_grid.files', sorted(os.listdir('epw_unknown')))


def read_epw_grids(path):
    """{'nk': [..], 'nq': [..], 'nkf': [..], 'nqf': [..]} from an EPW input file."""
    out = {}
    for key, i, n in re.findall(r'^\s*(nkf?|nqf?)([123]) = (\d+)$', Path(path).read_text(), re.M):
        out.setdefault(key, [0, 0, 0])[int(i) - 1] = int(n)
    return out


@case
def epw_two_stage(ctx):
    """epw_base_input_gen (stage 1) and epw_fine_input_gen (stage 2)."""
    from elphonpy.bands import get_custom_kpath
    from elphonpy.epw import epw_fine_input_gen, epw_base_input_gen
    from elphonpy.pw import resolve_cell

    def caught_call(key, fn, *args, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ctx.call(key, fn, *args, **kwargs)
        ctx.rec(f'{key}.warnings', [str(w.message) for w in caught if w.filename == __file__])

    # Nb, notebook dicts: elph = False becomes True, a2f = True warns, the caller's dict is not modified
    s = nb_structure()
    d = nb_dicts()
    kpath = get_custom_kpath(s, copy.deepcopy(NB_PATH_PLAIN), line_density=20, filpath='nb_kpath.json')
    qpath = get_custom_kpath(s, copy.deepcopy(NB_PATH_PLAIN), line_density=5, filpath='nb_qpath.json')
    before = copy.deepcopy(d['epw'])
    caught_call('nb.stage1', epw_base_input_gen, 'Nb', s, pseudos(), d['scf'], d['nscf'], d['epw'], kpath, qpath,
                workdir='nb')
    ctx.rec('nb.stage1.dict_unchanged', d['epw'] == before)
    fine = copy.deepcopy(d['epw'])
    fine['inputepw'].update({'a2f': True, 'degaussw': 0.1})
    caught_call('nb.stage2', epw_fine_input_gen, 'Nb', s, d['scf'], fine, workdir='nb')
    caught_call('nb.stage2.label', epw_fine_input_gen, 'Nb', s, d['scf'], fine, label='dw0.1', workdir='nb')
    caught_call('nb.stage2.filqf', epw_fine_input_gen, 'Nb', s, d['scf'],
                {**fine, 'inputepw': {**fine['inputepw'], 'filqf': 'path_q.txt'}}, label='filqf', workdir='nb')
    ctx.rec('nb.stage2.dict_unchanged', fine['inputepw']['wannierize'] is True and fine['inputepw']['epwwrite'] is True)
    ctx.rec('nb.files', sorted(os.listdir('nb')))

    # filqf given by the user is replaced (warning); missing grids raise before anything is written
    e = copy.deepcopy(d['epw'])
    e['inputepw']['a2f'] = False
    e['inputepw']['filqf'] = 'mine.txt'
    del e['kq_grids']['q_fine']  # not needed in stage 1
    caught_call('nb.stage1.filqf', epw_base_input_gen, 'Nb', s, pseudos(), d['scf'], d['nscf'], e, kpath, qpath,
                workdir='nb_filqf')
    ctx.rec('nb.stage1.filqf.line', [l.strip() for l in Path('nb_filqf/Nb_epw_base.in').read_text().splitlines()
                                      if l.strip().startswith('filqf')])
    e = copy.deepcopy(d['epw'])
    del e['kq_grids']['k_fine']
    caught_call('nb.stage1.missing', epw_base_input_gen, 'Nb', s, pseudos(), d['scf'], d['nscf'], e, kpath, qpath,
                workdir='nb_missing1')
    caught_call('nb.stage2.missing', epw_fine_input_gen, 'Nb', s, d['scf'], e, workdir='nb_missing2')
    ctx.rec('nb.missing.dirs_created', [os.path.exists('nb_missing1'), os.path.exists('nb_missing2')])

    # lattices whose QE basis differs: q-path and grids are converted
    pd_ = pseudos()
    for name, s, path in basis_change_structures():
        cell = resolve_cell(s, {'system': {}})
        scf = minimal_dicts(name, (6, 6, 6), ecutwfc=40.0, ecutrho=320.0)
        nscf = minimal_dicts(name, (3, 3, 3), ecutwfc=40.0, ecutrho=320.0, nbnd=12)
        nscf['control']['calculation'] = 'nscf'
        epw = {'inputepw': {'prefix': name.lower(), 'nbndsub': 4, 'phonselfen': True},
               'wannier_data': {'dis_win_max': 30.0},
               'kq_grids': {'k_coarse': [3, 3, 3], 'q_coarse': [3, 3, 3], 'k_fine': [12, 12, 12], 'q_fine': [6, 6, 4]}}
        kp = get_custom_kpath(s, copy.deepcopy(path), line_density=20, filpath=f'{name}_kpath.json')
        qp = get_custom_kpath(s, copy.deepcopy(path), line_density=6, filpath=f'{name}_qpath.json')
        caught_call(f'{name}.stage1', epw_base_input_gen, name, s, pd_, scf, nscf, epw, kp, qp, workdir=name)
        lines = Path(f'{name}/{name}_qpath.txt').read_text().splitlines()
        pts = [[float(x) for x in l.split()[:3]] for l in lines[1:]]
        ctx.rec(f'{name}.qpath.count', [lines[0], len(qp['kpoints'])])
        ctx.rec(f'{name}.qpath_rotated', kpoints_match(qp['kpoints'], s, pts, cell.structure, cell))
        caught_call(f'{name}.stage2', epw_fine_input_gen, name, s, scf, epw, workdir=name)
        g1 = read_epw_grids(f'{name}/{name}_epw_base.in')
        g2 = read_epw_grids(f'{name}/{name}_epw_fine.in')
        ctx.rec(f'{name}.grids', {'stage1': g1, 'stage2': g2})
        for key, grid in (('k_fine', 'nkf'), ('q_fine', 'nqf')):
            ctx.rec(f'{name}.stage2.{key}_same_kset',
                    same_kset(mp_points(epw['kq_grids'][key], (0, 0, 0)), s, mp_points(g2[grid], (0, 0, 0)),
                              cell.structure, cell))


@case
def ti_omega_inputs(ctx):
    from elphonpy.bands import bands_input_gen, get_custom_kpath
    from elphonpy.ph import phonon_input_gen
    from elphonpy.proj import proj_input_gen
    from elphonpy.pw import nscf_input_gen, relax_input_gen, scf_input_gen
    s = ti_omega_structure()
    pd_ = pseudos()

    d = ti_dicts()
    ctx.call('relax_input_gen', relax_input_gen, 'Ti', s, pd_, d['relax'], workdir='100_GPa/relax')
    ctx.call('scf_input_gen', scf_input_gen, 'Ti', s, pd_, d['scf'], workdir='scf')
    ctx.call('nscf_input_gen.automatic', nscf_input_gen, 'Ti', s, pd_, d['nscf_auto'], workdir='nscf_auto')
    for key in ('relax', 'scf', 'nscf_auto'):
        ctx.rec(f'dict_after.{key}', d[key])

    d = ti_dicts()
    ctx.call('proj_input_gen', proj_input_gen, 'Ti', s, pd_, d['scf'], d['nscf_auto'], d['proj'], workdir='pdos')

    d = ti_dicts()
    ctx.call('phonon_input_gen', phonon_input_gen, 'Ti', s, pd_, param_dict_scf=d['scf'],
             param_dict_ph=d['ph'], workdir='phonons')

    d = ti_dicts()
    kpath = ctx.call('get_custom_kpath', get_custom_kpath, s, symbol_kpoints_dict=copy.deepcopy(HEX_PATH_TEX),
                     line_density=101, filpath='kpath.json')
    ctx.call('bands_input_gen', bands_input_gen, 'Ti', s, pd_, param_dict_scf=d['scf'],
             param_dict_bands=d['bands'], kpath_dict=kpath, workdir='bands')


@case
def mgb2_auto_inputs(ctx):
    """Two species, no ibrav: automatic ibrav; missing cutoffs are an error."""
    from elphonpy.pw import nscf_input_gen, scf_input_gen
    s = mgb2_structure()
    pd_ = pseudos()

    scf = minimal_dicts('MgB2', (12, 12, 10))
    scf['kpoint_shift'] = (1, 1, 1)
    ctx.call('scf_input_gen.no_cutoffs', scf_input_gen, 'MgB2', s, pd_, scf, workdir='scf_no_cutoffs')
    scf['system'].update(ecutwfc=70.0, ecutrho=462.0)
    ctx.call('scf_input_gen', scf_input_gen, 'MgB2', s, pd_, scf, workdir='scf')
    ctx.rec('dict_after.scf', scf)

    nscf = minimal_dicts('MgB2', (4, 4, 3), nbnd=20, ecutwfc=70.0, ecutrho=462.0)
    nscf['control']['calculation'] = 'nscf'
    nscf['kpoint_shift'] = (1, 1, 1)
    ctx.call('nscf_input_gen.explicit', nscf_input_gen, 'MgB2', s, pd_, nscf, workdir='nscf')
    ctx.rec('dict_after.nscf', nscf)

    # NbB2, only ecutwfc given: an error naming the pseudopotentials and their types
    nbb2 = Structure(Lattice.hexagonal(3.11, 3.27), ['Nb', 'B', 'B'],
                     [[0, 0, 0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])
    scf = minimal_dicts('NbB2', (12, 12, 12), ecutwfc=47)
    ctx.call('scf_input_gen.nbb2', scf_input_gen, 'NbB2', nbb2, pd_, scf, workdir='scf_nbb2')
    ctx.rec('dict_after.scf_nbb2', scf)


def read_pw_in(path):
    """ibrav/celldm or CELL_PARAMETERS, species and crystal positions, and K_POINTS of a pw.x input."""
    text = Path(path).read_text()
    sysvals = dict(re.findall(r'^\s*(ibrav|celldm\(\d\))\s*=\s*([-\d.eEdD+]+)', text, re.M))
    ibrav = int(sysvals.get('ibrav', 0))
    celldm = [float(sysvals.get(f'celldm({i})', '0').replace('d', 'e')) for i in range(1, 7)]
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith('ATOMIC_POSITIONS'))
    species, frac = [], []
    for l in lines[i + 1:]:
        parts = l.split()
        if len(parts) != 4 or l.startswith('K_POINTS'):
            break
        species.append(re.match(r'[A-Z][a-z]?', parts[0]).group(0))
        frac.append([float(x) for x in parts[1:]])
    if ibrav == 0:
        j = next(k for k, l in enumerate(lines) if l.startswith('CELL_PARAMETERS'))
        matrix = np.array([[float(x) for x in lines[j + m].split()] for m in (1, 2, 3)])
    else:
        from elphonpy.cell import latgen, BOHR_TO_ANGSTROM
        matrix = latgen(ibrav, celldm) * BOHR_TO_ANGSTROM
    j = next(k for k, l in enumerate(lines) if l.startswith('K_POINTS'))
    mode = lines[j].split()[1]
    if mode == 'automatic':
        kp = [int(x) for x in lines[j + 1].split()]
    else:
        n = int(lines[j + 1].split()[0])
        kp = np.array([[float(x) for x in lines[j + 2 + m].split()[:3]] for m in range(n)])
    return {'ibrav': ibrav, 'structure': Structure(Lattice(matrix), species, frac), 'kmode': mode, 'k': kp}


def same_crystal(a, b):
    """True if the structures are the same crystal up to a rotation (same cell, same atoms)."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(ltol=1e-4, stol=1e-4, angle_tol=1e-3, primitive_cell=False, scale=False,
                          attempt_supercell=False)
    return bool(len(a) == len(b) and sm.fit(a, b))


def kpoints_match(k_user, structure, k_qe, qe_structure, cell):
    """Crystal k-points of the input structure, rotated into QE's frame, equal QE's k-points."""
    cart_user = np.asarray(k_user) @ structure.lattice.reciprocal_lattice.matrix
    cart_qe = np.asarray(k_qe) @ qe_structure.lattice.reciprocal_lattice.matrix
    return bool(np.allclose(cart_user @ cell.rotation.T, cart_qe, atol=1e-6))


def mp_points(grid, shift):
    n = np.array(grid)
    pts = np.array([[(i + shift[0] / 2) / n[0], (j + shift[1] / 2) / n[1], (k + shift[2] / 2) / n[2]]
                    for i in range(n[0]) for j in range(n[1]) for k in range(n[2])])
    return pts


def same_kset(k_user, structure, k_qe, qe_structure, cell):
    """Two k-point sets (crystal coords) are the same set modulo reciprocal lattice vectors."""
    to_qe = np.asarray(k_user) @ cell.M.T  # crystal coordinates of the user's points in QE's basis
    a = np.round((to_qe % 1.0) * 1e6) % 1e6
    b = np.round((np.asarray(k_qe) % 1.0) * 1e6) % 1e6
    return bool(sorted(map(tuple, a)) == sorted(map(tuple, b)))


def read_matdyn_q(path):
    lines = Path(path).read_text().splitlines()
    i = lines.index('/')
    n = int(lines[i + 1])
    return [[float(x) for x in l.split()[:3]] for l in lines[i + 2:i + 2 + n]]


def basis_change_structures():
    """(name, structure, k-path) for lattices whose QE basis differs from the structure's (M != identity)."""
    hex60 = Structure(Lattice.from_parameters(3.086, 3.086, 3.524, 90, 90, 60), ['Mg', 'B', 'B'],
                      [[0, 0, 0], [1 / 3, 1 / 3, 0.5], [2 / 3, 2 / 3, 0.5]])
    mono_c = SpacegroupAnalyzer(Structure.from_spacegroup(
        'C2/m', Lattice.monoclinic(5.1, 3.4, 4.7, 103.0), ['Nb', 'B'],
        [[0.1, 0, 0.3], [0.35, 0, 0.8]])).find_primitive()
    return [('mgb2_gamma60', hex60, {'path_symbols': ['G', 'M', 'K', 'G', 'A'],
                                     'path_kpoints': [[0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0],
                                                      [0, 0, 0], [0, 0, 0.5]]}),
            ('monoclinic_c', mono_c, {'path_symbols': ['G', 'Y', 'Z'],
                                      'path_kpoints': [[0, 0, 0], [0.5, 0.5, 0], [0, 0, 0.5]]})]


@case
def basis_change_inputs(ctx):
    """Generators with a change of basis (M != identity) or a k-path in another basis, checked end to end."""
    from elphonpy.pw import scf_input_gen, nscf_input_gen, resolve_cell
    from elphonpy.bands import bands_input_gen, get_custom_kpath, get_simple_kpath
    from elphonpy.ph import phonon_input_gen, matdyn
    from elphonpy.epw import epw_input_gen
    pd_ = pseudos()

    for name, s, path in basis_change_structures():
        cell = resolve_cell(s, {'system': {}})
        ctx.rec(f'{name}.cell', qe_cell_summary(cell))
        scf = minimal_dicts(name, (6, 6, 6), ecutwfc=40.0, ecutrho=320.0)
        scf['kpoint_shift'] = (1, 1, 1)
        ctx.call(f'{name}.scf', scf_input_gen, name, s, pd_, scf, workdir=f'{name}/scf')
        w = read_pw_in(f'{name}/scf/{name}_scf.in')
        ctx.rec(f'{name}.scf.same_crystal', same_crystal(w['structure'], s))
        ctx.rec(f'{name}.scf.grid', w['k'])
        ctx.rec(f'{name}.scf.same_kset', same_kset(mp_points((6, 6, 6), (1, 1, 1)), s,
                                                   mp_points(w['k'][:3], w['k'][3:]), w['structure'], cell))
        nscf = minimal_dicts(name, (3, 3, 3), ecutwfc=40.0, ecutrho=320.0, nbnd=12)
        nscf['control']['calculation'] = 'nscf'
        ctx.call(f'{name}.nscf', nscf_input_gen, name, s, pd_, nscf, workdir=f'{name}/nscf')
        w = read_pw_in(f'{name}/nscf/{name}_nscf.in')
        ctx.rec(f'{name}.nscf.same_kset', same_kset(mp_points((3, 3, 3), (0, 0, 0)), s, w['k'], w['structure'], cell))

        kp = get_custom_kpath(s, copy.deepcopy(path), line_density=20, filpath=f'{name}_kpath.json')
        bands = minimal_dicts(name, (6, 6, 6), ecutwfc=40.0, ecutrho=320.0, nbnd=12)
        bands['control']['calculation'] = 'bands'
        bands.pop('kpoint_grid')
        ctx.call(f'{name}.bands', bands_input_gen, name, s, pd_, minimal_dicts(name, (6, 6, 6), ecutwfc=40.0, ecutrho=320.0),
                 bands, kp, workdir=f'{name}/bands')
        w = read_pw_in(f'{name}/bands/{name}_bands.in')
        ctx.rec(f'{name}.bands.same_crystal', same_crystal(w['structure'], s))
        ctx.rec(f'{name}.bands.kpath_rotated', kpoints_match(kp['kpoints'], s, w['k'], w['structure'], cell))

        ph = {'inputph': {'tr2_ph': 1e-14, 'ldisp': True, 'nq1': 3, 'nq2': 3, 'nq3': 2}}
        ctx.call(f'{name}.phonons', phonon_input_gen, name, s, pd_, minimal_dicts(name, (6, 6, 6), ecutwfc=40.0, ecutrho=320.0),
                 ph, workdir=f'{name}/phonons')
        ctx.rec(f'{name}.ph.in', Path(f'{name}/phonons/{name}_ph.in').read_text())
        ctx.call(f'{name}.matdyn.no_dict_no_fc', matdyn, name, s, kp, "'x.332.fc'", workdir=f'{name}/phonons')
        ctx.call(f'{name}.matdyn.dict', matdyn, name, s, kp, "'x.332.fc'", workdir=f'{name}/phonons',
                 param_dict_scf={'system': {}})
        qe = read_matdyn_q(f'{name}/phonons/matdyn.in')
        ctx.rec(f'{name}.matdyn.qpath_rotated', kpoints_match(kp['kpoints'], s, qe, cell.structure, cell))
        # the force-constants header written by q2r.x gives the same cell
        with open(f'{name}/phonons/x.332.fc', 'w') as f:
            cd = [cell.celldm.get(f'celldm({i})', 0.0) for i in range(1, 7)]
            f.write(f'  2    {len(s)}  {cell.ibrav}' + ''.join(f'{v:11.7f}' for v in cd) + '\n')
        ctx.call(f'{name}.matdyn.fc_header', matdyn, name, s, kp, "'x.332.fc'", workdir=f'{name}/phonons')
        qe2 = read_matdyn_q(f'{name}/phonons/matdyn.in')
        ctx.rec(f'{name}.matdyn.fc_header_same', bool(np.allclose(qe, qe2)))

        epw = {'inputepw': {'prefix': name.lower(), 'nbndsub': 4},
               'wannier_data': {'dis_win_max': 30.0},
               'kq_grids': {'k_coarse': [3, 3, 3], 'q_coarse': [3, 3, 3], 'k_fine': [12, 12, 12], 'q_fine': [6, 6, 6]}}
        nscf_e = minimal_dicts(name, (3, 3, 3), ecutwfc=40.0, ecutrho=320.0, nbnd=12)
        nscf_e['control']['calculation'] = 'nscf'
        ctx.call(f'{name}.epw', epw_input_gen, name, s, pd_, minimal_dicts(name, (6, 6, 6), ecutwfc=40.0, ecutrho=320.0),
                 nscf_e, epw, kp, workdir=f'{name}/epw', coarse_only=True)
        text = Path(f'{name}/epw/{name}_epw_wann_coarse.in').read_text()
        pts = [[float(x) for x in m] for m in re.findall(r"'\w+ ([-\d.e]+) ([-\d.e]+) ([-\d.e]+) \w+", text)]
        ctx.rec(f'{name}.epw.wannier_path_rotated', kpoints_match([kp['path_kpoints'][i] for i in range(len(pts))],
                                                                s, pts, cell.structure, cell))
        ctx.call(f'{name}.epw.different_cells', epw_input_gen, name, s, pd_,
                 minimal_dicts(name, (6, 6, 6), ecutwfc=40.0, ecutrho=320.0),
                 {**nscf_e, 'system': {**nscf_e['system'], 'ibrav': 0}}, epw, kp, workdir=f'{name}/epw_bad')

    # Nb with SeeK-path's k-path: its basis is not the structure's, even though M = identity
    s = nb_structure()
    cell = resolve_cell(s, {'system': {}})
    kp = get_simple_kpath(s, line_density=20, filpath='nb_simple.json')
    bands = minimal_dicts('Nb', (6, 6, 6), ecutwfc=40.0, ecutrho=320.0, nbnd=12)
    bands['control']['calculation'] = 'bands'
    ctx.call('nb_seekpath.bands', bands_input_gen, 'Nb', s, pd_, minimal_dicts('Nb', (6, 6, 6), ecutwfc=40.0, ecutrho=320.0),
             bands, kp, workdir='nb_seekpath')
    w = read_pw_in('nb_seekpath/Nb_bands.in')
    from elphonpy.cell import kpath_basis
    k_user = np.asarray(kp['kpoints']) @ kpath_basis(kp, s.lattice.matrix)
    ctx.rec('nb_seekpath.kpath_rotated', kpoints_match(k_user, s, w['k'], w['structure'], cell))
    # the same path in the structure's own basis, written with ibrav = 0, gives the same Cartesian points
    bands0 = copy.deepcopy(bands); bands0['system']['ibrav'] = 0
    scf0 = minimal_dicts('Nb', (6, 6, 6), ecutwfc=40.0, ecutrho=320.0, ibrav=0)
    ctx.call('nb_seekpath.bands_ibrav0', bands_input_gen, 'Nb', s, pd_, scf0, bands0, kp, workdir='nb_seekpath0')
    w0 = read_pw_in('nb_seekpath0/Nb_bands.in')
    ctx.rec('nb_seekpath.ibrav0_in_structure_basis', bool(np.allclose(w0['k'], k_user, atol=1e-7)))


def pseudo_summary(chosen):
    return {el: {'filename': p.filename, 'folder': os.path.relpath(p.folder), 'z_valence': p.z_valence,
                 'pseudo_type': p.pseudo_type, 'functional': p.functional, 'relativistic': p.relativistic}
            for el, p in chosen.items()}


@case
def pseudo_location(ctx):
    """Pseudopotentials given as a folder or a list of UPF files; pseudo_dir written relative to the workdir."""
    import shutil
    from elphonpy.pseudo import find_pseudos, get_num_valence, read_upf
    from elphonpy.pw import scf_input_gen
    # a project folder (as in the notebooks) and a library folder with several files per element
    shutil.copytree(FIX / 'pseudo', 'project/pseudo')
    os.makedirs('library')
    for f in (FIX / 'pseudo_extra').iterdir():
        shutil.copy(f, 'library')
    shutil.copy(FIX / 'pseudo' / 'B.pbe-n-kjpaw_psl.1.0.0.UPF', 'library')
    os.makedirs('mixed')
    shutil.copy(FIX / 'pseudo_extra' / 'nb_lda_v1.uspp.F.UPF', 'mixed')
    shutil.copy(FIX / 'pseudo' / 'B.pbe-n-kjpaw_psl.1.0.0.UPF', 'mixed')

    mgb2, nb = mgb2_structure(), nb_structure()
    nbb2 = Structure(Lattice.hexagonal(3.11, 3.27), ['Nb', 'B', 'B'],
                     [[0, 0, 0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])
    for f in sorted(os.listdir('library')):
        ctx.rec(f'read_upf.{f}', pseudo_summary({'x': read_upf(f'library/{f}')})['x'])
    ctx.rec('find.folder', pseudo_summary(find_pseudos(mgb2, 'project/pseudo')))
    ctx.rec('find.folder_trailing_slash', pseudo_summary(find_pseudos(mgb2, 'project/pseudo/')))
    ctx.rec('find.list', pseudo_summary(find_pseudos(nbb2, ['library/nb_pbe_v1.uspp.F.UPF',
                                                             'library/B.pbe-n-kjpaw_psl.1.0.0.UPF'])))
    ctx.call('find.several_for_one_element', find_pseudos, nbb2, 'library')
    ctx.call('find.element_missing', find_pseudos, mgb2, 'library')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ctx.rec('find.mixed_functionals', pseudo_summary(find_pseudos(nbb2, 'mixed')))
    ctx.rec('find.mixed_functionals.warnings', [str(w.message) for w in caught])
    ctx.call('find.different_folders', find_pseudos, nbb2, ['library/Nb.upf', 'project/pseudo/B.pbe-n-kjpaw_psl.1.0.0.UPF'])
    ctx.call('find.folder_missing', find_pseudos, nb, 'no_such_folder')
    ctx.call('find.old_pseudo_dict', find_pseudos, nb, {'Nb': {'pseudo': 'Nb.upf', 'ecutwfc [Ry]': 47}})
    ctx.call('get_num_valence.mgb2', get_num_valence, mgb2, 'project/pseudo')

    def pseudo_lines(path):
        text = Path(path).read_text()
        return [l.strip() for l in text.splitlines() if 'pseudo_dir' in l] + \
               [l.strip() for l in text.split('ATOMIC_SPECIES')[1].split('ATOMIC_POSITIONS')[0].splitlines() if l.strip()]

    scf = minimal_dicts('MgB2', (6, 6, 6), ecutwfc=70.0, ecutrho=462.0)
    for label, workdir in (('nested', 'project/30_GPa/scf'), ('beside', 'project/scf'), ('here', '.')):
        ctx.call(f'scf.{label}', scf_input_gen, 'MgB2', mgb2, 'project/pseudo', copy.deepcopy(scf), workdir=workdir)
        ctx.rec(f'scf.{label}.lines', pseudo_lines(f'{workdir}/MgB2_scf.in'))
    # absolute workdir and pseudo folder: still written relative
    ctx.call('scf.absolute', scf_input_gen, 'MgB2', mgb2, os.path.abspath('project/pseudo'), copy.deepcopy(scf),
             workdir=os.path.abspath('project/abs/scf'))
    ctx.rec('scf.absolute.lines', pseudo_lines('project/abs/scf/MgB2_scf.in'))
    # an explicit pseudo_dir wins; a warning if the files are not there as seen from the workdir
    for label, given in (('explicit_right', '../pseudo/'), ('explicit_wrong', '../../pseudo/')):
        d = copy.deepcopy(scf)
        d['control']['pseudo_dir'] = given
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ctx.call(f'scf.{label}', scf_input_gen, 'MgB2', mgb2, 'project/pseudo', d, workdir=f'project/{label}')
        ctx.rec(f'scf.{label}.warnings', [str(w.message) for w in caught])
        ctx.rec(f'scf.{label}.lines', pseudo_lines(f'project/{label}/MgB2_scf.in'))
    ctx.rec('dict_unchanged', scf)
    for missing in ('ecutwfc', 'ecutrho'):
        d = copy.deepcopy(scf)
        d['system'].pop(missing)
        ctx.call(f'scf.no_{missing}', scf_input_gen, 'MgB2', mgb2, 'project/pseudo', d, workdir='project/no_cut')


@case
def labi3_auto_inputs(ctx):
    from elphonpy.pw import scf_input_gen
    scf = minimal_dicts('LaBi3', (10, 10, 10), ecutwfc=75, ecutrho=537)
    ctx.call('scf_input_gen', scf_input_gen, 'LaBi3', labi3_structure(), pseudos(), scf, workdir='scf')
    ctx.rec('dict_after.scf', scf)


@case
def pwinput(ctx):
    from elphonpy.pw import PWInput, scf_input_gen
    s = ti_omega_structure()
    d = ti_dicts()
    scf_input_gen('Ti', s, pseudos(), d['scf'], workdir='scf')
    parsed = ctx.call('from_file', PWInput.from_file, 'scf/Ti_scf.in')
    if parsed is not None:
        ctx.rec('from_file.sections', parsed.sections)
        ctx.rec('from_file.str', str(parsed))
    inp = PWInput(s, pseudo={'Ti': 'Ti.upf'}, control={'calculation': 'scf'}, system={'ecutwfc': 50})
    ctx.call('str_without_ibrav', inp.__str__)
    inp = PWInput(s, pseudo={'Ti': 'Ti.upf'}, control={'calculation': 'scf'},
                  system={'ibrav': 0, 'starting_magnetization': [0.5, 0.2]},
                  kpoints_mode='crystal_b', kpoints_grid=[[0, 0, 0], [0.5, 0, 0]])
    ctx.call('str_crystal_b_and_list_param', inp.__str__)
    ctx.call('as_dict_roundtrip', lambda: str(PWInput.from_dict(inp.as_dict())))


# --------------------------------------------------------------------------
# Cases: k-paths
# --------------------------------------------------------------------------

@case
def kpaths(ctx):
    from elphonpy.bands import (distance_kpt_spacing, get_custom_kpath, get_simple_kpath,
                                join_last_to_first_latex, latexify)
    from elphonpy.epw import epw_wdata
    for name, s in (('nb', nb_structure()), ('mgb2', mgb2_structure()), ('ti_omega', ti_omega_structure())):
        ctx.call(f'{name}.get_simple_kpath', get_simple_kpath, s, line_density=30,
                 filpath=f'{name}_simple_kpath.json')
    ctx.call('nb.get_custom_kpath.tex', get_custom_kpath, nb_structure(), copy.deepcopy(NB_PATH_TEX),
             line_density=20, filpath='nb_custom_tex.json')
    ctx.call('nb.get_custom_kpath.plain', get_custom_kpath, nb_structure(), copy.deepcopy(NB_PATH_PLAIN),
             line_density=20, filpath='nb_custom_plain.json')
    ctx.call('distance_kpt_spacing', distance_kpt_spacing,
             [[0, 0, 0], [0.5, 0, 0], 'break', [0, 0, 0.5], [0.5, 0.5, 0.5]], 10)
    ctx.rec('latexify', {s: latexify(s) for s in ['GAMMA', 'X', 'K_1', 'H_2', '$\\Gamma$']})
    ctx.call('join_last_to_first_latex', join_last_to_first_latex,
             [['GAMMA', 'X', 'U'], ['K', 'GAMMA', 'L'], ['W_2', 'X']])

    simple = json.loads(Path('nb_simple_kpath.json').read_text())
    custom = get_custom_kpath(nb_structure(), copy.deepcopy(NB_PATH_TEX), line_density=20, filpath='tmp.json')
    os.remove('tmp.json')
    epw_param = {'wannier_data': {'use_ws_distance': True, 'dis_num_iter': 200, 'conv_tol': 1e-4}}
    ctx.call('epw_wdata.custom.plot', epw_wdata, epw_param, True, custom)
    ctx.call('epw_wdata.custom.noplot', epw_wdata, epw_param, False, custom)
    ctx.call('epw_wdata.simple.plot', epw_wdata, epw_param, True, simple)


# --------------------------------------------------------------------------
# Cases: output parsing and plotting
# --------------------------------------------------------------------------

@case
def parse_relax(ctx):
    from elphonpy.pw import read_relax_output
    ctx.fixture('nb/Nb_relax.out', 'relax/Nb_relax.out')
    ctx.call('nb', read_relax_output, 'Nb', workdir='relax', out_filename='Nb_60_GPa', cif_dir='.')
    ctx.call('nb.no_primitive', read_relax_output, 'Nb', workdir='relax', out_filename='Nb_conv',
             cif_dir='.', get_primitive=False)
    ctx.fixture('mgb2/MgB2_relax.out', 'mgb2_relax/MgB2_relax.out')
    ctx.call('mgb2_alat', read_relax_output, 'MgB2', workdir='mgb2_relax')
    ctx.call('missing_file', read_relax_output, 'Nope', workdir='relax')


@case
def parse_bands(ctx):
    from elphonpy.bands import get_custom_kpath, get_fermi_e, parse_filband, plot_bands, wannier_windows_info
    from elphonpy.epw import plot_wannier_dft_bands
    scf = ctx.fixture('nb/Nb_scf.out', 'bands/Nb_scf.out')
    band = ctx.fixture('nb/Nb_band.dat', 'bands/Nb_band.dat')
    ctx.fixture('nb/nb_wann_band.dat', 'epw/nb_band.dat')
    fermi_e = ctx.call('get_fermi_e', get_fermi_e, scf)
    ctx.call('parse_filband', parse_filband, band, npl=10, save=True, save_dir='bands')
    kpath = get_custom_kpath(nb_structure(), copy.deepcopy(NB_PATH_TEX), line_density=101,
                             filpath='kpath.json')
    ctx.rec('kpath_npoints', len(kpath['kpoints']))

    ctx.call('plot_bands.own_fig', plot_bands, 'Nb', band, fermi_e, kpath, y_min=-2, y_max=2,
             savefig=True, save_dir='bands', figures=True)
    ctx.call('plot_bands.default_limits', plot_bands, 'Nb', band, fermi_e, kpath, savefig=False,
             save_dir='bands', figures=True)
    fig, ax = plt.subplots()
    ctx.call('plot_bands.given_axis', plot_bands, 'Nb', band, fermi_e, kpath, axis=ax, y_min=-2, y_max=2,
             savefig=False, save_dir='bands', hsym_height=-0.06, color='r', linestyle='--', figures=True)

    bands_df = parse_filband(band, save=False)[0]
    ctx.call('wannier_windows_info', wannier_windows_info, bands_df, fermi_e, save_dir='bands')

    ctx.call('plot_wannier_dft_bands', plot_wannier_dft_bands, 'nb', kpath, fermi_e=fermi_e, reduce_wann=1,
             bands_dir='bands', wann_dir='epw', y_min=-1, y_max=1, s=0.1, figures=True)
    ctx.call('plot_wannier_dft_bands.default_limits', plot_wannier_dft_bands, 'nb', kpath, fermi_e=fermi_e,
             bands_dir='bands', wann_dir='epw', savefig=False, figures=True)


@case
def fermi_energy(ctx):
    """get_fermi_e on the output layouts pw.x writes (lines as printed by QE 7.x)."""
    from elphonpy.bands import get_fermi_e
    head = '     Program PWSCF v.7.2 starts on  5Dec2026\n'
    files = {
        'metal': '     the Fermi energy is    17.1234 ev\n',
        'relax_three_steps': ''.join(f'     the Fermi energy is    {e} ev\n' for e in ('16.9000', '17.0500', '17.1001')),
        'fermi_dirac_header': '     number of electrons       =        13.00\n'
                              '     Fermi-Dirac smearing, width (Ry)=  1.0000E-02\n'
                              '     the Fermi energy is    12.5000 ev\n',
        'negative': '     the Fermi energy is    -3.2100 ev\n',
        'insulator_homo_lumo': '     highest occupied, lowest unoccupied level (ev):     6.2345    7.0012\n',
        'insulator_homo': '     highest occupied level (ev):     6.2345\n',
        'two_fermi_energies': '     the spin up/dw Fermi energies are     9.8765    9.5432 ev\n',
        'bands_run': '     End of band structure calculation\n',
    }
    for name, body in files.items():
        Path(f'{name}.out').write_text(head + body)
        ctx.call(name, get_fermi_e, f'{name}.out')
    ctx.call('missing_file', get_fermi_e, 'nope.out')


@case
def parse_phonons(ctx):
    from elphonpy.bands import get_custom_kpath
    from elphonpy.ph import plot_phonons
    ctx.fixture('nb/nb.freq.gp', 'phonons/nb.freq.gp')
    # line_density=101 reproduces the 853-point path the fixture freq.gp was computed on
    kpath = get_custom_kpath(nb_structure(), copy.deepcopy(NB_PATH_TEX), line_density=101,
                             filpath='kpath.json')
    ctx.rec('kpath_npoints', len(kpath['kpoints']))
    ctx.call('plot_phonons.own_fig', plot_phonons, 'Nb', kpath, workdir='phonons', figures=True)
    fig, ax = plt.subplots()
    ctx.call('plot_phonons.given_axis', plot_phonons, prefix='Nb', kpath_dict=kpath, workdir='phonons',
             axis=ax, hsym_height=-0.06, color='k', label='60 GPa', figures=True)


@case
def parse_epw_a2f(ctx):
    from elphonpy.epw import (allen_dynes, get_degaussw_degaussq, plot_a2f_file, plot_epw_convergence,
                              read_a2f)
    f1 = ctx.fixture('nb/nb.a2f.01.0.075', 'a2f/nb.a2f.01.0.075')
    f2 = ctx.fixture('nb/nb.a2f.02.0.075', 'a2f/nb.a2f.02.0.075')
    df = ctx.call('read_a2f', read_a2f, f1)
    if df is not None:
        ctx.call('allen_dynes.mu_0.13', allen_dynes, df['energy'], df['phsmear_0.3'], mu=0.13)
        ctx.call('allen_dynes.mu_scan', allen_dynes, df['energy'], df['phsmear_0.3'])
    dw, dq = ctx.call('get_degaussw_degaussq', get_degaussw_degaussq, [f1, f2])
    ctx.call('plot_a2f_file', plot_a2f_file, 'nb', f2, dw[1], dq, savefig=True, savedir='a2f', figures=True)
    ctx.call('plot_epw_convergence', plot_epw_convergence, 'nb', 'a2f', figures=True)
    ctx.call('plot_epw_convergence.no_a2f', plot_epw_convergence, 'nb', 'a2f', plot_a2f=False,
             savefig=False, figures=True)


@case
def parse_pdos(ctx):
    from elphonpy.proj import parse_projected_dos, plot_projected_dos
    for f in sorted((FIX / 'nb').glob('nb_pdos.dat.pdos_atm*')):
        ctx.fixture(f'nb/{f.name}', f'nb_pdos/{f.name}')
    for f in sorted((FIX / 'soc_pdos').glob('syn.pdos.pdos_atm*')):
        ctx.fixture(f'soc_pdos/{f.name}', f'soc_pdos/{f.name}')
    nb = ctx.call('nb.parse', parse_projected_dos, 'nb_pdos')
    soc = ctx.call('soc.parse', parse_projected_dos, 'soc_pdos')
    ctx.call('nb.plot', plot_projected_dos, nb, 23.1588, x_min=-5, x_max=5, figures=True)
    ctx.call('nb.plot.no_limits', plot_projected_dos, nb, 23.1588, figures=True)
    ctx.call('soc.plot.combined', plot_projected_dos, soc, 0.0, x_min=-8, x_max=8, figures=True)
    ctx.call('soc.plot.both', plot_projected_dos, soc, 0.0, x_min=-8, x_max=8, spin='both', figures=True)
    ctx.call('soc.plot.bad_spin', plot_projected_dos, soc, 0.0, spin='up')

    # layouts the parser does not read: an error instead of silently shifted columns
    os.makedirs('spin_pdos'); os.makedirs('kres_pdos')
    Path('spin_pdos/x.pdos.pdos_atm#1(Fe)_wfc#2(p)').write_text(
        '# E (eV)  ldosup(E)  ldosdw(E) pdosup(E)  pdosdw(E) pdosup(E)  pdosdw(E) pdosup(E)  pdosdw(E)\n'
        + ' -5.000' + '  0.100E+00' * 8 + '\n')
    Path('kres_pdos/x.pdos.pdos_atm#1(Nb)_wfc#1(s)').write_text(
        '# ik   E (eV)  ldos(E)   pdos(E)\n    1  -5.000  0.100E+00  0.100E+00\n')
    ctx.call('spin_polarized.parse', parse_projected_dos, 'spin_pdos')
    ctx.call('k_resolved.parse', parse_projected_dos, 'kres_pdos')


@case
def dos_plots(ctx):
    """elphonpy.dos readers and plot_dos, the dos= panel of plot_bands / plot_phonons, matdyn_dos."""
    from elphonpy.bands import get_custom_kpath, plot_bands
    from elphonpy.dos import plot_dos, read_dos, read_phdos
    from elphonpy.ph import matdyn_dos, plot_phonons
    from elphonpy.proj import parse_projected_dos
    tot_f = ctx.fixture('nb/nb_pdos.dat.pdos_tot', 'pdos/nb_pdos.dat.pdos_tot')
    dosx_f = ctx.fixture('nb/nb_dos.dat', 'dos/nb_dos.dat')
    epw_f = ctx.fixture('nb/nb.phdos.05.0.075', 'epw/nb.phdos.05.0.075')
    mat_f = ctx.fixture('mgb2/mgb2.dos', 'phonons_mgb2/mgb2.dos')
    band = ctx.fixture('nb/Nb_band.dat', 'bands/Nb_band.dat')
    ctx.fixture('nb/nb.freq.gp', 'phonons/nb.freq.gp')
    for f in sorted((FIX / 'nb').glob('nb_pdos.dat.pdos_atm*')):
        ctx.fixture(f'nb/{f.name}', f'pdos/{f.name}')
    kpath = get_custom_kpath(nb_structure(), copy.deepcopy(NB_PATH_TEX), line_density=101,
                             filpath='kpath.json')
    fermi_e = 23.1588

    tot = ctx.call('read_dos.pdos_tot', read_dos, tot_f)
    dosx = ctx.call('read_dos.dos_x', read_dos, dosx_f)
    ctx.rec('read_dos.dos_x.fermi_e', dosx.attrs.get('fermi_e'))
    epw = ctx.call('read_phdos.epw', read_phdos, epw_f)
    mat = ctx.call('read_phdos.matdyn', read_phdos, mat_f)
    pdos = parse_projected_dos('pdos')
    Path('kres.pdos_tot').write_text('# ik   E (eV)  dos(E)   pdos(E)\n    1  -5.000  0.100E+00  0.100E+00\n')
    ctx.call('read_dos.k_resolved', read_dos, 'kres.pdos_tot')
    ctx.call('read_dos.not_dos', read_dos, band)
    Path('words.txt').write_text('hello world\n1 2\n')
    ctx.call('read_phdos.not_phdos', read_phdos, 'words.txt')

    ctx.call('plot_dos.own_fig', plot_dos, dosx, fermi_e, figures=True)
    ctx.call('plot_dos.list_per_atom', plot_dos, [tot, pdos], fermi_e, norm=nb_structure(), e_min=-5, e_max=5,
             colors=['k', 'r'], labels=['Total', 'Nb'], figures=True)
    ctx.call('plot_dos.orbitals', plot_dos, pdos, fermi_e, columns=['s', 'dz2'], norm=2, figures=True)
    ctx.call('plot_dos.arrays_energy_x', plot_dos, {'mine': ([0.0, 1.0, 2.0], [0.0, 3.0, 1.0])},
             energy_axis='x', dos_max=5, lw=2, figures=True)
    ctx.call('plot_dos.matdyn_atoms', plot_dos, mat, columns=['dos', 'atom_1'], e_min=0, e_max=60,
             figures=True)
    ctx.call('plot_dos.missing_column', plot_dos, tot, columns=['nope'])
    ctx.call('plot_dos.missing_orbital', plot_dos, pdos, columns=['nope'])
    ctx.call('plot_dos.labels_count', plot_dos, [tot, pdos], labels=['one'])
    ctx.call('plot_dos.bad_type', plot_dos, 'file.dos')
    ctx.call('plot_dos.bad_energy_axis', plot_dos, tot, energy_axis='z')

    ctx.call('plot_bands.dos_own_fig', plot_bands, 'Nb', band, fermi_e, kpath, y_min=-5, y_max=5,
             save_dir='bands', dos=[tot, pdos], dos_kwargs={'colors': ['k', 'r']}, figures=True)
    fig, ax = plt.subplots(1, 2)
    ctx.call('plot_bands.dos_given_axes', plot_bands, 'Nb', band, fermi_e, kpath, axis=ax[0], dos_axis=ax[1],
             dos=pdos, dos_kwargs={'columns': ['s', 'dxy']}, savefig=False, save_dir='bands', figures=True)
    fig, ax = plt.subplots()
    ctx.call('plot_bands.dos_without_dos_axis', plot_bands, 'Nb', band, fermi_e, kpath, axis=ax, dos=tot,
             save_dir='bands')
    ctx.call('plot_bands.dos_axis_without_dos', plot_bands, 'Nb', band, fermi_e, kpath, dos_axis=ax,
             save_dir='bands')
    ctx.call('plot_phonons.dos_own_fig', plot_phonons, 'Nb', kpath, workdir='phonons', dos=epw,
             dos_kwargs={'columns': 'dos_5', 'colors': 'k'}, figures=True)
    fig, ax = plt.subplots(1, 2)
    ctx.call('plot_phonons.dos_given_axes', plot_phonons, 'Nb', kpath, axis=ax[0], dos_axis=ax[1],
             workdir='phonons', y_min=0, y_max=30, dos=epw, dos_kwargs={'columns': ['dos_1', 'dos_10']},
             figures=True)

    ctx.call('matdyn_dos', matdyn_dos, 'Nb', "'nb.888.fc'", [20, 20, 20], workdir='phonons')
    os.makedirs('phonons_opts')
    ctx.call('matdyn_dos.options', matdyn_dos, 'Nb', "'nb.888.fc'", (12, 12, 8), workdir='phonons_opts',
             ndos=400, deltaE=0.5, degauss=2, asr='crystal')
    ctx.call('matdyn_dos.bad_grid', matdyn_dos, 'Nb', "'nb.888.fc'", [20, 20], workdir='phonons')


# --------------------------------------------------------------------------
# Runner / comparison
# --------------------------------------------------------------------------

def run_case(fn):
    outdir = OUT / fn.__name__
    outdir.mkdir(parents=True)
    ctx = Ctx(fn.__name__, outdir)
    buf = io.StringIO()
    cwd = os.getcwd()
    os.chdir(outdir)
    try:
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                fn(ctx)
            except Exception:  # noqa: BLE001
                ctx.results['__case_crashed__'] = traceback.format_exc().splitlines()[-1]
    finally:
        os.chdir(cwd)
        plt.close('all')
        warnings.resetwarnings()
    for p in ctx.fixture_copies:
        if p.exists():
            p.unlink()
    (outdir / 'results.json').write_text(json.dumps(ctx.results, indent=1, sort_keys=False) + '\n')
    (outdir / 'stdout.txt').write_text(buf.getvalue())


def environment():
    """Versions of the packages that can change results (module __version__ first)."""
    import importlib
    import importlib.metadata as md
    env = {'python': platform.python_version()}
    modules = {'numpy': 'numpy', 'pandas': 'pandas', 'matplotlib': 'matplotlib', 'scipy': 'scipy',
               'pymatgen': 'pymatgen.core', 'spglib': 'spglib', 'seekpath': 'seekpath', 'monty': 'monty'}
    for pkg, module in modules.items():
        version = None
        try:
            version = getattr(importlib.import_module(module), '__version__', None)
        except ImportError:
            pass
        if version is None:
            try:
                version = md.version(pkg)
            except md.PackageNotFoundError:
                pass
        env[pkg] = version
    return env


def _num(tok):
    try:
        return float(tok.replace('d', 'e').replace('D', 'E')) if tok[:1] in '+-.0123456789' else None
    except ValueError:
        return None


def close(a, b):
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def compare_json(a, b, path=''):
    """Return list of difference descriptions between two JSON values."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return [] if a == b else [f'{path}: {a!r} != {b!r}']
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if close(a, b) else [f'{path}: {a!r} != {b!r}']
    if isinstance(a, dict) and isinstance(b, dict):
        diffs = []
        for k in a.keys() | b.keys():
            if k not in a:
                diffs.append(f'{path}/{k}: missing in golden')
            elif k not in b:
                diffs.append(f'{path}/{k}: missing in current output')
            else:
                diffs += compare_json(a[k], b[k], f'{path}/{k}')
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f'{path}: length {len(a)} != {len(b)}']
        diffs = []
        for i, (x, y) in enumerate(zip(a, b)):
            diffs += compare_json(x, y, f'{path}[{i}]')
        return diffs
    return [] if a == b else [f'{path}: {a!r} != {b!r}']


def compare_text(a, b):
    la, lb = a.splitlines(), b.splitlines()
    diffs = []
    if len(la) != len(lb):
        diffs.append(f'line count {len(la)} != {len(lb)}')
    for i, (x, y) in enumerate(zip(la, lb)):
        if x == y:
            continue
        tx, ty = x.split(), y.split()
        same = len(tx) == len(ty)
        if same:
            for p, q in zip(tx, ty):
                if p == q:
                    continue
                np_, nq = _num(p.strip(",'")), _num(q.strip(",'"))
                if np_ is None or nq is None or not close(np_, nq):
                    same = False
                    break
        if not same:
            diffs.append(f'line {i + 1}:\n      golden : {x}\n      current: {y}')
    return diffs


EXACT_SUFFIXES = {'.in', '.temp'}


def exact_text_diff(a, b):
    la, lb = a.splitlines(), b.splitlines()
    diffs = [] if len(la) == len(lb) else [f'line count {len(la)} != {len(lb)}']
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            diffs.append(f'line {i + 1}:\n      golden : {x}\n      current: {y}')
    return diffs or ['whitespace or line-ending difference']


def compare_case(name):
    gdir, odir = GOLD / name, OUT / name
    if not gdir.exists():
        return [f'no golden output (run with --update to create it)']
    gfiles = {p.relative_to(gdir) for p in gdir.rglob('*') if p.is_file()}
    ofiles = {p.relative_to(odir) for p in odir.rglob('*') if p.is_file()}
    diffs = [f'{f}: file no longer produced' for f in sorted(gfiles - ofiles)]
    diffs += [f'{f}: new file produced' for f in sorted(ofiles - gfiles)]
    for f in sorted(gfiles & ofiles):
        if f.suffix == '.png':
            continue
        g, o = (gdir / f).read_text(), (odir / f).read_text()
        if g == o:
            continue
        if f.suffix in EXACT_SUFFIXES:
            # Generated QE/EPW input must match exactly: '14' vs '14.0' or '1d-10' vs '1e-10' matters to QE.
            d = exact_text_diff(g, o)
        elif f.suffix == '.json':
            try:
                d = compare_json(json.loads(g), json.loads(o))
            except json.JSONDecodeError:
                d = compare_text(g, o)
        else:
            d = compare_text(g, o)
        diffs += [f'{f}: {x}' for x in d]
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--update', action='store_true', help='store current output as the new golden')
    ap.add_argument('-k', default='', help='only run cases whose name contains this text')
    ap.add_argument('--max-lines', type=int, default=12, help='differences to show per case')
    args = ap.parse_args()

    cases = [c for c in CASES if args.k in c.__name__]
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for fn in cases:
        run_case(fn)

    env = environment()
    if args.update:
        GOLD.mkdir(exist_ok=True)
        for fn in cases:
            if (GOLD / fn.__name__).exists():
                shutil.rmtree(GOLD / fn.__name__)
            shutil.copytree(OUT / fn.__name__, GOLD / fn.__name__)
            for png in (GOLD / fn.__name__).rglob('*.png'):
                png.write_bytes(b'')  # only existence of figures is compared; keep golden small
        (GOLD / '_environment.json').write_text(json.dumps(env, indent=1) + '\n')
        print(f'golden updated for {len(cases)} case(s): ' + ', '.join(c.__name__ for c in cases))
        return 0

    genv_path = GOLD / '_environment.json'
    if genv_path.exists():
        genv = json.loads(genv_path.read_text())
        changed = {k: (genv.get(k), v) for k, v in env.items() if genv.get(k) != v}
        if changed:
            print('NOTE: package versions differ from when golden was recorded '
                  '(differences may come from the environment, not elphonpy):')
            for k, (old, new) in changed.items():
                print(f'  {k}: {old} -> {new}')

    failed = 0
    for fn in cases:
        diffs = compare_case(fn.__name__)
        if diffs:
            failed += 1
            print(f'DIFF  {fn.__name__}  ({len(diffs)} difference(s))')
            for d in diffs[:args.max_lines]:
                print('    ' + d)
            if len(diffs) > args.max_lines:
                print(f'    ... {len(diffs) - args.max_lines} more; compare {OUT / fn.__name__} '
                      f'with {GOLD / fn.__name__}')
        else:
            print(f'ok    {fn.__name__}')
    print(f'\n{len(cases) - failed}/{len(cases)} cases match golden')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
