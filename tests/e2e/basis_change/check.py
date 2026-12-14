"""
Basis-change check with Quantum ESPRESSO: elphonpy's automatic ibrav against ibrav = 0.

For each crystal, the atomic positions are first relaxed at fixed cell (pw.x 'relax', ibrav = 0).
Then the same inputs (k grid and shift, k-path, phonon q grid, matdyn q-path, all in the
structure's own basis) are written twice:

  ref   'ibrav': 0 in the system dict: the structure's cell is written as it is, nothing converted;
  auto  no ibrav: elphonpy picks the QE lattice, whose basis differs from the structure's
        (M != identity), and converts positions, k grid/shift, k-path, nq and the matdyn q-path.

Both are run with pw.x / ph.x / q2r.x / matdyn.x and the physics is compared: total energy, Fermi
energy, stress eigenvalues, force magnitudes (scf); band energies point by point along the k-path
(bands); the sorted band energies of an explicit nscf k-list; phonon frequencies point by point
along the q-path (ph.x on the q grid, q2r.x, matdyn.x).

Two tolerances are set by QE, not by elphonpy:

* Phonons, 2 cm-1. ph.x is handed each q-point of the grid as one vector, and in another basis
  the same q-point can come out as another vector (e.g. -q + G). ph.x keeps the plane waves q + G
  of the induced density and potential with |G| below the ecutrho cutoff, a sphere around the
  vector it was given, so two names of one q-point give slightly different frequencies. Measured
  on the monoclinic cell (unrelaxed, one soft mode at q = (0, 1/2, 1/3)): 0.71 cm-1 apart at
  ecutrho = 120 Ry, 0.25 at 240 Ry; handed the same vector, the two settings agree to 0.001 cm-1.
  With the relaxed cell and ecutrho = 120 Ry: up to 1.6 cm-1 at grid points, 1.2 along the path.
* The nscf run uses one pool: with 4 pools pw.x 7.6 gave an unphysical -111 eV state at one
  k-point of the MgB2 list (the same input is clean with one pool, on 2 or 8 processes).

    python check.py              # all cases, output in ./run (git-ignored)
    python check.py -k mgb2      # cases whose name contains "mgb2"
    NP=4 python check.py

Exit status 1 if any comparison is outside its tolerance.
"""
import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[1] / 'regression'))

import numpy as np
from pymatgen.core import Lattice, Structure

from elphonpy.bands import bands_input_gen, get_custom_kpath, get_fermi_e
from elphonpy.ph import matdyn, phonon_input_gen, q2r
from elphonpy.pw import nscf_input_gen, relax_input_gen, resolve_cell

PSEUDO_DIR = Path.home() / 'calculations/QE/PSEUDOPOTENTIALS/pslib/pslibrary.1.0.0/nc/PSEUDOPOTENTIALS'
PSEUDOS = {'Mg': 'Mg.pbe-n-nc.UPF', 'B': 'B.pbe-nc.UPF', 'Nb': 'Nb.pbe-n-nc.UPF'}
NP = int(os.environ.get('NP', 8))
HARTREE_EV = 27.211386245988

TOL = {'energy_Ry': 1e-6, 'fermi_eV': 1e-4, 'stress_kbar': 0.1, 'force_Ry_bohr': 1e-4,
       'bands_eV': 1e-3, 'nscf_eV': 1e-3, 'phonon_cm': 2.0}


def cases():
    """(name, structure, k-path, k grid, k shift, nq, nscf grid): all in the structure's own basis."""
    import check as regression  # tests/regression/check.py
    out = []
    for name, s, path in regression.basis_change_structures():
        if name == 'mgb2_gamma60':
            out.append((name, s, path, (6, 6, 4), (1, 1, 1), (3, 3, 2), (3, 3, 2)))
        elif name == 'monoclinic_c':
            out.append((name, s, path, (6, 6, 4), (1, 1, 0), (2, 2, 3), (3, 3, 2)))  # a1, a2 equivalent: same k and q divisions
    a = 3.367 / 2
    bcc = np.array([[-a, a, a], [a, -a, a], [a, a, -a]])
    skewed = Structure(Lattice(np.array([[1, 0, 0], [0, 1, 0], [1, 1, 1]]) @ bcc), ['Nb'], [[0, 0, 0]])
    out.append(('nb_bcc_skewed', skewed,
                {'path_symbols': ['G', 'X1', 'X2', 'G'],
                 'path_kpoints': [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0.25], [0, 0, 0]]},
                (8, 8, 8), (0, 0, 0), (4, 4, 4), (3, 3, 3)))
    return out


def pw_dict(calculation, kgrid, shift, ibrav0, nbnd=None):
    d = {'control': {'calculation': calculation, 'prefix': 'x', 'outdir': './', 'verbosity': 'high'},
         'system': {'ecutwfc': 30, 'ecutrho': 120, 'occupations': 'smearing', 'smearing': 'mv',
                    'degauss': 0.02},
         'electrons': {'conv_thr': 1e-11},
         'kpoint_grid': list(kgrid), 'kpoint_shift': tuple(shift)}
    if calculation == 'scf':
        d['control'].update({'tstress': True, 'tprnfor': True})
    if nbnd:
        d['system']['nbnd'] = nbnd
    if ibrav0:
        d['system']['ibrav'] = 0
    return d


def run(folder, cmd, out, mpi=True):
    full = (['mpirun', '-np', str(NP)] if mpi else []) + cmd
    with open(folder / out, 'w') as f:
        if mpi:
            subprocess.run(full, cwd=folder, stdout=f, stderr=subprocess.STDOUT, check=True)
        else:  # q2r.x / matdyn.x read stdin
            with open(folder / cmd[1], 'r') as inp:
                subprocess.run([cmd[0]], cwd=folder, stdin=inp, stdout=f, stderr=subprocess.STDOUT, check=True)
    text = (folder / out).read_text()
    if '%%%%%%%%' in text or (mpi and 'JOB DONE' not in text):
        raise RuntimeError(f'{folder / out} did not finish; see the file')
    return text


def scf_results(text):
    energy = float(re.findall(r'^!\s+total energy\s+=\s+(\S+)', text, re.M)[-1])
    lines = text.split('total   stress')[-1].splitlines()[1:4]
    stress = np.array([[float(x) for x in l.split()[3:6]] for l in lines])  # kbar
    forces = np.array([[float(x) for x in m] for m in
                       re.findall(r'atom\s+\d+ type\s+\d+\s+force =\s+(\S+)\s+(\S+)\s+(\S+)', text)])
    return energy, np.linalg.eigvalsh(stress), np.sort(np.linalg.norm(forces, axis=1))


def xml_eigenvalues(folder):
    root = ET.parse(folder / 'x.save' / 'data-file-schema.xml').getroot()
    eig = [[float(x) for x in ks.find('eigenvalues').text.split()]
           for ks in root.iter('ks_energies')]
    return np.array(eig) * HARTREE_EV


def relax_positions(name, s, kgrid, shift, root):
    """Relax the positions at fixed cell, in the structure's own basis (ibrav 0); return the new structure."""
    r = root / name / 'relax'
    pseudos = [str(PSEUDO_DIR / PSEUDOS[el.symbol]) for el in s.composition.elements]
    d = pw_dict('relax', kgrid, shift, ibrav0=True)
    d['control'].update({'forc_conv_thr': 1e-5, 'etot_conv_thr': 1e-8})
    d['ions'] = {'ion_dynamics': 'bfgs'}
    d['cell'] = {}
    relax_input_gen('x', s, pseudos, d, workdir=str(r))
    text = run(r, ['pw.x', '-nk', '4', '-in', 'x_relax.in'], 'x_relax.out')
    if 'End of BFGS Geometry Optimization' not in text:
        raise RuntimeError(f'{r / "x_relax.out"}: BFGS did not converge')
    block = text.split('Begin final coordinates')[-1].split('ATOMIC_POSITIONS (crystal)')[1]
    frac = [[float(x) for x in line.split()[1:4]] for line in block.strip().splitlines()[:len(s)]]
    forces = re.findall(r'Total force =\s+(\S+)', text)
    print(f'  relaxed positions: {len(re.findall("^!", text, re.M))} scf steps, '
          f'total force {float(forces[0]):.2e} -> {float(forces[-1]):.2e} Ry/bohr', flush=True)
    return Structure(s.lattice, s.species, frac)


def run_mode(name, s, path, kgrid, shift, nq, nscf_grid, mode, root):
    ibrav0 = mode == 'ref'
    base = root / name / mode
    base.mkdir(parents=True, exist_ok=True)
    pseudos = [str(PSEUDO_DIR / PSEUDOS[el.symbol]) for el in s.composition.elements]
    kpath = get_custom_kpath(s, {k: list(v) for k, v in path.items()}, line_density=15,
                             filpath=str(base / 'kpath.json'))
    res = {}

    # scf + bands + nscf in one folder
    b = base / 'bands'
    bands_input_gen('x', s, pseudos, pw_dict('scf', kgrid, shift, ibrav0),
                    pw_dict('bands', kgrid, shift, ibrav0, nbnd=16), kpath, workdir=str(b))
    text = run(b, ['pw.x', '-nk', '4', '-in', 'x_scf.in'], 'scf.out')
    res['energy'], res['stress'], res['forces'] = scf_results(text)
    res['fermi'] = get_fermi_e(str(b / 'scf.out'))
    run(b, ['pw.x', '-nk', '4', '-in', 'x_bands.in'], 'bands.out')
    res['bands'] = xml_eigenvalues(b)
    nscf_input_gen('x', s, pseudos, pw_dict('nscf', nscf_grid, (0, 0, 0), ibrav0, nbnd=16), workdir=str(b))
    run(b, ['pw.x', '-nk', '1', '-in', 'x_nscf.in'], 'nscf.out')  # one pool: see the docstring
    res['nscf'] = np.sort(xml_eigenvalues(b).ravel())

    # phonons on the q grid, interpolated along the path
    p = base / 'phonons'
    ph = {'inputph': {'outdir': './', 'tr2_ph': 1e-16, 'ldisp': True,
                      'nq1': nq[0], 'nq2': nq[1], 'nq3': nq[2]}}
    phonon_input_gen('x', s, pseudos, pw_dict('scf', kgrid, shift, ibrav0), ph, workdir=str(p))
    run(p, ['pw.x', '-nk', '4', '-in', 'x_scf.in'], 'scf.out')
    run(p, ['ph.x', '-nk', '4', '-in', 'x_ph.in'], 'ph.out')
    fc = q2r('x', list(nq), workdir=str(p))
    run(p, ['q2r.x', 'q2r.in'], 'q2r.out', mpi=False)
    matdyn('x', s, kpath, fc, workdir=str(p))  # cell from the force-constants header
    run(p, ['matdyn.x', 'matdyn.in'], 'matdyn.out', mpi=False)
    res['phonons'] = np.loadtxt(p / 'x.freq.gp')[:, 1:]
    res['M'] = resolve_cell(s, pw_dict('scf', kgrid, shift, ibrav0)).M.tolist()
    return res


def compare(name, ref, auto):
    rows = [('energy (Ry)', abs(ref['energy'] - auto['energy']), TOL['energy_Ry']),
            ('Fermi energy (eV)', abs(ref['fermi'] - auto['fermi']), TOL['fermi_eV']),
            ('stress eigenvalues (kbar)', np.abs(ref['stress'] - auto['stress']).max(), TOL['stress_kbar']),
            ('|force| (Ry/bohr)', np.abs(ref['forces'] - auto['forces']).max(), TOL['force_Ry_bohr'])]
    for key, label, tol in (('bands', 'bands along k-path (eV)', TOL['bands_eV']),
                            ('nscf', 'nscf k-list, sorted (eV)', TOL['nscf_eV']),
                            ('phonons', 'phonons along q-path (cm-1)', TOL['phonon_cm'])):
        if ref[key].shape != auto[key].shape:
            rows.append((label + f' shape {ref[key].shape} vs {auto[key].shape}', np.inf, tol))
        else:
            rows.append((label, np.abs(ref[key] - auto[key]).max(), tol))
    print(f'\n{name}: M (auto) = {auto["M"]}, M (ibrav 0) = {ref["M"]}')
    ok = True
    for label, diff, tol in rows:
        passed = diff <= tol
        ok &= passed
        print(f'  {"ok  " if passed else "FAIL"} {label:34s} max diff {diff:.2e}  (tol {tol:g})')
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-k', default='', help='only cases whose name contains this')
    parser.add_argument('--run', default=str(HERE / 'run'))
    args = parser.parse_args()
    root = Path(args.run).resolve()
    all_ok = True
    for name, s, path, kgrid, shift, nq, nscf_grid in cases():
        if args.k not in name:
            continue
        print(f'== {name} ({s.composition.reduced_formula}, k {kgrid} shift {shift}, nq {nq})', flush=True)
        s = relax_positions(name, s, kgrid, shift, root)
        res = {mode: run_mode(name, s, path, kgrid, shift, nq, nscf_grid, mode, root) for mode in ('ref', 'auto')}
        all_ok &= compare(name, res['ref'], res['auto'])
        sys.stdout.flush()
    print('\nall comparisons within tolerance' if all_ok else '\nSOME COMPARISONS FAILED')
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
