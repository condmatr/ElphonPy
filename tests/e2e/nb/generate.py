"""
End-to-end Nb test: writes the QE/EPW inputs for each stage with elphonpy, and analyses the results.

run.sh calls this between the QE runs:

    python generate.py relax     # vc-relax input
    python generate.py phonons   # relaxed structure -> scf + ph + q2r inputs, bands inputs
    python generate.py post_ph   # after q2r.x: matdyn inputs; E_F from the scf -> EPW stage 1 and 2 inputs
    python generate.py analyze   # plots and lambda / omega_log / Tc from the a2F

Everything is written under --run (default: ./run next to this file). Every stage rebuilds the
structure from the vc-relax output, so stages can be rerun on their own.

Precision: "medium", sized for a laptop (see README.md). The settings are the PRECISION dict below.
"""
import argparse
import copy
import glob
import json
import logging
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # the elphonpy repository

import matplotlib
matplotlib.use('Agg')
import numpy as np
from pymatgen.core import Lattice, Structure

from elphonpy.bands import bands_input_gen, get_fermi_e, get_simple_kpath, plot_bands
from elphonpy.dos import read_phdos
from elphonpy.epw import (allen_dynes, epw_base_input_gen, epw_fine_input_gen, get_degaussw_degaussq,
                          plot_a2f_file, plot_wannier_dft_bands, read_a2f)
from elphonpy.ph import matdyn, matdyn_dos, phonon_input_gen, plot_phonons, q2r
from elphonpy.pw import read_relax_output, relax_input_gen

PREFIX = 'Nb'
PSEUDO = 'Nb.pbe-n-nc.UPF'  # pslibrary 1.0.0 NC, 5 valence electrons (4d3 5s2), no semicore

PRECISION = {
    'ecutwfc': 45,          # Ry; total energy within 0.3 mRy of 80 Ry, pressure within 1 kbar
    'degauss': 0.02,        # Ry, Marzari-Vanderbilt
    'k_scf': [16, 16, 16],  # scf / ph / bands k grid
    'q_ph': [6, 6, 6],      # ph.x grid = EPW coarse q grid (16 irreducible q-points); 4^3 gives
                            # spurious imaginary TA modes near Gamma (interpolation, not k sampling)
    'k_coarse': [6, 6, 6],  # nscf grid = EPW coarse k grid (a multiple of q_ph; equal is allowed)
    'k_fine': [24, 24, 24],
    'q_fine': [12, 12, 12],
    'q_dos': [24, 24, 24],  # matdyn phonon DOS grid
    'nbnd_nscf': 16,
    'nbnd_bands': 12,
    'path_density': 40,     # bands, matdyn and Wannier k-path
    'qpath_density': 10,    # EPW stage-1 q-path (lambda_qnu, linewidths)
}
A_START = 3.31  # Angstrom, PBE all-electron; the relax goes to ~3.365 with this pseudo


def paths(run):
    run = Path(run).resolve()
    return {'run': run, 'pseudo': run / 'pseudo', 'relax': run / 'relax', 'phonons': run / 'phonons',
            'bands': run / 'bands', 'epw': run / 'epw'}


def pw_dicts(calculation, nbnd=None, kgrid=None):
    """One pw.x dict. No ibrav, no celldm, no pseudo_dir: elphonpy works those out."""
    p = PRECISION
    d = {'control': {'calculation': calculation, 'prefix': PREFIX.lower(), 'outdir': './',
                     'verbosity': 'high'},
         'system': {'ecutwfc': p['ecutwfc'], 'ecutrho': 4 * p['ecutwfc'], 'occupations': 'smearing',
                    'smearing': 'mv', 'degauss': p['degauss']},
         'electrons': {'conv_thr': 1e-12, 'mixing_beta': 0.7},
         'kpoint_grid': list(kgrid or p['k_scf'])}
    if calculation in ('scf', 'vc-relax'):
        d['control'].update({'tstress': True, 'tprnfor': True})
    if nbnd is not None:
        d['system']['nbnd'] = nbnd
    if calculation == 'vc-relax':
        d['control'].update({'etot_conv_thr': 1e-6, 'forc_conv_thr': 1e-5})
        d['ions'] = {'ion_dynamics': 'bfgs'}
        d['cell'] = {'cell_dynamics': 'bfgs', 'press': 0.0, 'press_conv_thr': 0.1}
    return d


def structure(P):
    return read_relax_output(PREFIX, workdir=str(P['relax']), get_primitive=True)


def kpaths(s, P):
    kpath = get_simple_kpath(s, line_density=PRECISION['path_density'], filpath=str(P['run'] / 'kpath.json'))
    qpath = get_simple_kpath(s, line_density=PRECISION['qpath_density'], filpath=str(P['run'] / 'qpath.json'))
    return kpath, qpath


def fermi_energy(P):
    return get_fermi_e(str(P['phonons'] / f'{PREFIX}_scf.out'))


def epw_dict(fermi_e):
    p = PRECISION
    return {'inputepw': {'prefix': PREFIX.lower(), 'outdir': './', 'dvscf_dir': '../phonons/save',
                         'nbndsub': 9, 'proj(1)': 'Nb:s;p;d', 'num_iter': 500,
                         'dis_froz_max': round(fermi_e + 2.0, 4),
                         'iverbosity': 0, 'elecselfen': False, 'phonselfen': True, 'a2f': False,
                         'fsthick': 0.4, 'temps': 0.075, 'degaussw': 0.05, 'degaussq': 0.05,
                         'epbwrite': False, 'epbread': False},  # no mp_mesh_k: phonselfen needs the full k mesh
            'wannier_data': {'dis_num_iter': 400, 'use_ws_distance': True, 'num_print_cycles': 50},
            'kq_grids': {'k_coarse': p['k_coarse'], 'q_coarse': p['q_ph'],
                         'k_fine': p['k_fine'], 'q_fine': p['q_fine']}}


# --------------------------------------------------------------------------- stages

def stage_relax(P):
    P['pseudo'].mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / PSEUDO, P['pseudo'] / PSEUDO)  # pseudo_dir is then written relative to each workdir
    s = Structure(Lattice.cubic(A_START), ['Nb', 'Nb'], [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()
    relax_input_gen(PREFIX, s, str(P['pseudo']), pw_dicts('vc-relax'), workdir=str(P['relax']))


def stage_phonons(P):
    s = structure(P)
    p = PRECISION
    ph = {'inputph': {'outdir': './', 'tr2_ph': 1e-15, 'ldisp': True, 'fildvscf': 'dvscf',
                      'nq1': p['q_ph'][0], 'nq2': p['q_ph'][1], 'nq3': p['q_ph'][2]}}
    phonon_input_gen(PREFIX, s, str(P['pseudo']), pw_dicts('scf'), ph, workdir=str(P['phonons']))
    q2r(PREFIX, p['q_ph'], workdir=str(P['phonons']))
    kpath, _ = kpaths(s, P)
    bands_input_gen(PREFIX, s, str(P['pseudo']), pw_dicts('scf'), pw_dicts('bands', nbnd=p['nbnd_bands']),
                    kpath, workdir=str(P['bands']))


def stage_post_ph(P):
    s = structure(P)
    p = PRECISION
    kpath, qpath = kpaths(s, P)
    fc = "'{}.{}.fc'".format(PREFIX.lower(), ''.join(str(n) for n in p['q_ph']))
    # no param_dict_scf: the cell is read from the force-constants header (read_fc_cell)
    matdyn(PREFIX, s, kpath, fc, workdir=str(P['phonons']))
    matdyn_dos(PREFIX, fc, p['q_dos'], workdir=str(P['phonons']))

    ef = fermi_energy(P)
    epw = epw_dict(ef)
    epw_base_input_gen(PREFIX, s, str(P['pseudo']), pw_dicts('scf'),
                       pw_dicts('nscf', nbnd=p['nbnd_nscf'], kgrid=p['k_coarse']),
                       epw, kpath, qpath, wannier_plot=True, workdir=str(P['epw']))
    fine = copy.deepcopy(epw)
    fine['inputepw']['a2f'] = True
    epw_fine_input_gen(PREFIX, s, pw_dicts('scf'), fine, workdir=str(P['epw']))


def stage_analyze(P):
    s = structure(P)
    kpath, _ = kpaths(s, P)
    ef = fermi_energy(P)
    summary = {'a_relaxed_A': round(float(s.lattice.abc[0] * np.sqrt(4 / 3)), 4),  # conventional bcc a
               'fermi_e_eV': ef}

    plot_bands(PREFIX, str(P['bands'] / f'{PREFIX}_band.dat'), ef, kpath, save_dir=str(P['bands']))
    plot_wannier_dft_bands(PREFIX, kpath, fermi_e=ef, bands_dir=str(P['bands']), wann_dir=str(P['epw']))

    phdos = read_phdos(str(P['phonons'] / f'{PREFIX.lower()}.phdos'))
    ph_df = plot_phonons(PREFIX, kpath, workdir=str(P['phonons']), dos=phdos)
    # the returned frame is matdyn's .freq.gp, in cm^-1 (only the plot is in meV)
    modes = ph_df[[c for c in ph_df.columns if c.startswith('Mode_')]].to_numpy() / 8.065610
    summary['phonon_min_meV'] = round(float(modes.min()), 3)
    summary['phonon_max_meV'] = round(float(modes.max()), 3)

    # EPW writes {prefix}.a2f.01.<temp> (isotropic), also .a2f_tr.* (transport) and .a2f_proj
    a2f_files = sorted(glob.glob(str(P['epw'] / f'{PREFIX.lower()}.a2f.*')))
    summary['a2f_files'] = [os.path.basename(f) for f in a2f_files]
    if a2f_files:
        # a2F and cumulative lambda for each phonon smearing: epw/Nb.a2f_<degaussw>.png
        degaussw, degaussq = get_degaussw_degaussq(a2f_files[:1])
        plot_a2f_file(PREFIX, a2f_files[0], degaussw[0], degaussq, savedir=str(P['epw']))
        df = read_a2f(a2f_files[0])
        rows = {}
        for col in df.columns[1:]:
            freq, a2f = df['energy'].to_numpy(), df[col].to_numpy()
            keep = freq > 0
            ol, lam, _, tc = allen_dynes(freq[keep], a2f[keep], mu=0.13)
            rows[col] = {'lambda': round(float(lam), 3), 'omega_log_meV': round(float(ol), 2),
                         'Tc_AD_mu0.13_K': round(float(tc), 2)}
        summary['a2f'] = rows

    with open(P['run'] / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


STAGES = {'relax': stage_relax, 'phonons': stage_phonons, 'post_ph': stage_post_ph, 'analyze': stage_analyze}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--run', default=str(HERE / 'run'), help='run folder (default: %(default)s)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='  elphonpy: %(message)s')
    STAGES[args.stage](paths(args.run))
