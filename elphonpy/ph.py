import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from elphonpy.pseudo import get_pseudos
from elphonpy.pw import get_ibrav_celldm, PWInput, to_str, resolve_cell, system_for_qe, grid_for_qe
from elphonpy.cell import qe_cell, kpath_to_qe, BOHR_TO_ANGSTROM
from elphonpy.bands import join_last_to_first_latex, _padded_limits

logger = logging.getLogger(__name__)

def phonon_input_gen(prefix, structure, pseudo_dict, param_dict_scf, param_dict_ph, multE=1.0, workdir='./phonons'):
    """
    Prepares input file for QE Phonons calculation, writes input file to workdir. 

    Args:
        prefix (str): prefix of input/output files for SCF + PH calculations.
        structure (Pymatgen Structure or IStructure): Input structure.
        pseudo_dict (dict): A dict of the pseudopotentials to use. Default to None.
        param_dict_scf (dict): A dict containing sections for SCF calculation input file ('system','control','electrons','kpoint_grid')
            and an optional 'kpoint_shift'.
        param_dict_ph  (dict): A dict containing sections for SCF calculation input file ('inputph').
        multE (float): Multiplier for pseudopotentials ecutwfc, ecutrho if not specified in scf_param_dict.
        workdir (str): target directory for writing SCF + PH input files. (default: './phonons').
    """
    os.makedirs(f'{workdir}', exist_ok=True)
        
    pmd_scf = param_dict_scf
    cell = resolve_cell(structure, pmd_scf)
        
    pseudopotentials, min_ecutwfc, min_ecutrho = get_pseudos(structure, pseudo_dict)
    
    pmd_scf['control'].update({'prefix':str(prefix).lower()})
    
    if 'ecutwfc' not in pmd_scf['system'].keys():
        pmd_scf['system'].update({'ecutwfc':min_ecutwfc*multE})
    if 'ecutrho' not in pmd_scf['system'].keys():
        pmd_scf['system'].update({'ecutrho':min_ecutrho*multE})
    
    grid, shift = grid_for_qe(cell, pmd_scf['kpoint_grid'], pmd_scf.get('kpoint_shift', (0, 0, 0)))
    scf_calc = PWInput(structure=cell.structure, pseudo=pseudopotentials,
                               control=pmd_scf['control'], electrons=pmd_scf['electrons'],
                               system=system_for_qe(pmd_scf['system'], cell),kpoints_grid=grid,
                               kpoints_shift=shift)
    
    scf_calc.write_file(f'{workdir}/{prefix}_scf.in')
    logger.info('SCF input file written to %s', workdir)
    
    pmd_ph = param_dict_ph
    
    pmd_ph['inputph'].update({'prefix':f'{str(prefix).lower()}',
                               'fildyn':f'{str(prefix).lower()}.dyn'})
    
    inputph = dict(param_dict_ph['inputph'])
    if all(f'nq{i}' in inputph for i in (1, 2, 3)):  # q-point grid in QE's basis
        nq, _ = grid_for_qe(cell, [inputph[f'nq{i}'] for i in (1, 2, 3)])
        inputph.update({f'nq{i}': nq[i - 1] for i in (1, 2, 3)})

    with open(f'{workdir}/{prefix}_ph.in', 'w+') as f:
        f.write('&inputph\n')
        for item in inputph.items():
            f.write(f'  {item[0]}={to_str(item[1])}' + ',\n')
        f.write(' /\n')
    
    logger.info('PH input file written to %s', workdir)
    
def q2r(prefix, qlist, workdir='./phonons'):
    """
    Prepares input file for QE q2r.x calculation, writes input file to workdir. 

    Args:
        prefix (str): prefix of input/output files for SCF + PH calculations.
        qlist (list): list of q points used in phonon calculations (i.e. [nq1,nq2,nq3] from ph.in).
        workdir (str): path to phonon calculation directory from current working directory.
        
    Returns: 
        fc_file_str (str): Name of force constants output file after running q2r.x.
    """
    fc_postfix = ''

    for i in range(len(qlist)):
        fc_postfix = fc_postfix + str(qlist[i])
    
    q2r_dict = {'fildyn':f"'{str.lower(prefix)}.dyn'",
               'zasr':"'simple'",
               'flfrc':f"'{str.lower(prefix)}.{fc_postfix}.fc'"
               }
    
    fc_file_str = q2r_dict['flfrc']
    
    logger.info('Writing %s/q2r.in; q2r.x will write force constants to %s/%s', workdir, workdir, fc_file_str)
    
    out = []

    for i in list(q2r_dict.keys()):
        out.append(f" {i}={q2r_dict[i]}")
        
    filename = f'{workdir}/q2r.in'
    with open(filename, "w+") as f:
        f.write('&input' + '\n')
        for i in out:
            f.write(i + ',\n')
        f.write('/' + '\n')
    return fc_file_str
    
def read_fc_cell(filename):
    """
    The cell of a q2r.x force-constants file: {'ibrav': ..., 'celldm(i)': ...} and, for
    ibrav = 0, the lattice vectors in angstrom (else None).
    """
    with open(filename) as f:
        head = f.readline().split()
        ibrav = int(head[2])
        celldm = [float(x) for x in head[3:9]]
        system = {'ibrav': ibrav}
        if ibrav == 0:
            at = np.array([[float(x) for x in f.readline().split()] for _ in range(3)])
            return system, at * celldm[0] * BOHR_TO_ANGSTROM
    system.update({f'celldm({i + 1})': v for i, v in enumerate(celldm) if v != 0.0})
    return system, None


def _matdyn_cell(structure, param_dict_scf, fc_path):
    """QECell of the phonon run: from param_dict_scf, else from the force-constants file."""
    if param_dict_scf is not None:
        return resolve_cell(structure, param_dict_scf)
    if os.path.exists(fc_path):
        system, at = read_fc_cell(fc_path)
        if system['ibrav'] != 0:
            return qe_cell(structure, system)
        cell = qe_cell(structure, {'ibrav': 0})
        if not np.allclose(at, structure.lattice.matrix, atol=1e-4):
            raise ValueError(f'{fc_path} was made for a different cell (ibrav = 0, other lattice vectors) '
                             'than this structure.')
        return cell
    auto = qe_cell(structure)
    if not auto.is_identity:
        raise ValueError(f'{fc_path} does not exist yet, so the cell of the phonon run is unknown, and for '
                         f'this structure it matters (automatic ibrav = {auto.ibrav} changes the basis). '
                         'Pass param_dict_scf (the dict given to phonon_input_gen).')
    return auto


def matdyn(prefix, structure, kpath_dict, pseudo_dict, fc_file_str, workdir='phonons', param_dict_scf=None):
    
    """
    Prepares input file for QE matdyn.x calculation, writes input file to workdir. 

    Args:
        prefix (str): prefix of input/output files for SCF + PH calculations.
        structure (Pymatgen Structure or IStructure): Input structure.
        pseudo_dict (dict): A dict of the pseudopotentials to use.
        fc_file_str (str): Name of force constants output file after running q2r.x.
        workdir (str): path to phonon calculation directory from current working directory.
        param_dict_scf (dict): the SCF dict given to phonon_input_gen. The q-path is written in
            crystal coordinates of the phonon run's cell; without this dict that cell is read from
            the force-constants file (an error if neither is available and the basis would change).
        
    Returns: 
        amass_dict (dict): Dictionary of atomic masses.
        qp_dict (dict): q-path dictionary.
    """
    
    pseudopotentials = get_pseudos(structure, pseudo_dict)
    pseudopotentials = pseudopotentials[0]

    matdyn_dict = {'asr':'simple',
                   'flfrq':f'{str.lower(prefix)}.freq'
                  }
    
    phonon_file_str = matdyn_dict['flfrq']
    
    cell = _matdyn_cell(structure, param_dict_scf, os.path.join(workdir, fc_file_str.strip("'\"")))
    qp_dict = kpath_to_qe(kpath_dict, cell)
    
    qpoints_out = qp_dict['kpoints']
    
    
    out = []
    
    out.append(f' flfrc={fc_file_str}')
    out.append(f' q_in_cryst_coord=.TRUE.')
    for i in list(matdyn_dict.keys()):
        out.append(f' {i}={to_str(matdyn_dict[i])}')
    
    filename = f'{workdir}/matdyn.in'
    with open(filename, "w") as f:
        f.write('&input' + '\n')
        for i in out:
            f.write(i + ',\n')
        f.write('/' + '\n')
        f.write(str(len(qpoints_out)) + '\n')
        for i in range(len(qpoints_out)):
            qpi = qpoints_out[i]
            f.write(f'    {qpi[0]:.10f}  {qpi[1]:.10f}  {qpi[2]:.10f}' + ' 1\n')
    
    logger.info('Writing %s/matdyn.in; matdyn.x will write the phonon dispersion to %s', workdir, phonon_file_str)
            
def plot_phonons(prefix, kpath_dict, axis=None, workdir='./phonons', y_min=None, y_max=None, **kwargs):
    """
    Plots the phonon dispersion from matdyn.x output ({prefix}.freq.gp in workdir), in meV.

    Args:
        prefix (str): prefix of input/output files for SCF + PH calculations.
        kpath_dict (dict): dict generated by elphonpy.bands.get_simple_kpath , or modified to similar standard.
        axis (matplotlib Axes): axis to draw on; if None a new figure is created and saved to workdir.
        y_min, y_max (float): plot limits [meV]. Default: the data range (always including 0) plus 5% padding.
        kwargs: hsym_height, color, linestyle, label.
        
    Returns: 
        phonons_dataframe (pandas.DataFrame): The data which the phonons are plotted.
        (axis, phonons_dataframe) when an axis was supplied.
    """
    # kwargs
    hsym_height = kwargs.get('hsym_height', -0.05)
    color = kwargs.get('color', 'b')
    linestyle = kwargs.get('linestyle', '-')
    
    phonons_df = pd.read_csv(f'{workdir}/{str.lower(prefix)}.freq.gp', sep=r"\s+", header=None)
    col_names = ['recip']

    cm_to_meV = 1 / 8.065610

    rng = np.arange(1, int(len(list(phonons_df))))
    for i in rng:
        col_names.append(f'Mode_{i}')

    phonons_df = pd.read_csv(f'{workdir}/{str.lower(prefix)}.freq.gp', names=col_names, sep=r"\s+", header=None)

    # Create axis if none is supplied
    if axis is None:
        fig, axis = plt.subplots(figsize=[4,3], dpi=300)
        chose_ax = False
    # Chose an axis, don't create a new fig, ax
    else:
        chose_ax = True    
    
    mode_columns = [f'Mode_{i}' for i in rng]
    y_min, y_max = _padded_limits(phonons_df[mode_columns].values * cm_to_meV, y_min, y_max, include=0.0)
    
    axis.axhline(0, c='k', ls='--', lw=0.5, alpha=0.5)

    if isinstance(kpath_dict['path_symbols'][0], list):
        for i, high_sym in enumerate(join_last_to_first_latex(kpath_dict['path_symbols'])):
            sym_idx = kpath_dict['path_idx_wrt_kpt'][i]
            x_sym = phonons_df['recip'].iloc[sym_idx]
            axis.axvline(x_sym, lw=0.3, c='k')
            axis.text(x_sym/max(phonons_df['recip']), hsym_height, f'{high_sym}', ha='center', va='center', transform=axis.transAxes) 

    else:
        for i, high_sym in enumerate(kpath_dict['path_symbols']):
            sym_idx = kpath_dict['path_idx_wrt_kpt'][i]
            x_sym = phonons_df['recip'].iloc[sym_idx]
            axis.axvline(x_sym, lw=0.3, c='k')
            axis.text(x_sym/max(phonons_df['recip']), hsym_height, f'{high_sym}', ha='center', va='center', transform=axis.transAxes)

    label = kwargs.get('label', None)
    for i in rng:
        axis.plot(phonons_df['recip'].values,
                  phonons_df[f'Mode_{i}'].values*cm_to_meV,
                  c=color, lw=1, ls=linestyle,
                  label=label if i == 1 else None)
    
    axis.set_ylim(y_min, y_max)
    axis.set_xlim(0,max(phonons_df['recip']))
    axis.set_xticks([])
    
    if chose_ax == False:
        axis.set_ylabel('Energy [meV]')
        fig.tight_layout()
        fig.savefig(f'{workdir}/{prefix}_phonons.png')
    
        return phonons_df

    if chose_ax == True:
        return axis, phonons_df
