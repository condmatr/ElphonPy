import logging
import re
import os
import pandas as pd
import numpy as np
import json
from elphonpy.pw import PWInput, get_ibrav_celldm, resolve_cell, system_for_qe, grid_for_qe
from elphonpy.cell import kpath_to_qe
from elphonpy.pseudo import input_pseudos

logger = logging.getLogger(__name__)


def distance_kpt_spacing(high_sym_kpoints, line_density):
    kpath = []
    sym_kpt_idx = []
    idx = 0
    for i in range(len(high_sym_kpoints)-1):
        if high_sym_kpoints[i] != 'break' and high_sym_kpoints[i+1] != 'break':
            num_pts = np.int64(np.round(line_density*np.linalg.norm(np.array(high_sym_kpoints[i]) - np.array(high_sym_kpoints[i+1])),0))
            kpoints = np.linspace(high_sym_kpoints[i], high_sym_kpoints[i+1], num_pts)
            if i == 0:
                kpath = kpath + kpoints.tolist()
                sym_kpt_idx.append(idx)
                idx += num_pts - 1
                sym_kpt_idx.append(idx)
            else:
                kpath = kpath + kpoints[1:].tolist()
                idx += num_pts - 1
                sym_kpt_idx.append(idx)
        else:
            continue

    return kpath, sym_kpt_idx

def _seekpath(structure, symprec=0.01, angle_tolerance=5, atol=1e-5):
    """
    SeeK-path's path for `structure`, called exactly as pymatgen's KPathSeek does, plus the
    real-space lattice its crystal coordinates refer to, rotated into the structure's frame.
    """
    import itertools
    import spglib
    from seekpath import get_path

    species = [site.species for site in structure]
    unique, numbers = [], []
    for sps, group in itertools.groupby(species):
        if sps in unique:
            numbers.extend([unique.index(sps) + 1] * len(tuple(group)))
        else:
            unique.append(sps)
            numbers.extend([len(unique)] * len(tuple(group)))
    cell = (structure.lattice.matrix, structure.frac_coords, numbers)
    spg_struct = spglib.standardize_cell(cell, to_primitive=False, no_idealize=True, symprec=symprec)
    res = get_path(spg_struct, True, 'hpkot', atol, symprec, angle_tolerance)

    path = [[res['path'][0][0]]]
    for pnum in range(len(res['path']) - 1):
        path[-1].append(res['path'][pnum][1])
        if res['path'][pnum][1] != res['path'][pnum + 1][0]:
            path.append([res['path'][pnum + 1][0]])
    path[-1].append(res['path'][-1][1])

    # rows rotate like the k-points in seekpath.get_path_orig_cell: v_structure_frame = v_std @ R
    lattice = (np.asarray(res['primitive_lattice']) @ np.asarray(res['rotation_matrix'])).tolist()
    return {'kpoints': res['point_coords'], 'path': path}, lattice


def get_simple_kpath(structure, line_density=100, filpath='./kpath.json'):
    """
    Creates the k-path of SeeK-path's first continuous segment (e.g. G-H-N-G-P-H for bcc) and
    returns it in the same format as get_custom_kpath, so it works with every function that takes
    a kpath_dict. Later segments of SeeK-path's path (after a jump) are left out.

    Args:
        structure (Pymatgen Structure or IStructure): Input structure.
        line_density (float): density of points along path per reciprocal unit distance
            (same meaning as in get_custom_kpath).
        filpath (str): where to save the kpath dict as JSON.

    Returns:
        kpath_dict (dict): as get_custom_kpath: 'path_symbols', 'path_kpoints' (crystal
        coordinates of the structure's own reciprocal lattice), 'path_idx_wrt_kpt', 'kpoints',
        'lattice'. Gamma is written '$\\Gamma$'.
    """
    from elphonpy.cell import kpath_basis
    kpath, lattice = _seekpath(structure, symprec=0.01)
    segment = kpath['path'][0]
    if len(kpath['path']) > 1:
        logger.info('SeeK-path segments left out of the k-path: %s',
                    ' | '.join('-'.join(seg) for seg in kpath['path'][1:]))
    # SeeK-path's coordinates refer to its own primitive cell: express them in the structure's basis
    Q = kpath_basis({'lattice': lattice}, structure.lattice.matrix)
    points = [(np.round(np.asarray(kpath['kpoints'][sym]) @ Q, 10) + 0.0).tolist() for sym in segment]
    symbols = ['$\\Gamma$' if sym == 'GAMMA' else sym for sym in segment]
    return get_custom_kpath(structure, {'path_symbols': symbols, 'path_kpoints': points},
                            line_density=line_density, filpath=filpath)


def get_custom_kpath(structure, symbol_kpoints_dict, line_density=100, filpath='./kpath.json'):
    """
    Creates kpath for desired structure using SeeKPath, outputs kpath dictionary. 

    Args:
        structure (Pymatgen Structure or IStructure): Input structure.
        symbol_kpoints_dict (dict): A dictionary containing 'path_symbols':a list of symbol strings.
                                                            'path_kpoints':a list of path kpoints.  
        e.g.
        symbol_kpoints_dict = {'path_symbols':['W','L','$\\Gamma$','X','W','K'],
                               'path_kpoints':[[0.500, 0.250, 0.750],
                                               [0.500, 0.500, 0.500],
                                               [0.000, 0.000, 0.000],
                                               [0.500, 0.000, 0.500],
                                               [0.500, 0.250, 0.750],
                                               [0.625, 0.250, 0.625]
                                              ]}
        line_density (float): density of points along path per reciprocal unit distance.
        
    Returns:
        kpath_dict (dict): Dictionary containing kpath information. 'lattice' records the
        structure's lattice, whose reciprocal basis the crystal coordinates refer to.
    """
    
    recip_lat = structure.lattice.reciprocal_lattice

    kpoints = np.array(symbol_kpoints_dict['path_kpoints'])

    all_kp = []

    for i in range(len(kpoints)-1):

        kpi = kpoints[i]
        kpf = kpoints[i+1]

        weight = round(recip_lat.get_all_distances(kpi, kpf)[0][0]*line_density)

        kp_section = np.concatenate((np.linspace(kpi[0], kpf[0], weight).reshape(-1,1), np.linspace(kpi[1],kpf[1], weight).reshape(-1,1), np.linspace(kpi[2],kpf[2], weight).reshape(-1,1)), axis=1)
        all_kp.append(kp_section)

    kp_arrays = np.vstack(all_kp)
    
    kp_sym = symbol_kpoints_dict['path_symbols']
    path_kp = symbol_kpoints_dict['path_kpoints']
    kp_sym_idx = []
    kpt_out = []

    j = 0
    for i in range(len(kp_arrays)-1):

        kpt = kp_arrays[i]

        if not np.allclose(kpt, kp_arrays[i+1], rtol=1e-08,atol=1e-08):
            kpt_out.append(kpt.tolist())
        if np.allclose(kpt, path_kp[j], rtol=1e-08,atol=1e-08):
            if i == 0:
                kp_sym_idx.append(0)
            else:
                kp_sym_idx.append(i-j+1)
            j+=1

    kp_sym_idx.append(len(kp_arrays)-j)
    kpt_out.append(kp_arrays[-1].tolist())

    kpath_dict = {'path_symbols':kp_sym,
                  'path_kpoints':path_kp,
                  'path_idx_wrt_kpt':kp_sym_idx,
                  'kpoints':kpt_out,
                  'lattice':structure.lattice.matrix.tolist()}
    with open(filpath, 'w') as f:
        json.dump(kpath_dict, f, default=int)
    return kpath_dict


def bands_input_gen(prefix, structure, pseudos, param_dict_scf, param_dict_bands, kpath_dict, workdir='./bands'):
    """
    Prepares input files for QE Bands calculation, writes input file to workdir. 

    Args:
        prefix (str): prefix of input/output files for SCF + NSCF bands calculations.
        structure (Pymatgen Structure or IStructure): Input structure.
        pseudos (str or list of str): folder holding one .upf file per element, or a list of .upf
            files; pseudo_dir is written relative to workdir unless a 'control' dict sets it.
        param_dict_scf (dict): A dict containing sections for SCF calculation input file ('system','control','electrons','kpoint_grid')
            and an optional 'kpoint_shift'. 'system' must contain ecutwfc and ecutrho.
        param_dict_bands (dict): A dict containing sections for NSCF bands calculation input file ('system','control','electrons').
            'system' must contain ecutwfc and ecutrho.
        kpath_dict (dict): dict generated by elphonpy.bands.get_simple_kpath , or modified to similar standard.
        line_density (float): density of points along path per reciprocal unit distance.
        workdir (str): target directory for writing SCF + NSCF bands input files. (default: './phonons').
    """
    os.makedirs(workdir, exist_ok=True)
        
    pmd_scf = param_dict_scf
    pmd_bands = param_dict_bands

    pseudopotentials, control_scf = input_pseudos(structure, pseudos, pmd_scf, workdir, 'param_dict_scf')
    _, control_bands = input_pseudos(structure, pseudos, pmd_bands, workdir, 'param_dict_bands')
    cell = resolve_cell(structure, pmd_scf)

    kp_out = kpath_to_qe(kpath_dict, cell)['kpoints']

    # the bands run uses the scf cell unless its own dict sets ibrav
    bands_system = dict(pmd_bands['system'])
    if 'ibrav' not in bands_system:
        bands_system.update({k: v for k, v in system_for_qe(pmd_scf['system'], cell).items()
                             if k == 'ibrav' or k.startswith('celldm(') or k in ('A', 'B', 'C', 'cosAB', 'cosAC', 'cosBC')})

    grid, shift = grid_for_qe(cell, pmd_scf['kpoint_grid'], pmd_scf.get('kpoint_shift', (0, 0, 0)))
    scf_calc = PWInput(structure=cell.structure, pseudo=pseudopotentials, control=control_scf,
                       electrons=pmd_scf['electrons'], system=system_for_qe(pmd_scf['system'], cell), cell=None,
                       kpoints_grid=grid, kpoints_shift=shift, ions=None)
    scf_calc.write_file(f'{workdir}/{prefix}_scf.in')

    bands_calc =  PWInput(structure=cell.structure, pseudo=pseudopotentials,
                          control=control_bands, electrons=pmd_bands['electrons'],
                          system=bands_system)
    temp = str(bands_calc).splitlines(keepends=True)
    for i, line in enumerate(temp):
        if 'K_POINTS' in line:
            temp.remove(temp[i])
            temp.remove(temp[i])
    
    with open(f'{workdir}/{prefix}_bands.in', 'w+') as f:
        for i in temp:
            f.write(i)
        f.write('\nK_POINTS crystal\n')
        f.write(f"{len(kp_out)}\n")
        for i in range(len(kp_out)):
            kpi = kp_out[i]
            f.write(f'    {kpi[0]:.8f}  {kpi[1]:.8f}  {kpi[2]:.8f}' + ' 1\n')


    with open(f'{workdir}/{prefix}_bandsx.in', 'w+') as f:
        f.write('&bands\n')
        f.write(f"  prefix = '{prefix.lower()}'\n  outdir = './'\n  filband = '{prefix}_band.dat'\n")
        f.write('/\n')

def get_fermi_e(filename):
    """
    Pulls the Fermi energy from a pw.x output file (scf, nscf, relax).

    The last value in the file is returned, so a relax output gives the final structure's. With
    fixed occupations (insulators), where pw.x prints no Fermi energy, the highest occupied level
    is returned.

    Args:
        filename (str): Path to directory and file name to get Fermi Energy from.

    Returns:
        fermi_energy (float): Fermi energy from calculation [eV].
    """
    number = r'(-?\d+\.\d*(?:[eE][-+]?\d+)?)'
    fermi, two_fermi, homo = None, None, None
    with open(filename, errors='replace') as f:
        for line in f:
            if 'Fermi energ' in line:
                m = re.search(r'the Fermi energy is\s+' + number, line)
                if m:
                    fermi, two_fermi, homo = float(m.group(1)), None, None
                    continue
                m = re.search(r'Fermi energies are\s+' + number + r'\s+' + number, line)
                if m:
                    fermi, two_fermi, homo = None, (float(m.group(1)), float(m.group(2))), None
            elif 'highest occupied' in line:
                m = re.search(r'level(?:s)?\s*\(ev\):\s*' + number, line)
                if m:
                    fermi, two_fermi, homo = None, None, float(m.group(1))
    if fermi is not None:
        return fermi
    if two_fermi is not None:
        raise ValueError(f'{filename} gives two Fermi energies (spin up {two_fermi[0]} eV, spin down '
                         f'{two_fermi[1]} eV; fixed total magnetization); choose one.')
    if homo is not None:
        return homo
    raise ValueError(f'No Fermi energy (or highest occupied level) found in {filename}.')

def parse_filband(filband, npl=10, save=True, save_dir='./bands'):
    """
    Parser for filband output from bands.x calculation. 

    Args:
        filband (str): Path to directory and filename for filband file output from bands.x calculation.
        npl (int): number per line (bands.x calculation: 10, matdyn.x calculation: 6).
        save (bool): Whether to save parsed data formatted for easy access later by pandas.
        save_dir (str): directory to save reformatted_bands.json file if save == True.
    Returns:
        bands_df (pandas DataFrame): parsed band data.
        nbnd (int): number of bands found in filband file.
        kinfo (list): list of kpoints from which reciprocal distance was calculated.
    """
    f=open(filband,'r')
    lines = f.readlines()

    header = lines[0].strip()
    line = header.strip('\n')
    shape = re.split('[,=/]', line)
    nbnd = int(shape[1])
    nks = int(shape[3])
    eig = np.zeros((nks, nbnd), dtype=np.float32)

    dividend = nbnd
    divisor = npl
    div = nbnd // npl + 1 if nbnd % npl == 0 else nbnd // npl + 2 
    kinfo=[]
    for index, value in enumerate(lines[1:]):
        value = value.strip(' \n')
        quotient = index // div
        remainder = index % div

        if remainder == 0:
            kinfo.append([float(x) for x in value.split()])
        else:
            value = re.split('[ ]+', value)
            a = (remainder - 1) * npl
            b = a + len(value)
            eig[quotient][a:b] = value
    f.close()
    
    recip_dis = 0
    recip = [0]
    for i in range(1, len(kinfo)):
        a = kinfo[i-1]
        b = kinfo[i]
        dis_a_b = np.sqrt((b[0]-a[0])**2 + (b[1]-a[1])**2 + (b[2]-a[2])**2)
        recip_dis += dis_a_b
        recip.append(recip_dis)
    
    recip = np.array(recip)
    col_names = ['recip']
    band_names = [str(x) for x in range(0,nbnd)]
    for name in band_names:
        col_names.append(name)
    bands_df = pd.DataFrame(np.hstack((recip.reshape(-1,1), eig)), columns=col_names)
    
    if save == True:
        bands_df.to_json(f'{save_dir}/bands_reformatted.json')
    
    return bands_df, nbnd, kinfo

def latexify(symbol):
    if '_' in symbol:
        parts = symbol.split('_')
        return f"{parts[0]}$_{{{parts[1]}}}$"
    if symbol == 'GAMMA':
        return '$\\Gamma$'
    else:
        return symbol

def join_last_to_first_latex(lst):

    lst_latexified = [[latexify(symbol) for symbol in inner_list] for inner_list in lst]

    result = []
    for i in range(len(lst_latexified)):
        inner_list = lst_latexified[i]
        if i < len(lst_latexified) - 1:
            joined_element = inner_list[-1] + '|' + lst_latexified[i + 1][0]
            result.extend(inner_list[:-1] + [joined_element])
            lst_latexified[i + 1] = lst_latexified[i + 1][1:]
        else:
            result.extend(inner_list)
    return result

def _padded_limits(values, y_min=None, y_max=None, pad=0.05, include=None):
    """
    Default y-limits for a plot: the range of the plotted data (optionally extended to
    include the value `include`, e.g. 0) padded by `pad` of the range on each side.
    Limits given explicitly (not None) are returned unchanged.
    """
    values = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(values), np.nanmax(values)
    if include is not None:
        lo, hi = min(lo, include), max(hi, include)
    span = (hi - lo) or 1.0
    if y_min is None:
        y_min = lo - pad * span
    if y_max is None:
        y_max = hi + pad * span
    return y_min, y_max


def plot_bands(prefix, filband, fermi_e, kpath_dict, axis=None, y_min=None, y_max=None, savefig=True, save_dir='./bands',
               dos=None, dos_axis=None, dos_kwargs=None, **kwargs):
    """
    Plots electronic band structure from y_min to y_max.

    Args:
        prefix (str): prefix of output files for NSCF bands calculations
        filband (str): Path to directory and filename for filband file output from bands.x calculation.
        kpath_dict (dict): dict generated by elphonpy.bands.get_simple_kpath , or modified to similar standard.
        fermi_e (float): Fermi energy in eV.
        y_min (float): lower limit of the plot, E - E_F [eV]. Default: lowest plotted band energy minus 5% of the range.
        y_max (float): upper limit of the plot, E - E_F [eV]. Default: highest plotted band energy plus 5% of the range.
        savefig (bool): Whether or not to save fig as png.
        savedir (str): path to save directory if savefig == True. (default=./bands)
        dos: optional density of states drawn in a narrow panel to the right, sharing the energy
            axis: anything elphonpy.dos.plot_dos accepts (e.g. elphonpy.dos.read_dos of a dos.x or
            pdos_tot file, the dict from parse_projected_dos, {label: (energy, values)}, or a list
            of these). Its energies are taken as absolute, like the bands: fermi_e is subtracted
            from both. Without an axis a two-panel figure is made (saved as {prefix}_bands.png).
        dos_axis (matplotlib Axes): where to draw the DOS when axis is given (required then).
        dos_kwargs (dict): passed to plot_dos, e.g. {'columns': ['s', 'pz'], 'norm': structure,
            'colors': [...], 'dos_max': 2}; {'fermi_e': 0} for DOS energies already shifted.

    Returns:
        bands_df (pandas DataFrame): Dataframe containing parsed band data.
        (axis, bands_df) when an axis was supplied.
    """
    # import matplotlib
    import matplotlib.pyplot as plt
    from elphonpy.dos import plot_dos, _dos_panel_args, _dos_figure
    _dos_panel_args(dos, axis, dos_axis)

    # kwargs
    hsym_height = kwargs.get('hsym_height', -0.05)
    color = kwargs.get('color', 'b')
    linestyle = kwargs.get('linestyle', '-')
    
    # pull in data from filband data file produced by bands.x
    bands_df, nbnds, kinfo = parse_filband(filband, npl=10, save_dir=save_dir)

    # Create axis if none is supplied
    if axis is None:
        if dos is None:
            fig, axis = plt.subplots(figsize=[4,3], dpi=300)
        else:
            fig, axis, dos_axis = _dos_figure()
        chose_ax = False
    # Chose an axis, don't create a new fig, ax
    else:
        chose_ax = True

    # bands drawn below (E - E_F); default limits follow the plotted data
    plotted_bands = [f'{idx}' for idx in range(nbnds)]
    y_min, y_max = _padded_limits(bands_df[plotted_bands].values - fermi_e, y_min, y_max)

    # Gotta do this for broken kpaths, not sure how to improve to make this more readable/predictable when modifying
    if isinstance(kpath_dict['path_kpoints'][0][0], list):
        for i, high_sym in enumerate(join_last_to_first_latex(kpath_dict['path_symbols'])):
            sym_idx = kpath_dict['path_idx_wrt_kpt'][i]
            x_sym = bands_df['recip'].iloc[sym_idx]
            axis.axvline(x_sym, lw=0.3, c='k')
            axis.text(x_sym/max(bands_df['recip']), hsym_height, f'{high_sym}', ha='center', va='center', transform=axis.transAxes)
    
    # Normal routine for continuous kpath
    else:
        for i, high_sym in enumerate(latexify(kpath_dict['path_symbols'])):
            sym_idx = kpath_dict['path_idx_wrt_kpt'][i]
            x_sym = bands_df['recip'].iloc[sym_idx]
            axis.axvline(x_sym, lw=0.3, c='k')
            axis.text(x_sym/max(bands_df['recip']), hsym_height, f'{high_sym}', ha='center', va='center', transform=axis.transAxes)

    # plot bands from bands_df, reference zero to the Fermi level supplied from fermi_e variable
    for band in plotted_bands:
        axis.plot(bands_df['recip'], bands_df[band].values - fermi_e, lw=1, c=color, ls=linestyle)

    # plot a horizontal line denoting the Fermi level (0 eV)
    axis.axhline(0, ls='dashed', c='k', lw=0.5 )

    # set ax limits
    axis.set_ylim(y_min,y_max)

    if dos is not None:
        plot_dos(dos, axis=dos_axis, **{'fermi_e': fermi_e, 'e_min': y_min, 'e_max': y_max, **(dos_kwargs or {})})
        if not chose_ax:
            dos_axis.set_xlabel('DOS')

    # If an ax is not chose, return the fig, ax, bands_df
    if chose_ax==True:
        axis.set_xlim(0,max(bands_df['recip']))
        axis.xaxis.set_visible(False)
        
        return axis, bands_df
    # if not, return just the bands_df
    else:
        axis.set_xlim(0,max(bands_df['recip']))
        axis.xaxis.set_visible(False)
        axis.set_ylabel('E - E$_{F}$ [eV]')
        
        # save the figure if required
        if savefig == True:
            fig.tight_layout()
            fig.savefig(f'{save_dir}/{prefix}_bands.png')
            
        return bands_df
        
def wannier_windows_info(bands_df, fermi_e, save_dir='./bands'):
    """
    Saves a data file with fermi energy, and band minimum and band maximum for each band in band directory for ease of setting 
    wannier90 disentanglement windows in epw calculation step.
    
    Generates wannier_info.dat file in save_dir

    Args:
        band_df (bool): Whether or not to save fig as png.
        savedir (str): path to save directory.
    """
       
    with open(f'{save_dir}/wannier_info.dat', 'w+') as f:
        f.write(f'Fermi Energy (SCF): {fermi_e}\n')
        f.write(f'band#       min(eV)       max(eV)\n')
        for band in range(0, len(bands_df.columns)-1):
            band_min, band_max = np.min(bands_df[f'{band}'].values), np.max(bands_df[f'{band}'].values) 
            f.write(f'{band+1}      {band_min:.5f}      {band_max:.5f}\n')
