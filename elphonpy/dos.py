"""
Electronic and phonon densities of states: readers for the QE/EPW output files, and plot_dos,
which draws DOS curves (energy on the vertical axis by default) on their own or next to a band
structure / phonon dispersion (see the dos= argument of plot_bands and plot_phonons).

Every reader returns a pandas DataFrame with an 'energy' column plus one column per curve, the
same layout plot_dos takes, so data from elsewhere can be plotted by building such a DataFrame
(or by passing {label: (energy, values)}).
"""
import logging
import re
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CM_TO_MEV = 1 / 8.065610  # same factor plot_phonons uses


def _first_lines(filename):
    with open(filename) as f:
        header = f.readline()
        first = f.readline().split()
    return header, first


def read_dos(filename):
    """
    Reads an electronic DOS file: dos.x output ({prefix}.dos / fildos) or projwfc.x's total
    {filpdos}.pdos_tot.

    Args:
        filename (str): path to the file.

    Returns:
        pandas.DataFrame: 'energy' [eV, absolute: not shifted by the Fermi energy] and the file's
        columns, named after its header: dos.x gives 'dos', 'int_dos' (or 'dosup', 'dosdw',
        'int_dos' with nspin = 2); pdos_tot gives 'dos', 'pdos' (or 'dosup', 'dosdw', 'pdosup',
        'pdosdw'). For dos.x files the Fermi energy in the header is kept in df.attrs['fermi_e'].
    """
    header, first = _first_lines(filename)
    if not header.lstrip().startswith('#') or 'E (eV)' not in header:
        raise ValueError(f'{filename} does not start with a dos.x / projwfc.x header ("# E (eV) ..."): '
                         f'{header.strip()!r}')
    if header.lstrip('# ').split()[:1] == ['ik']:
        raise ValueError(f'{filename} is k-resolved (kresolveddos = .true.); read_dos reads only '
                         'k-integrated files.')
    body = header.split('EFermi')[0]
    names = ['energy'] + [('int_dos' if n == 'Int dos' else n.lower())
                          for n in re.findall(r'(Int dos|[A-Za-z]+)\(E\)', body)]
    if len(names) != len(first):
        raise ValueError(f'{filename} has {len(first)} columns but its header names {len(names)} '
                         f'({header.strip()}); read_dos cannot read this layout.')
    df = pd.read_csv(filename, skiprows=1, sep=r'\s+', names=names, header=None)
    match = re.search(r'EFermi\s*=\s*(-?\d+\.?\d*)', header)
    if match:
        df.attrs['fermi_e'] = float(match.group(1))
    return df


def read_phdos(filename):
    """
    Reads a phonon DOS file, converting to meV (the unit of plot_phonons).

    Two layouts are recognised:
      - matdyn.x with dos = .true. (fldos, e.g. from elphonpy.ph.matdyn_dos): frequency in cm^-1,
        total DOS, then one projected DOS per atom. Converted to 'energy' [meV], 'dos' and
        'atom_1', 'atom_2', ... [states/meV]; normalised to 3*nat as matdyn writes it.
      - EPW {prefix}.phdos.NN.T (one file per electron smearing NN): 'energy' [meV], then one
        column per phonon smearing, 'dos_1', 'dos_2', ... in the order of EPW's degaussq values
        (degaussq, degaussq + delta_qsmear, ...) [states/meV].

    Args:
        filename (str): path to the file.

    Returns:
        pandas.DataFrame with 'energy' [meV] and the DOS columns above.
    """
    header, first = _first_lines(filename)
    if 'Frequency' in header:
        ncols = len(first)
        names = ['energy', 'dos'] + [f'atom_{i}' for i in range(1, ncols - 1)]
        df = pd.read_csv(filename, skiprows=1, sep=r'\s+', names=names, header=None)
        df['energy'] = df['energy'] * CM_TO_MEV
        for c in names[1:]:
            df[c] = df[c] / CM_TO_MEV
        return df
    try:
        values = [float(x) for x in header.split()]
    except ValueError:
        values = []
    if len(values) < 2:
        raise ValueError(f'{filename} is neither a matdyn.x DOS file ("# Frequency[cm^-1] DOS PDOS") nor '
                         f'an EPW phdos file (columns of numbers): {header.strip()!r}')
    names = ['energy'] + [f'dos_{i}' for i in range(1, len(values))]
    return pd.read_csv(filename, sep=r'\s+', names=names, header=None)


def _curves(dos, columns):
    """(label, energy, values) for every curve in the forms plot_dos accepts."""
    if isinstance(dos, (list, tuple)):
        return [c for item in dos for c in _curves(item, columns)]
    if isinstance(columns, str):
        columns = [columns]
    if isinstance(dos, pd.DataFrame):
        if 'energy' not in dos.columns:
            raise ValueError(f"A DOS DataFrame needs an 'energy' column; it has {list(dos.columns)}.")
        if columns is None:
            columns = ['dos'] if 'dos' in dos.columns else [c for c in dos.columns
                                                            if c not in ('energy', 'int_dos')]
        missing = [c for c in columns if c not in dos.columns]
        if missing:
            raise ValueError(f'Columns {missing} are not in the DOS data (columns: {list(dos.columns)}).')
        return [('Total' if c == 'dos' else str(c), dos['energy'].values, dos[c].values) for c in columns]
    if isinstance(dos, dict):
        curves = []
        for key, value in dos.items():
            if isinstance(value, pd.DataFrame):  # parse_projected_dos: {element: DataFrame}
                cols = columns if columns is not None else ['ldos']
                element = str(key).capitalize()
                curves.extend((element if c == 'ldos' else f'{element}:{c}', value['energy'].values,
                               value[c].values) for c in cols if c in value.columns)
            else:  # {label: (energy, values)}
                energy, values = value
                curves.append((str(key), np.asarray(energy, dtype=float), np.asarray(values, dtype=float)))
        if columns is not None:
            frames = [v for v in dos.values() if isinstance(v, pd.DataFrame)]
            missing = [c for c in columns if frames and not any(c in f.columns for f in frames)]
            if missing:
                raise ValueError(f'Columns {missing} are in none of the projected DOS DataFrames.')
        return curves
    raise TypeError('dos must be a DataFrame with an energy column (read_dos, read_phdos), the dict from '
                    'parse_projected_dos, a dict {label: (energy, values)}, or a list of these; '
                    f'got {type(dos).__name__}.')


def plot_dos(dos, fermi_e=0.0, axis=None, columns=None, labels=None, colors=None, norm=None,
             e_min=None, e_max=None, dos_max=None, energy_axis='y', zero_line=True,
             energy_label='E - E$_{F}$ [eV]', **kwargs):
    """
    Plots densities of states. Energy is on the vertical axis by default, so the plot can sit next
    to a band structure or phonon dispersion (plot_bands and plot_phonons do that with dos=).

    Args:
        dos: what to plot, any of
            - a DataFrame with an 'energy' column (read_dos, read_phdos, or your own);
            - the dict returned by elphonpy.proj.parse_projected_dos ({element: DataFrame});
            - a dict {label: (energy, values)} of your own arrays;
            - a list of the above, plotted together.
        fermi_e (float): subtracted from every energy (0 for phonons or data already shifted).
        axis (matplotlib Axes): axis to draw on; if None a new figure is made.
        columns (str or list): columns to plot from each DataFrame. Default: 'dos' if there is one,
            else every column but 'energy' and 'int_dos'; for parse_projected_dos data, each
            element's total 'ldos' (give e.g. ['s', 'pz'] for orbitals; elements without a column
            are skipped). For EPW phdos choose the phonon smearing, e.g. columns='dos_5'.
        labels (list): legend labels, one per curve, replacing the default (the column name, 'Total' for
            'dos', or Element / Element:column for parse_projected_dos data).
        colors (str or list): one color for all curves, or one per curve. Default: matplotlib's cycle.
        norm: divide every DOS by this: a number, or a pymatgen Structure to get the DOS per atom.
            Default None: values as in the file.
        e_min, e_max (float): energy limits (after subtracting fermi_e). Default: the data range.
        dos_max (float): upper DOS limit. Default: the largest DOS within the energy limits plus 5%.
        energy_axis (str): 'y' (default) or 'x'.
        zero_line (bool): draw a dashed line at energy 0 (the Fermi level).
        energy_label (str): energy axis label, set only when plot_dos makes its own figure.
        kwargs: passed to matplotlib's plot for every curve (e.g. lw, ls, alpha).

    Returns:
        matplotlib Axes the DOS was drawn on.
    """
    import matplotlib.pyplot as plt

    if energy_axis not in ('x', 'y'):
        raise ValueError("energy_axis must be 'x' or 'y'")
    curves = _curves(dos, columns)
    if labels is not None:
        if len(labels) != len(curves):
            raise ValueError(f'{len(labels)} labels given for {len(curves)} curves '
                             f'({[c[0] for c in curves]}).')
        curves = [(lab, e, v) for lab, (_, e, v) in zip(labels, curves)]
    if colors is None or isinstance(colors, str):
        colors = [colors] * len(curves)
    elif len(colors) != len(curves):
        raise ValueError(f'{len(colors)} colors given for {len(curves)} curves.')

    if norm is None:
        divisor = 1.0
    elif hasattr(norm, 'num_sites'):
        divisor = float(norm.num_sites)
    else:
        divisor = float(norm)

    own_fig = axis is None
    if own_fig:
        _, axis = plt.subplots(figsize=[2, 3] if energy_axis == 'y' else [4, 3], dpi=300)

    line_kwargs = {'lw': 1, **kwargs}
    shifted = []
    for (label, energy, values), color in zip(curves, colors):
        energy = np.asarray(energy, dtype=float) - fermi_e
        values = np.asarray(values, dtype=float) / divisor
        shifted.append((energy, values))
        xy = (values, energy) if energy_axis == 'y' else (energy, values)
        axis.plot(*xy, label=label, c=color, **line_kwargs)

    all_e = np.concatenate([e for e, _ in shifted])
    lo_e = np.nanmin(all_e) if e_min is None else e_min
    hi_e = np.nanmax(all_e) if e_max is None else e_max
    visible = [v[(e >= lo_e) & (e <= hi_e)] for e, v in shifted]
    visible = np.concatenate(visible) if visible else np.array([])
    if visible.size:
        lo_d = min(0.0, np.nanmin(visible))
        hi_d = np.nanmax(visible)
        hi_d = hi_d + 0.05 * ((hi_d - lo_d) or 1.0)
    else:
        lo_d, hi_d = 0.0, 1.0
    if dos_max is not None:
        hi_d = dos_max

    if zero_line:
        (axis.axhline if energy_axis == 'y' else axis.axvline)(0, ls='dashed', c='k', lw=0.5)
    if energy_axis == 'y':
        axis.set_ylim(lo_e, hi_e)
        axis.set_xlim(lo_d, hi_d)
    else:
        axis.set_xlim(lo_e, hi_e)
        axis.set_ylim(lo_d, hi_d)

    if len(curves) > 1 or labels is not None:
        axis.legend(fontsize=6)
    if own_fig:
        (axis.set_xlabel if energy_axis == 'y' else axis.set_ylabel)('DOS')
        (axis.set_ylabel if energy_axis == 'y' else axis.set_xlabel)(energy_label)
    return axis


def _dos_panel_args(dos, axis, dos_axis):
    """Checks the dos / axis / dos_axis combination given to plot_bands or plot_phonons."""
    if dos is None and dos_axis is not None:
        raise ValueError('dos_axis was given but no dos to draw on it.')
    if dos is not None and axis is not None and dos_axis is None:
        raise ValueError('With an axis given, a DOS needs its own axis too: pass dos_axis= '
                         '(e.g. the narrow right-hand panel of your figure).')
    if dos is not None and axis is None and dos_axis is not None:
        raise ValueError('dos_axis was given without axis; pass both, or neither to get a new figure.')


def _dos_figure():
    """New figure: dispersion panel and a narrow DOS panel sharing the energy axis."""
    import matplotlib.pyplot as plt
    fig, (axis, dos_axis) = plt.subplots(1, 2, figsize=[5, 3], dpi=300, sharey=True,
                                         gridspec_kw={'width_ratios': [3, 1]})
    return fig, axis, dos_axis
