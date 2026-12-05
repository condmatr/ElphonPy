"""
Pseudopotentials: find the UPF file for each element and read what QE needs from its header.

Generators take `pseudos`, either
    - a folder ('pseudo', '../pseudo'): each .upf/.UPF in it is identified by the element written
      inside the file, so a folder may hold any file names but only one file per element, or
    - a list of .upf paths, to pick particular files (e.g. from a library folder with several per
      element). pw.x reads all pseudopotentials from one pseudo_dir, so they must share a folder.
Paths are relative to the current directory (the notebook's). Cutoffs are not taken from the
files: ecutwfc and ecutrho are always given in the calculation's system dict.
"""
import logging
import os
import re
import warnings
from dataclasses import dataclass

logger = logging.getLogger(__name__)

UPF_SUFFIXES = ('.upf',)

# exchange-correlation names: QE's short name for the common 4-part UPF descriptions
_FUNCTIONALS = {
    ('SLA', 'PZ', 'NOGX', 'NOGC'): 'PZ',
    ('SLA', 'PW', 'NOGX', 'NOGC'): 'PW',
    ('SLA', 'PW', 'PBX', 'PBC'): 'PBE',
    ('SLA', 'PW', 'PBE', 'PBE'): 'PBE',
    ('SLA', 'PW', 'PSX', 'PSC'): 'PBESOL',
    ('SLA', 'PW', 'GGX', 'GGC'): 'PW91',
    ('SLA', 'LYP', 'B88', 'BLYP'): 'BLYP',
}
_ALIASES = {'LDA': 'PZ', 'PERDEW-ZUNGER': 'PZ', 'PBE-SOL': 'PBESOL'}


def _functional(text):
    """QE-style short name of an exchange-correlation description, or the cleaned text if unknown."""
    tokens = text.upper().split()
    if len(tokens) >= 4 and tuple(tokens[:4]) in _FUNCTIONALS:
        return _FUNCTIONALS[tuple(tokens[:4])]
    name = ' '.join(tokens)
    return _ALIASES.get(name, name)


@dataclass(frozen=True)
class Pseudo:
    """One pseudopotential file and its header."""
    path: str               # absolute path
    element: str
    z_valence: float
    pseudo_type: str        # 'NC', 'SL', 'US', 'PAW', ...
    functional: str         # QE short name when recognised (PBE, PZ, PBESOL, ...)
    relativistic: str       # 'scalar', 'full', 'no', or None when the file does not say (UPF v1)

    @property
    def filename(self):
        return os.path.basename(self.path)

    @property
    def folder(self):
        return os.path.dirname(self.path)


def read_upf(path):
    """
    Reads the header of a UPF file (version 1 or 2).

    Args:
        path (str): path to the .upf file.

    Returns:
        Pseudo
    """
    path = os.path.abspath(os.path.expanduser(str(path)))
    with open(path, errors='replace') as f:
        head, started = [], False
        for line in f:
            head.append(line)
            started = started or '<PP_HEADER' in line
            if '</PP_HEADER>' in line or (started and '/>' in line):
                break
        text = ''.join(head)
    m = re.search(r'<PP_HEADER\b(.*?)(/?)>', text, re.S)
    if m is None:
        raise ValueError(f'{path} has no <PP_HEADER>; is it a UPF file?')
    if m.group(2) == '/' or '=' in m.group(1):  # UPF v2: attributes
        attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', m.group(1)))
        try:
            return Pseudo(path=path, element=attrs['element'].strip(),
                          z_valence=float(attrs['z_valence'].replace('D', 'E').replace('d', 'e')),
                          pseudo_type=attrs.get('pseudo_type', '').strip().upper(),
                          functional=_functional(attrs.get('functional', '')),
                          relativistic=(attrs.get('relativistic') or '').strip().lower() or None)
        except KeyError as e:
            raise ValueError(f'{path}: PP_HEADER has no {e.args[0]}') from None
    # UPF v1: one value per line, then a label; order fixed by the format
    body = text[m.end():].split('</PP_HEADER>')[0]
    lines = [l for l in body.splitlines() if l.strip()]
    labelled = {}
    for l in lines:
        for key, label in (('element', 'Element'), ('type', 'pseudopotential'),
                           ('functional', 'Exchange-Correlation'), ('z', 'Z valence')):
            if label.lower() in l.lower() and key not in labelled:
                labelled[key] = l[:l.lower().index(label.lower())].strip()
    try:
        ptype = labelled['type'].split()[0].upper()
        return Pseudo(path=path, element=labelled['element'].split()[0].capitalize(),
                      z_valence=float(labelled['z'].split()[0].replace('D', 'E').replace('d', 'e')),
                      pseudo_type=ptype, functional=_functional(labelled['functional']),
                      relativistic=None)
    except (KeyError, IndexError, ValueError):
        raise ValueError(f'{path}: could not read the UPF v1 header') from None


def _is_upf(name):
    return name.lower().endswith(UPF_SUFFIXES)


def find_pseudos(structure, pseudos):
    """
    The pseudopotential for each element of a structure.

    Args:
        structure (Pymatgen Structure or IStructure): Input structure.
        pseudos (str or list of str): a folder holding one UPF file per element, or a list of UPF
            files (all in one folder).

    Returns:
        dict: element symbol -> Pseudo, for the elements of the structure.
    """
    if isinstance(pseudos, dict):
        raise TypeError('Pseudo dicts are no longer used: pass the folder holding the .upf files '
                        "(e.g. pseudos='pseudo'), or a list of .upf files, and give ecutwfc and "
                        "ecutrho in the system dict.")
    if isinstance(pseudos, (str, os.PathLike)):
        folder = os.path.expanduser(str(pseudos))
        if not os.path.isdir(folder):
            if os.path.isfile(folder) and _is_upf(folder):
                files = [folder]
            else:
                raise FileNotFoundError(f'Pseudopotential folder {folder!r} not found (relative paths '
                                        f'start from the current working directory).')
        else:
            files = sorted(os.path.join(folder, n) for n in os.listdir(folder) if _is_upf(n))
        from_folder = os.path.isdir(folder)
    else:
        files = [os.path.expanduser(str(p)) for p in pseudos]
        from_folder = False
        for p in files:
            if not os.path.isfile(p):
                raise FileNotFoundError(f'Pseudopotential file {p!r} not found (relative paths start '
                                        f'from the current working directory).')

    wanted = sorted({site.specie.symbol for site in structure})
    by_element = {}
    for p in files:
        try:
            ps = read_upf(p)
        except ValueError:
            if from_folder:  # stray file in a folder: only matters if it was needed
                logger.info('Skipping %s: not a readable UPF file', p)
                continue
            raise
        by_element.setdefault(ps.element, []).append(ps)

    chosen = {}
    for el in wanted:
        found = by_element.get(el, [])
        if not found:
            where = f'folder {pseudos!r}' if from_folder else 'the files given'
            raise ValueError(f'No pseudopotential for {el} in {where}.')
        if len(found) > 1:
            names = ', '.join(repr(p.filename) for p in found)
            example = os.path.join(str(pseudos), found[0].filename) if from_folder else found[0].filename
            raise ValueError(f'Several pseudopotentials for {el} ({names}). Pass a list of the files '
                             f'to use, e.g. pseudos=[{example!r}, ...].')
        chosen[el] = found[0]

    folders = {p.folder for p in chosen.values()}
    if len(folders) > 1:
        shown = sorted(os.path.relpath(f) for f in folders)
        raise ValueError(f'The pseudopotentials are in different folders ({shown}); pw.x reads '
                         'them all from one pseudo_dir, so put them in one folder.')
    functionals = {p.functional for p in chosen.values()}
    if len(functionals) > 1:
        detail = ', '.join(f'{p.filename}: {p.functional}' for p in chosen.values())
        warnings.warn(f'The pseudopotentials are made with different functionals ({detail}); pw.x stops '
                      f"unless the system dict sets input_dft.", stacklevel=3)
    rel = {p.relativistic for p in chosen.values() if p.relativistic in ('scalar', 'full')}
    if len(rel) > 1:
        detail = ', '.join(f'{p.filename}: {p.relativistic}' for p in chosen.values())
        warnings.warn(f'Fully and scalar-relativistic pseudopotentials are mixed ({detail}).', stacklevel=3)
    return chosen


def pseudo_dir(chosen, workdir):
    """pseudo_dir for an input in workdir: the pseudopotential folder relative to workdir, ending in '/'."""
    folder = next(iter(chosen.values())).folder
    rel = os.path.relpath(folder, os.path.abspath(workdir))
    return rel.replace(os.sep, '/') + '/'


def check_pseudo_dir(chosen, workdir, given):
    """Warns if an explicitly given pseudo_dir does not hold the files (pw.x runs in workdir)."""
    base = os.path.join(workdir, os.path.expanduser(given))
    missing = [p.filename for p in chosen.values() if not os.path.isfile(os.path.join(base, p.filename))]
    if missing:
        warnings.warn(f"control pseudo_dir = {given!r} is used as given, but seen from {workdir!r} it does "
                      f"not hold {', '.join(missing)}. Leave pseudo_dir out to have it written for you.",
                      stacklevel=3)


def input_pseudos(structure, pseudos, param_dict, workdir, name='param_dict'):
    """
    The ATOMIC_SPECIES file names for PWInput and a control dict with pseudo_dir set, for one pw.x
    input; raises ValueError if its system dict lacks ecutwfc or ecutrho.

    Args:
        structure: Input structure.
        pseudos (str or list): folder or list of UPF files (see find_pseudos).
        param_dict (dict): the input's dict ('control', 'system', ...); not modified.
        workdir (str): folder the input is written to (pw.x is run there).
        name (str): how to call param_dict in error messages.

    Returns:
        (dict species -> file name, control dict copy)
    """
    chosen = find_pseudos(structure, pseudos)
    missing = [k for k in ('ecutwfc', 'ecutrho') if k not in param_dict.get('system', {})]
    if missing:
        kinds = ', '.join(f'{p.filename} ({p.pseudo_type})' for p in chosen.values())
        raise ValueError(f"{name}['system'] has no {' or '.join(repr(k) for k in missing)}: give both cutoffs "
                         f"(Ry). Pseudopotentials: {kinds}. Usually ecutrho = 4 x ecutwfc for norm-conserving "
                         f"(NC/SL) and 8-12 x ecutwfc for ultrasoft/PAW; converge them.")
    control = dict(param_dict.get('control') or {})
    if 'pseudo_dir' in control:
        check_pseudo_dir(chosen, workdir, control['pseudo_dir'])
    else:
        control['pseudo_dir'] = pseudo_dir(chosen, workdir)
    names = {str(sp): chosen[sp.symbol].filename for sp in structure.composition.keys()}
    return names, control


def get_num_valence(structure, pseudos):
    """
    Number of valence electrons of a structure with these pseudopotentials (z_valence from the files).

    Args:
        structure (Pymatgen Structure or IStructure): Input structure.
        pseudos (str or list of str): folder or list of UPF files (see find_pseudos).

    Returns:
        float
    """
    chosen = find_pseudos(structure, pseudos)
    return sum(chosen[site.specie.symbol].z_valence for site in structure)
