"""Generate the synthetic spin-orbit PDOS fixture files in this directory.

The files mimic the naming and column layout that projwfc.x writes for a
noncollinear + spin-orbit run (``{filpdos}.pdos_atm#N(El)_wfc#M(l_jJ)``):
energy, ldos, then one column per m_j (2j+1 columns). The data are smooth
made-up Gaussians, not results from any real calculation.

Run from anywhere:  python make_soc_pdos.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# (atom index, element, wfc index, orbital label, j)
WFCS = [
    (1, 'La', 1, 's', 0.5),
    (1, 'La', 2, 'd', 1.5),
    (1, 'La', 3, 'd', 2.5),
    (2, 'Bi', 1, 's', 0.5),
    (2, 'Bi', 2, 'p', 0.5),
    (2, 'Bi', 3, 'p', 1.5),
    (3, 'Bi', 1, 's', 0.5),
    (3, 'Bi', 2, 'p', 0.5),
    (3, 'Bi', 3, 'p', 1.5),
]

energy = np.round(np.arange(-10.0, 10.0 + 1e-9, 0.25), 3)

for atom, el, wfc, orb, j in WFCS:
    n_mj = int(round(2 * j + 1))
    centre = {'s': -6.0, 'p': -1.0, 'd': 2.0}[orb] + 0.3 * atom + 0.5 * j
    cols = []
    for k in range(n_mj):
        width = 0.8 + 0.1 * k
        cols.append((0.1 + 0.02 * k) * np.exp(-((energy - centre) / width) ** 2))
    cols = np.array(cols)
    ldos = cols.sum(axis=0)
    header = '# E (eV)   ldos(E)   ' + ''.join(f'pdos(E)_{k + 1}   ' for k in range(n_mj))
    lines = [header]
    for i, e in enumerate(energy):
        vals = ''.join(f' {v:10.3E}' for v in cols[:, i])
        lines.append(f'{e:8.3f} {ldos[i]:10.3E}{vals}')
    name = f'syn.pdos.pdos_atm#{atom}({el})_wfc#{wfc}({orb}_j{j:.1f})'
    (HERE / name).write_text('\n'.join(lines) + '\n')
    print('wrote', name)
