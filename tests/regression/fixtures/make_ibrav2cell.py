"""
Regenerate ibrav2cell.json: QE's own lattice vectors (PW/tools/ibrav2cell.x, which calls
Modules/latgen.f90) for every ibrav, three random valid celldm sets each. The regression check
compares elphonpy.cell.latgen with these, so it never needs QE itself.

    python tests/regression/fixtures/make_ibrav2cell.py [path/to/ibrav2cell.x]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

EXE = sys.argv[1] if len(sys.argv) > 1 else '/home/adam/Programs/qe-7.6/bin/ibrav2cell.x'
IBRAVS = (1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)


def random_celldm(ibrav, rng):
    cd = [rng.uniform(4, 12), rng.uniform(0.6, 1.8), rng.uniform(0.4, 2.5), 0.0, 0.0, 0.0]
    if abs(ibrav) == 5:
        cd[3] = rng.uniform(-0.45, 0.95)
    elif ibrav in (12, 13):
        cd[3] = rng.uniform(-0.6, 0.6)
    elif ibrav in (-12, -13):
        cd[4] = rng.uniform(-0.6, 0.6)
    elif ibrav == 14:
        while True:
            c = rng.uniform(-0.5, 0.5, 3)
            if 1 + 2 * c[0] * c[1] * c[2] - (c ** 2).sum() > 0.05:
                cd[3:] = list(c)
                break
    return cd


def run(ibrav, cd):
    nml = '&system\n ibrav = %d\n' % ibrav + ''.join(
        f' celldm({i + 1}) = {v!r}\n' for i, v in enumerate(cd)) + '/\n'
    out = subprocess.run([EXE], input=nml, capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith('Unit cell (bohr)'))
    return [[float(x) for x in lines[i + j].split()] for j in (1, 2, 3)]


def main():
    rng = np.random.default_rng(20261205)
    cases = []
    for ibrav in IBRAVS:
        for _ in range(3):
            cd = [float(x) for x in random_celldm(ibrav, rng)]
            cases.append({'ibrav': ibrav, 'celldm': cd, 'vectors_bohr': run(ibrav, cd)})
    path = Path(__file__).with_name('ibrav2cell.json')
    path.write_text(json.dumps({'source': EXE, 'cases': cases}, indent=1) + '\n')
    print(f'{len(cases)} cases written to {path}')


if __name__ == '__main__':
    main()
