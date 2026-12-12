# Regression check

`tests/regression/check.py` guards against unintended behaviour changes while
elphonpy is cleaned up. It needs nothing beyond the packages elphonpy already
uses (no pytest), and runs in a few seconds:

```bash
python tests/regression/check.py            # compare with golden; exit 1 on any difference
python tests/regression/check.py -k nb_     # only cases whose name contains "nb_"
python tests/regression/check.py --update   # accept current behaviour as the new golden
```

Each case calls package functions the way the notebooks do (parameter dicts are
copied from `QE_stuff/Nb/Nb_Pressure_EPW.ipynb` and
`calculations/QE/Ti/omega/omega_Pressure_EPW.ipynb`), inside its own folder
under `tests/regression/_out/` (git-ignored), and the result is compared with
`tests/regression/golden/`. Compared are:

- generated QE/EPW inputs (`.in`, `.temp`): exactly, character for character;
- other files written (`kpath.json`, CIFs, `.dat`): token by token, numbers to a relative tolerance of 1e-7;
- `results.json`: return values, the caller's dicts *after* each call (so in-place modification is pinned), exceptions from known-broken calls, and a summary of every figure (number of lines, axis limits, labels, vertical lines);
- `stdout.txt`: everything printed;
- PNGs: existence only.

The golden output was recorded from tag `pre-cleanup` (`5a617eb`), so it
captures today's behaviour **including known bugs**. A fix to one of those
bugs is expected to show up as a difference; once it is approved, rerun with
`--update` and commit the new golden together with the fix.

`golden/_environment.json` records the package versions used. If they differ,
the check says so, because a difference can then come from pandas/pymatgen and
not from elphonpy.

## Fixtures (`tests/regression/fixtures/`)

- `nb/`: real Nb output at 60 GPa (relax, scf, `band.dat`, `freq.gp`, Wannier `band.dat`, two `a2F` files and one EPW `phdos` file (108k_12q run), PDOS files, `pdos_tot` and dos.x `nb_dos.dat` thinned to every 25th energy row).
- `mgb2/MgB2_relax.out`: relax output in `alat` units (ibrav != 0). `mgb2/mgb2.dos`: matdyn.x `dos=.true.` output (3 atoms), thinned to every 8th row.
- `soc_pdos/`: **synthetic** spin-orbit PDOS in projwfc.x's format, made by `make_soc_pdos.py`.
- `pseudo/`: header-only copies of the user's UPF files for B, Bi, La, Mg, Nb, Ti (the `pseudos` folder the
  generator cases use). `pseudo_extra/`: a GBRV UPF v1 file, an LDA file and a second Nb, for the
  file-selection errors.
- `ibrav2cell.json`: QE's own lattice vectors (`ibrav2cell.x`, i.e. `Modules/latgen.f90`) for every ibrav, three random celldm sets each, made by `make_ibrav2cell.py`. `elphonpy.cell.latgen` must match them to 1e-12 bohr, so the check never needs QE installed.

## Not covered

- `proj.scdm_proj_fit`: needs `projwfc.x` output with `|psi|^2` lines; no fixture yet.
- Pixel content of figures.
- Anything requiring QE/EPW to actually run; full calculations remain manual integration tests.
