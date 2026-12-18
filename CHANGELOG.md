# Changelog

## Unreleased

Nothing yet.

## v0.3 (2026-12-18)

Merged into master in PR #3. Changes since the previous master (`8828d60`,
merge of PR #2). The last code the existing
notebooks ran is tagged `pre-cleanup` (`5a617eb`); check out that tag if an
old notebook must run unchanged.

### Updating an old notebook

These calls fail until they are changed:

| Old call | New call |
| --- | --- |
| `pseudo_dict=pseudo_dict` (loaded JSON) in any generator | `pseudos='path/to/pseudo_folder'` (one `.upf` per element) or a list of `.upf` files |
| `multE=...` | remove it, and put `ecutwfc` and `ecutrho` in every pw.x `system` dict |
| `copy_pseudo=...` | remove it |
| `rhoe=...` | remove it |
| `matdyn(..., pseudo_dict=pseudo_dict, ...)` | remove the argument; optionally pass `param_dict_scf=` (see below) |
| `get_pseudos(structure, pseudo_dict)` | removed; `pseudo.find_pseudos(structure, pseudos)` finds the files |
| `get_num_valence(structure, pseudo_dict)` | `get_num_valence(structure, pseudos)` (reads `z_valence` from the UPF files) |

A pseudo dict passed as `pseudos` raises a `TypeError` that explains the change.
Unknown keywords (`multE`, `copy_pseudo`, `rhoe`, `pseudo_dict`) raise Python's
usual `TypeError`.

Ecutwfc and ecutrho are now required. Previously they were filled in from the
pseudo dict, and the selection returned the last element's cutoffs, not the
largest. Choose them explicitly.

### Changes to generated input

Inputs whose dicts set `ibrav`, `celldm`, `pseudo_dir` and both cutoffs are byte-identical.
Otherwise:

- **Automatic ibrav.** Without `ibrav` in the system dict, the Bravais lattice
  is detected from the structure's own cell (the cell is kept; the atom count
  does not change). Automatic bcc (pymatgen's primitive cell) is now
  `ibrav = -3` instead of `3`, and `celldm(1)` of automatic cells changes in
  the 6th digit (QE's bohr, 0.529177210903 Å). When QE's basis differs from
  the structure's, atomic positions, k grids and shifts, ph `nq1-3`, EPW k/q
  grids, the bands k-path, the matdyn q-path and the Wannier k-path are
  converted. A lattice that is only close to a Bravais lattice raises a
  `ValueError` listing the options (`symmetrize=True` in `cell.qe_cell` snaps
  it). `ibrav = 0` inputs are unchanged.
  Where several QE settings fit (13 and -13, 12 and -12, 3 and -3, or
  several bases for one ibrav), the one that puts QE's crystal where the
  structure has it is chosen: QE's vectors are the structure's up to a change
  of basis and a rotation that is either none or a symmetry of the crystal.
  Forces, stress tensors and Cartesian eigenvectors then come out in the
  structure's frame. A monoclinic cell with its unique axis along y (the usual
  setting) gets `ibrav = -13` or `-12`. `QECell.rotation` gives the rotation
  where one cannot be avoided (e.g. a cell at an arbitrary orientation).
- **pseudo_dir** is written relative to the workdir, so a project folder can be
  moved or rsynced as a whole. An explicit `pseudo_dir` in the control dict is
  kept (warning if the files are not there).
- **Caller's dicts are not modified.** Generators no longer write `ibrav`,
  `celldm` or cutoffs into the dicts passed in (a reused dict used to carry the
  first structure's `celldm` to the next).
- **EPW `wdata`**: string values are written bare inside the quoted line
  (they produced nested quotes Fortran cannot read).
- **No temp files**: `nscf.temp` / `bands.temp` are no longer written.

### EPW: two-stage inputs

`epw_input_gen` wrote two EPW files that differed only in `epwwrite`/`epwread`,
so the "coarse" file already did the full fine-grid calculation. It still
works unchanged (apart from the arguments above) but is deprecated in favour of:

- `epw_base_input_gen` (stage 1): scf, nscf and `{prefix}_epw_base.in`, which
  Wannierizes, writes `epmatwp`, and interpolates onto the fine k grid and a
  high-symmetry q-path (`{prefix}_qpath.txt`) for `lambda_qnu`.
- `epw_fine_input_gen` (stage 2): `{prefix}_epw_fine[_{label}].in`, restarting
  from stage 1 in the same folder on uniform fine k/q grids.

Both force `elph = .TRUE.`, work on a copy of `param_dict_epw`, and raise before
writing anything if a grid is missing.

### Output and plotting

- **Nothing is printed by default.** Progress messages go to the `elphonpy`
  logger; use `logging.basicConfig(level=logging.INFO)` to see them.
  `read_a2f(print_info=...)` now defaults to `False`.
- **plot_bands** draws the lowest band (bands started at index 1 before).
  Default y-limits are the plotted range of E − E_F plus 5% padding.
- **plot_phonons** takes `y_min`/`y_max` [meV]; default limits follow the data
  (including 0) plus 5% padding, instead of a fixed −5 meV floor.
- High-symmetry lines span the whole axis whatever the y-limits.
- Phonon and Wannier plot labels are latexified like `plot_bands` (`GAMMA`, `H_2`).
- **get_simple_kpath** returns the same format as `get_custom_kpath` (the first
  continuous SeeK-path segment, in the structure's own basis). It used to
  return a format that `plot_bands` and `epw_wdata` misread.
- **get_ibrav_celldm** defaults to `get_primitive=False` (keeps the cell).

### Added

- `elphonpy.cell`: QE Bravais lattices (`latgen`, a port of QE's `latgen.f90`
  for all 20 ibravs), ibrav detection (`qe_cell`), basis and grid conversion.
- `elphonpy.dos`: `read_dos` (dos.x, projwfc `pdos_tot`), `read_phdos` (matdyn
  and EPW phonon DOS), `plot_dos`.
- `plot_bands(dos=...)` / `plot_phonons(dos=...)`: DOS panel beside the
  dispersion, sharing the energy axis.
- `ph.matdyn_dos`: matdyn input for a uniform-grid phonon DOS that does not
  overwrite the dispersion run's files.
- `matdyn(param_dict_scf=...)`: cell for the q-path; otherwise it is read from
  the q2r force-constants file header (`read_fc_cell`).
- `plot_phonons(label=...)` for legends.
- Regression check: `python tests/regression/check.py` (see `tests/README.md`).
- QE check of the automatic ibrav: `tests/e2e/basis_change/check.py` runs pw.x, ph.x, q2r.x and
  matdyn.x on three lattices (skewed bcc, MgB2 with gamma = 60 deg, base-centred monoclinic)
  with `ibrav = 0` and with elphonpy's ibrav and basis change, and compares energies, stress,
  forces, bands, an nscf list and phonons (about 30 min on a laptop).
- End-to-end check: `tests/e2e/nb/run.sh` runs Nb from vc-relax to Tc on a laptop
  (about 35 min) with inputs from elphonpy (see `tests/e2e/nb/README.md`).

### Fixed

- `get_fermi_e` is parsed in Python (no `grep|awk`): takes the last value (relax
  runs), handles negative values and fixed occupations, and gives clear errors
  for two Fermi energies or none.
- `parse_projected_dos` raises on spin-polarized and k-resolved PDOS files,
  which it used to read with shifted labels.
- Absolute workdirs in `scf_input_gen` / `relax_input_gen`; nested workdirs in
  every generator; `PWInput` without `ibrav`; `conv_thresh`, `read_a2f` and
  `plot_a2f_file` raise clear errors instead of crashing; `plot_epw_convergence`
  no longer silences FutureWarnings for the whole session.
- `get_ibrav_celldm`: triclinic `celldm(4)-(6)` and hexagonal c/a.
- `plot_wannier_dft_bands` accepts `y_min` or `y_max` alone.
- Mixed pseudopotential functionals warn instead of failing (valid with
  `input_dft`).
- pandas `delim_whitespace` deprecation.
