# ElphonPy Known-Good Baseline

This document records the starting point for the cleanup described in
`CLEANUP_PLAN.md`. It describes the repository before cleanup changes are
made; it is not a claim that every external example has been rerun.

## Repository State

- Branch: `develop`
- Baseline: tag `pre-cleanup` = commit `5a617eb` (2026-12-05). Package code at
  this tag is the code the notebooks were using.
- Approved planning document: `CLEANUP_PLAN.md`
- Package source: `elphonpy/`
- Regression check: `tests/regression/check.py` (see `tests/README.md`); its
  golden output was recorded from the `pre-cleanup` code.

History note: on 2026-12-05 the local repository was missing commit `76c6014`
(and a stale Codex checkpoint ref pointed at a missing object). It was
repaired by fetching from GitHub; `git fsck` is clean. `core.fileMode` is set
to `false` for this repository because the working-tree files are all mode 755.

## Python Environment

Environment `scientific` (miniforge), as recorded in
`tests/regression/golden/_environment.json`:

| Component | Version |
| --- | --- |
| Python | 3.12.15 |
| NumPy | 2.5.4 |
| pandas | 3.0.6 |
| Matplotlib | 3.11.2 |
| SciPy | 1.18.1 |
| pymatgen | 2026.10.16 |
| spglib | 2.8.0 |
| seekpath | 2.2.2 |
| monty | 2026.10.21 |

(The previous baseline, 2026-06-20, used Python 3.12.2, NumPy 2.0.1, pandas
2.2.3, Matplotlib 3.10.0, SciPy 1.15.2, pymatgen 2025.3.10.)

The repository has no `pyproject.toml`, `setup.py`, requirements file, or
environment file. Notebooks import the repository by adding
`/home/adam/Desktop/ipynb/elphonpy/` to `sys.path`. Some older notebooks point
at other copies (`~/Desktop/ElphonPy`, `~/Desktop/ElphonPy_automation`, cluster
paths); the regression check always imports this repository.

## Quantum ESPRESSO Environment

`pw.x` and `epw.x` resolve to `/home/adam/Programs/qe-7.6/bin/` (QE 7.6).
QE calculations run by the user are the authoritative integration check.

## Current Package Surface

Modules: `pw`, `bands`, `proj`, `ph`, `epw`, `pseudo`, `util`. All import in
the environment above. They emit `SyntaxWarning` for invalid escape sequences
in LaTeX strings (`'$\Gamma$'`, `'$\omega$'`, `'$\lambda$'`) in `bands.py` and
`epw.py`; these will become errors in a future Python.

About 130 notebooks/scripts under `~/calculations/QE`, `~/Desktop/ipynb/QE_stuff`
and elsewhere import elphonpy; nearly every public function is used.

## Integration Examples

- Nb: `/home/adam/Desktop/ipynb/QE_stuff/Nb/Nb_Pressure_EPW.ipynb` (no `ibrav`
  given, so automatic ibrav detection is exercised). The regression fixtures
  come from its 60 GPa calculation.
- omega-Ti: `/home/adam/calculations/QE/Ti/omega/omega_Pressure_EPW.ipynb`
  (`ibrav: 0`, explicit cutoffs). Most recent workflow.
- LaBi3: `/home/adam/calculations/QE/LaBi3/LaBi3_pseudodojo/LaBi3_doping_EPW.ipynb`
  (SOC PDOS).

Notebooks are integration references and should not be modified as part of
package cleanup without separate approval.

`/home/adam/Desktop/elphonpy_testing/test_nb_workflow.py` imports an
`ElPhonWorkflow` class that does not exist in the package, so it is not a
baseline-compatible test.

## Acceptance Checks for Cleanup

For each change:

1. Run `python tests/regression/check.py`.
2. Safe (behaviour-preserving) changes must report no differences.
3. Behaviour changes must show *only* the expected differences, be approved
   by the user, and then be recorded with `--update` in the same commit as the
   code change.
4. Before removing or renaming anything, search the notebooks for its use.
