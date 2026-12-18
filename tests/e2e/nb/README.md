# End-to-end check: Nb, relax to Tc

Runs the full workflow with inputs written by elphonpy, then reads and plots
the results with elphonpy. The regression check (`tests/regression`) only shows
that the generators write what they wrote before. This check shows that
Quantum ESPRESSO and EPW actually run on what they write.

```bash
./run.sh                 # everything, output in ./run (git-ignored)
./run.sh epw_base        # restart from a step
NP=4 ./run.sh            # MPI processes (default 8)
RUN=/scratch/nb QE_BIN=/path/to/qe/bin ./run.sh   # on a cluster
```

Steps: `relax`, `phonons` (scf, ph.x on the 6×6×6 q grid, q2r.x), `pp`
(EPW's `pp.py`), `bands`, `post_ph` (matdyn.x dispersion and DOS, EPW input),
`epw_base`, `epw_fine`, `analyze`. Each step stops the run if QE exits with an
error, prints its `%%%%` error banner, or (pw.x, ph.x) does not reach
`JOB DONE`. `analyze` writes `run/summary.json` (relaxed lattice constant, E_F,
the phonon range, and λ, ω_log and the Allen-Dynes Tc for each phonon smearing)
and the band, Wannier and phonon plots.

**Stack limit:** `run.sh` sets `ulimit -s unlimited`. With the default 8 MB
stack, epw.x (QE 7.6, Intel Fortran) segfaults in `vmewan2bloch_batch` as
soon as it starts the fine-grid interpolation. Job scripts that run epw.x on
these inputs need the same line.

## Pseudopotential

`Nb.pbe-n-nc.UPF` (pslibrary 1.0.0, norm-conserving, PBE, nonlinear core
correction) has 5 valence electrons (4d, 5s). The usual Nb pseudopotentials
have 13, because they include the 4s/4p semicore. Without the semicore the run
is cheap enough for a laptop, at a known cost in accuracy: the PBE lattice
constant comes out at about 3.365 Å, against 3.31 Å from all-electron PBE and
3.30 Å measured. The input is relaxed with this pseudopotential, so the
phonons are computed at its own zero pressure.

Cutoff test (12³ k, MV 0.02 Ry, a = 3.31 Å):

| ecutwfc (Ry) | E − E(80 Ry) (mRy) | P − P(80 Ry) (kbar) |
| --- | --- | --- |
| 30 | 5.5 | −48.5 |
| 40 | 0.28 | −0.8 |
| 50 | 0.20 | −0.4 |
| 60 | 0.09 | −0.2 |

ecutwfc = 45 Ry, ecutrho = 4 × ecutwfc.

## Precision ("medium")

| | |
| --- | --- |
| scf / ph k grid | 16³, Marzari-Vanderbilt 0.02 Ry |
| ph.x q grid = EPW coarse q | 6³ (16 irreducible) |
| nscf = EPW coarse k | 6³ |
| Wannier functions | 9 (Nb s, p, d), frozen window up to E_F + 2 eV |
| EPW fine k / q | 24³ / 12³ (full meshes: `phonselfen` does not allow `mp_mesh_k`) |
| fsthick, degaussw | 0.4 eV, 0.05 eV |

All of these are in `PRECISION` at the top of `generate.py`.

## What it exercises

- No `ibrav`, `celldm` or `pseudo_dir` in any dict. The bcc cell becomes
  `ibrav = -3` automatically, and `pseudo_dir` is written relative to each
  folder, so `run/` can be rsynced elsewhere as a whole.
- `read_relax_output` provides the structure for every later step.
- `get_simple_kpath` provides the band, phonon, Wannier and q paths.
- `matdyn` is called without `param_dict_scf`, so the cell is read from the
  force-constants file (`read_fc_cell`).
- The two-stage EPW inputs (`epw_base_input_gen`, `epw_fine_input_gen`).
- `get_fermi_e`, `plot_bands`, `plot_wannier_dft_bands`, `plot_phonons` with
  `read_phdos`, `read_a2f` and `allen_dynes`.

Not exercised: a basis change. The pymatgen primitive bcc cell is already QE's
`ibrav = -3` cell (M = identity), so the conversion of grids and k-points
between bases is not tested here. The regression case `basis_change_inputs`
covers it, but without running QE.

## Reference result (QE 7.6, elphonpy develop 909b20d, 8 MPI processes on a 16-thread laptop)

| step | time |
| --- | --- |
| ph.x, 6³ q | 19 min |
| EPW stage 1 | 2.5 min |
| EPW stage 2 | 11 min |
| everything else | < 1 min |

| quantity | value |
| --- | --- |
| a (relaxed) | 3.367 Å |
| E_F | 10.508 eV |
| phonons | 0 to 24.4 meV, no imaginary modes on Γ-H-N-Γ-P-H |
| λ | 1.08 (1.082 to 1.084 over the 10 phonon smearings) |
| ω_log | 13.4 meV |
| Tc, Allen-Dynes, μ* = 0.13 | 10.6 K (measured: 9.2 K) |

elphonpy's `read_a2f` and `allen_dynes` reproduce EPW's own numbers: λ = 1.0824
(EPW: 1.0824086), Tc(μ* = 0.14) = 10.092 K (EPW: 10.096 K).

With a 4³ q grid, the interpolated TA branches go imaginary (to −2.7 meV)
between Γ and the first q-point on Γ-H and Γ-N. ph.x run directly at those
q-points gives +24 to +31 cm⁻¹ with k = 16³ and changes by at most 3 cm⁻¹ at
k = 24³, so the 4³ problem is the Fourier interpolation, not the k sampling.
