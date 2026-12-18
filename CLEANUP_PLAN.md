# ElphonPy Cleanup and Organization Plan

## Objective

Improve ElphonPy without replacing the workflow that already works.

The package should remain a collection of transparent, composable functions for
generating Quantum ESPRESSO and EPW inputs, parsing outputs, and plotting
results. Users should retain direct access to the calculation dictionaries and
be able to see exactly what is passed to Quantum ESPRESSO.

## Priorities

1. Preserve current scientific behavior.
2. Remove code only after confirming that it is unused.
3. Simplify long or duplicated functions in small, reviewable changes.
4. Keep calculation parameters visible and editable.
5. Make configurations portable between projects.
6. Avoid a high-level workflow abstraction that hides calculation steps.

## Non-Goals

- Do not redesign the package around a large workflow class.
- Do not automatically choose scientific parameters for the user. (Some suggestions are fine, maybe a base parameter file that is updatable by the user, but a user should be able to circumvent this somehow as well)
- Do not automatically run calculations unless execution is explicitly added
  later.
- Do not combine cleanup, API redesign, and new features in one change.
- Do not remove a public function solely because it is unused inside this
  repository; users may call it from external notebooks.

## Working Method

Before cleanup begins, create a Git commit or tag representing the current
working version. Each subsequent change should address one narrowly defined
topic and be reviewed before moving to the next.

For every change:

1. State the file and behavior being changed.
2. Preserve existing function signatures unless a change is approved.
3. Compare representative generated QE input files before and after.
4. Run focused parser or input-generation tests.
5. Commit the change separately.

## Phase 1: Establish a Known-Good Baseline

- Record the Python and dependency versions used by the working notebooks.
- Save one small working example for each major calculation type:
  - SCF
  - relaxation
  - bands
  - projected DOS
  - phonons and phonon DOS
  - EPW
- Keep the Nb calculation as the fast input-generation and parser example.
- Preserve representative input and abbreviated output fixtures where useful.
- Confirm that generated files match the currently working versions.

Deliverable: a baseline commit and a short list of commands that reproduce the
known-good examples.

## Phase 2: Build a Function Inventory

Create an inventory with these columns:

| Function | Module | Used internally | Used in notebooks | Public API | Action |
| --- | --- | --- | --- | --- | --- |
| Example | `pw.py` | Yes/No | Yes/No | Yes/No | Keep, simplify, deprecate, remove |

Usage should be checked in:

- the `elphonpy` package;
- project notebooks and scripts;
- documentation and examples;
- the external Nb and LaBi3 workflows.

Classify functions as:

- **Keep:** actively used and reasonably clear.
- **Simplify:** actively used but duplicated, long, or fragile.
- **Internalize:** useful only as an implementation helper; rename with a
  leading underscore when safe.
- **Deprecate:** public or externally used but planned for removal.
- **Remove:** no package, notebook, documentation, or known external use.

Public functions should normally be deprecated before removal. A deprecation
message should identify the replacement and intended removal version.

Deliverable: `API_INVENTORY.md`. No functions are removed during the inventory
step.

## Phase 3: Conservative Code Cleanup

Perform cleanup one module at a time in this order:

1. `util.py` and `pseudo.py`
2. `pw.py`
3. `bands.py` and `proj.py`
4. `ph.py`
5. `epw.py`

Safe cleanup includes:

- removing unused imports and commented-out implementations;
- replacing repeated directory and file-writing code with small helpers;
- using context managers consistently;
- replacing mutable default arguments;
- improving error messages for missing or malformed output;
- removing debug prints or replacing them with optional logging;
- avoiding mutation of dictionaries supplied by the caller;
- consolidating repeated cutoff, prefix, and path handling;
- adding docstrings that state units and expected dictionary keys.

Behavior changes, renamed parameters, and file-format changes require separate
approval.

## Phase 4: Transparent Project Configuration

Add YAML as an optional configuration source. Existing functions should
continue accepting ordinary Python dictionaries.

The YAML loader should perform only three jobs:

1. Read a project configuration.
2. Validate required sections and basic types.
3. Return plain dictionaries suitable for existing ElphonPy functions.

It should not silently infer cutoffs, k-point grids, band counts, smearing, or
other scientific choices.

Example project layout:

```text
my_project/
├── structure.cif
├── pseudo_dict.json
├── calculation.yaml
├── run_calculations.py
├── scf/
├── relax/
├── bands/
├── proj/
├── phonons/
└── epw/
```

Example configuration:

```yaml
project:
  prefix: nb
  structure: structure.cif
  pseudo_dict: pseudo_dict.json
  pseudo_dir: ./pseudo

execution:
  pre_command: "srun --mpi=pmix_v3"
  pw: "-n 64 pw.x -nk 8 -i"
  ph: "-n 64 ph.x -nk 8 -i"
  bands: "-n 64 bands.x -nk 8 -i"
  projwfc: "-n 64 projwfc.x -nk 8 -i"
  epw: "-n 64 epw.x -nk 64 -i"

scf:
  control:
    calculation: scf
    verbosity: low
  system:
    ibrav: 0
    ecutwfc: 60
    ecutrho: 240
    occupations: smearing
    smearing: mv
    degauss: 0.02
  electrons:
    conv_thr: 1.0e-10
    mixing_beta: 0.5
  kpoint_grid: [12, 12, 12]

relax:
  control:
    calculation: vc-relax
  ions:
    ion_dynamics: bfgs
  cell:
    cell_dynamics: bfgs
```

Usage should remain explicit:

```python
from elphonpy.config import load_config
from elphonpy.pw import scf_input_gen

config = load_config("calculation.yaml")
scf_parameters = config["scf"]

# Ordinary dictionary edits remain possible and visible.
scf_parameters["system"]["ecutwfc"] = 70

scf_input_gen(
    prefix=config["project"]["prefix"],
    structure=structure,
    pseudo_dict=pseudo_dict,
    param_dict=scf_parameters,
    workdir="scf",
)
```

Later, optional support could be added for a shared base configuration plus
small project-specific overrides. This should not be part of the first YAML
implementation.

## Phase 5: Module Organization

Retain the current domain-based modules initially:

- `pw.py`: PW input generation and PW output parsing
- `bands.py`: electronic band paths, parsing, and plotting
- `proj.py`: projected DOS input, parsing, and plotting
- `ph.py`: phonon input, parsing, and plotting
- `epw.py`: EPW input, parsing, and plotting
- `pseudo.py`: pseudopotential selection and metadata
- `util.py`: small shared utilities
- `config.py`: optional YAML loading and validation

Do not split files merely because they are long. Split a module only when a
clear boundary emerges, such as input generation versus output parsing. If a
public import path changes, preserve a compatibility import from the original
module.

## Phase 6: Documentation and Examples

- Maintain one concise example for each calculation stage.
- Show both direct Python dictionaries and YAML-loaded dictionaries.
- Document all units, especially Ry, eV, bohr, angstrom, and smearing values.
- Keep cluster command configuration separate from scientific parameters.
- Show generated shell commands before execution.
- Treat notebooks as demonstrations, not the only documentation of behavior.

## Testing Strategy

Tests should protect behavior without attempting to run full QE calculations.
Prioritize:

- generated-input comparisons for small structures;
- parsers tested against short real output fixtures;
- confirmation that caller dictionaries are unchanged;
- configuration loading and validation;
- clear failures for missing files or incomplete calculations.

Full Nb or LaBi3 calculations remain manual integration tests.

## Recommended First Actions

1. Commit the current working state.
2. Create `API_INVENTORY.md` without deleting anything.
3. Select one clearly unused internal function or import for the first cleanup.
4. Confirm that the Nb example produces identical input afterward.
5. Repeat in small approved changes.
6. Add `config.py` and one YAML example only after the cleanup baseline is
   stable.

## Decision Rule

When choosing between convenience and transparency, prefer transparency. A
helper is valuable when it removes repetitive file handling while leaving the
scientific dictionaries, generated inputs, commands, and outputs visible to
the user.
