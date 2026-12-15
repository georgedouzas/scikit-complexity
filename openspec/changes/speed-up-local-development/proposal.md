## Why

A local check of a change takes far too long. The default `pytest` run in the core install takes 8 to 9 minutes on 8
CPUs and 3 workers, collecting it alone costs 58 s of CPU, `nox -s checks` runs 12 sessions with an install each, and
the conventions check alone takes over 2 minutes. A contributor needs a run that answers in under a minute, checks
included, and leaves the full suite to the gate. The extras that the split of #164 introduced are also named partly
after the library they install, such as `jax`, rather than after the field or feature they serve, and since that split
is not released yet, renaming them now breaks no user.

## What Changes

- **BREAKING** against the unreleased extras of #164: the extras are named after the field whose systems they serve,
  as `<field>-<topic>`, or after the core feature they serve, never after a library. The new set is
  `physics-particles` (LAMMPS, MPICH), `physics-quantum` (QuTiP), `physics-relativity` (EinsteinPy),
  `biology-metabolism` (COBRApy, StrainDesign, MICOM), `biology-structures` (Biopython and MDTraj, which merges the
  former `trajectories`), `biology-rna` (ViennaRNA), `finite-elements` (scikit-fem, formerly `fields`), `algebra`,
  `analysis`, `learning` (now with JAX, Optax, and Diffrax, which replaces the extra `jax`), `inference` (with
  `learning`), `optimization`, and `exchange`. `all` holds every extra. Tags, test markers, documentation fixtures,
  nox sessions, CI jobs, and the Install page follow the new names.
- A fast tier for development: a new nox session `fast`, which replaces `quick_tests`, runs `ruff`, `black --check`,
  and `mypy`, then the unit tests of the core, `tests/core` without the `slow` tests, docstring examples, or
  documentation blocks, in a reused environment. It finishes within 60 seconds on an idle machine with 8 CPUs and warm
  caches, and CI runs it on every push in place of `quick_tests`.
- A plain `pytest` runs the fast tier: `testpaths` holds `tests/core` alone, and the docstring examples, the README,
  the user guide, and the system tests run when named or through the `tests` session, which runs everything.
- Every test of `tests/core` that takes more than 0.2 seconds on an idle machine carries the `slow` marker, so the
  fast tier keeps about 3600 of its 3823 tests and 56 of its 273 seconds of test time, measured on 2026-12-14.
- The test-only reference libraries QuantEcon, TopoNetX, and mfapy, each read by one test file, move from the `tests`
  dependency group to a new group `references`, which the `tests` session installs. Their tests carry the `slow`
  marker and skip without the library, so the fast environment installs none of them.
- The runtime dependencies stay as they are. Their start-up cost is Sage, SciPy, and pandas, which the core needs, and
  the smaller ones, Mesa, XGI, Shapely, and HiGHS, add under half a second and are built into core types.
- The contributing docs and the Project Profile name the fast tier, its budget, and the new extras. Version 1.20.0.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `optional-extras`: the names and the libraries of the extras, the rule that names an extra after its field or its
  feature, and the merges of `jax` into `learning` and `trajectories` into `biology-structures`.
- `test-suite`: the fast tier, its session and budget, the plain `pytest` run, the `slow` limit of the core unit
  tests, the `references` group, and the new extra names in its scenarios.
- `capability-tags`, `constraint-based-models`, `curved-spacetimes`, `external-backends`, `model-catalog`,
  `model-library`, `python-support`: the extra names in their requirements and scenarios.

## Impact

- `pyproject.toml`: the optional dependencies, the `tests` and `references` groups, `testpaths`, and the DEP002 list of
  deptry. `pdm.lock` is relocked without changing a version.
- `src/skcomplex/core/extras.py`: the table of extras. Every `load_extra` call, `_extras` declaration, and `extras` tag
  that names a renamed extra.
- `noxfile.py`: the `fast` session in place of `quick_tests`, the `tests` session with `references`, and the `extras`
  sessions under the new names. `.github/workflows/ci.yml`: the fast job and the matrix of extras.
- Tests: the `extra` marks under the new names, the `slow` marks of the core unit tests over 0.2 seconds, the tests of
  the reference libraries, `conftest.py` and `docs/overview/conftest.py`, whose fixtures `extra_<name>` take the new
  names with underscores for hyphens.
- Documentation: the Install page, the README, `CONTRIBUTING.md`, `docs/development/index.md`, and the guide blocks
  that request an extra.
- `openspec/constitution.md`: the Project Profile's sessions, extras, and dependency placement.
