## Why

`pip install scikit-complexity` installs every library the package ever reads, 46 runtime dependencies from LAMMPS
and MPI to JAX, QuTiP, and four inference frameworks, because the Project Profile requires every library that
the core uses to be a runtime dependency. A user who wants a Lotka-Volterra flow or a Lorenz attractor waits for all of
them, and the default test run pays for all of them too: every worker imports JAX, QuTiP, and PySD at start,
since the core imports them eagerly. Most of these libraries serve one family of features, so they can be installed by
purpose, as a whole feature group, while a minimal core runs the systems that need nothing more.

## What Changes

- **BREAKING**: `pip install scikit-complexity` installs the core alone: `numpy`, `scipy`, `passagemath-symbolics`,
  `passagemath-maxima`, `cysignals`, `numba`, `scikit-learn`, `networkx`, `pandas`, `xarray`, `rerun-sdk`, `mesa`, the
  default solver of the agent form, and the three libraries that core components use, `xgi`, `shapely`, and `highspy`.
  Users who want everything install `scikit-complexity[all]`. The changelog states it.
- The other libraries move to extras named by purpose, each a whole feature group: `particles` (LAMMPS, MPICH),
  `jax` (JAX, Optax, Diffrax), `fields` (scikit-fem), `quantum` (QuTiP), `algebra` (the passagemath
  GAP, groups, and polyhedra distributions, python-sat), `analysis` (antropy, ordpy, nolds, powerlaw, ennemi,
  mrestimator, PyDTMC, dit, kEDM, igraph), `learning` (PySINDy, PyDMD, ReservoirPy), `inference` (SALib, Optuna,
  pyABC, NumPyro, pyPESTO, with `jax`), `optimization` (pymoo), and `exchange` (PySD). The extras `metabolism`,
  `structures`, `rna`, `trajectories`, and `relativity` stay. `all` holds every extra.
- One mechanism names a missing extra. A new root module `skcomplex.core.extras` holds the table of extras and
  `load_extra(module, extra, owner)`, which imports a module or raises `MissingExtraError` naming the owner, the
  extra, and the install command, and `has_extra(extra)`. `skcomplex.systems.import_extra` and the private
  `load_module` of the analyses keep their homes and delegate to it. Every core module loads a library of an extra
  only when a feature runs, so `import skcomplex.core.systems` and `all_systems()` work in the core install.
- Every object that needs an extra says so in its tags, under the new field `extras` of `Tags`: solvers, backends,
  analyses, experiments, translators, and ready-made systems. A ready-made system declares its extras in its class
  body, read from the sources as its topics are, and `all_systems(extras=...)` keeps the systems that run in the
  current install, or on the core alone with `extras=()`. Systems from every field run on the core alone.
- Tests: a test that needs an extra carries the marker `extra`, and tests over every system, docstring examples, and
  documentation pages take it from the tags. `nox -s tests` installs the core alone and skips them with a reason that
  names the extra. A new session `extras`, parametrized by extra, installs one extra and runs only its tests, and CI
  runs one job per extra. A first task measures how much of the run time of today's suite comes from the extras, and
  the budget of the fast run is set from that measurement.
- The Project Profile changes its rule of dependency placement: an extra holds a whole feature group, which core
  modules may use through `load_extra`, and every feature and system that needs one names it. Version 1.19.0.
- The README and a new Install page of the user guide give the install commands and a table of the extra each
  feature needs.

## Capabilities

### New Capabilities

- `optional-extras`: the core install, the extras by purpose with their libraries and `all`, the named error of a
  missing extra, the extras that ready-made systems declare, the extras table that agrees with the package metadata,
  and the install documentation.

### Modified Capabilities

- `analysis-adapters`: every analysis is listed in the core install, and a kind whose library sits in an extra names
  it, in place of every analysis working in the default install.
- `capability-tags`: tags name the extras an object needs, and the validation report of `prepare` names a missing one.
- `model-catalog`: `all_systems` selects by the extras of the systems and the current install.
- `test-suite`: the default run is the core install, tests of an extra run with that extra, and the budget is
  measured on the core run.
- `package-layout`: `extras` joins the root modules of the core.
- `external-backends`: LAMMPS is available once the `particles` extra is installed.
- `group-cellular-automata`: group spaces of automaton groups name the `algebra` extra, not a `groups` extra that does
  not exist.
- `dynamical-invariants`: simplex prediction and cross mapping name the `analysis` extra.
- `python-support`: a Python version is declared only when the libraries of every extra install on it too.
- `dependency-freshness`: the 24-month limit covers the libraries of the extras.

## Impact

- Code: new root module `src/skcomplex/core/extras.py`. `Tags` in `src/skcomplex/core/_tags.py` gains `extras`.
  `src/skcomplex/systems/_extras.py` and `load_module` of `src/skcomplex/core/analysis/_utils.py` delegate to it.
  The catalog in `src/skcomplex/systems/_catalog.py` reads `_extras`. Eager imports of extra libraries leave the core
  modules that hold them: `engine/types.py`, `engine/solvers/_lammps.py`, `_gradient_descent.py`,
  `engine/backends/_jax.py`, `engine/compile/_learning_compiler.py`, `_operator_compiler.py`, `_field_lowering.py`,
  `engine/problems/_operator_lowering.py`, `engine/translators/*`, `components/spaces/_cell_complex.py`, the analysis
  modules of entropy, information, complexity, scaling, Lyapunov exponents, fits, Markov models, passage times, and
  elementary modes, and the experiments of designs, sensitivity, calibration, and identifiability. The system
  modules that import an extra library at the top, such as the quantum family, the finite-element heat systems, the
  automaton groups, the perceptron, the echo state network, and the evolutionary optimisers, load it through
  `import_extra`.
- Dependencies: `[project] dependencies` and `[project.optional-dependencies]` of `pyproject.toml`, the lock file,
  the `deptry` ignores, and the import contracts. No library is added or removed.
- Tooling: `noxfile.py` (the `tests`, `quick_tests`, `docs`, `gallery`, and `checks` sessions, a new `extras` session),
  `.github/workflows/ci.yml` (a job per extra, the default-install and translator jobs), `tests/conftest.py`, and
  `docs/overview/conftest.py`.
- Docs: `README.md`, a new page `docs/overview/user_guide/install.md`, the optional extras section of
  `select_a_ready_made_system.md`, the missing extra entry of `troubleshooting.md`, `CONTRIBUTING.md` for the test
  sessions and the budget, and the changelog.
- Constitution: the Project Profile of `openspec/constitution.md` (runtime dependencies, optional extras, dependency
  placement, LAMMPS, layout) and the example of the lazy import rule, version 1.19.0.
- Other changes: `add-model-exchange` adds `python-libsbml` and `fmpy` to the `exchange` extra and the loader of
  libSBML to `skcomplex.core.extras`, so it depends on this change.
- **BREAKING** for users who relied on the default install bringing every library: they install
  `scikit-complexity[all]`, or the extras their features name. Import paths do not change.
