# optional-extras Specification

## Purpose

The core install of scikit-complexity holds the libraries of the simple systems and the default visualization
backend, and every other library sits in an optional extra named by its purpose. This capability defines the
extras, how a feature loads the library of an extra and names it in its tags, and how a missing extra is reported.

## Requirements

### Requirement: The core install holds only the foundational libraries
`pip install scikit-complexity` SHALL install the core libraries alone: NumPy, SciPy, the passagemath symbolics and
Maxima distributions with cysignals, Numba, scikit-learn, NetworkX, pandas, xarray, the Rerun SDK, Mesa, XGI, Shapely,
and HiGHS. Importing any module of the package and listing the catalog SHALL work in the core install and SHALL import
no library of an extra.

#### Scenario: Core install
- **WHEN** a user installs the package without extras into a new environment and lists its installed distributions
- **THEN** none of LAMMPS, JAX, scikit-fem, QuTiP, the passagemath GAP, groups, or polyhedra distributions,
  python-sat, the analysis libraries, PySINDy, PyDMD, ReservoirPy, SALib, Optuna, pyABC, NumPyro, pyPESTO, pymoo, or
  PySD is installed

#### Scenario: Import without extras
- **WHEN** a user imports `skcomplex.core.experiments` and calls `all_systems()` in the core install
- **THEN** both succeed, and no module of a library of an extra is in `sys.modules`

### Requirement: Extras group whole features by purpose
The package SHALL offer the extras `particles`, `jax`, `fields`, `quantum`, `algebra`, `analysis`,
`learning`, `inference`, `optimization`, `exchange`, `metabolism`, `structures`, `rna`, `trajectories`, and
`relativity`, each holding the libraries of one purpose, and the extra `all` SHALL install every one of them. A new
library SHALL join the extra of its purpose, and no extra SHALL be made for the libraries of a single change.

#### Scenario: Everything
- **WHEN** a user installs `scikit-complexity[all]`
- **THEN** every library of every extra is installed, and every test of the suite can run

#### Scenario: One extra
- **WHEN** a user installs `scikit-complexity[quantum]`
- **THEN** QuTiP is installed, and no library of another extra is

### Requirement: The extras of computing methods hold their libraries
The extras SHALL hold: `particles` LAMMPS with MPICH, `jax` JAX, Optax, and Diffrax, `fields`
scikit-fem, `quantum` QuTiP, and `algebra` the passagemath GAP, groups, and polyhedra distributions and python-sat. The
field extras `metabolism`, `structures`, `rna`, `trajectories`, and `relativity` SHALL keep their libraries.

#### Scenario: Particles bring MPI
- **WHEN** a user installs `scikit-complexity[particles]`
- **THEN** LAMMPS and MPICH are installed, and the LAMMPS backend starts

### Requirement: The extras of analysis and experiments hold their libraries
The extras SHALL hold: `analysis` antropy, ordpy, nolds, powerlaw, ennemi, mrestimator, PyDTMC, dit, kEDM where it has
wheels, and igraph, `learning` PySINDy, PyDMD, and ReservoirPy, `inference` SALib, Optuna, pyABC, NumPyro, pyPESTO,
and the `jax` extra, `optimization` pymoo, and `exchange` PySD.

#### Scenario: Inference brings JAX
- **WHEN** a user installs `scikit-complexity[inference]`
- **THEN** NumPyro, JAX, and Optax are installed, and MCMC calibration runs on the JAX run of a system

### Requirement: A missing extra raises an error that names it
Every feature that needs a library of an extra, whether a solver, a backend, a compiler, a translator, an analysis
kind, an experiment method, a component, or a ready-made system, SHALL raise `MissingExtraError` when it is used
without the extra. The message SHALL name the feature, the extra, and the command `pip install
'scikit-complexity[<extra>]'`. Importing the module of the feature SHALL NOT raise.

#### Scenario: Particle solver without LAMMPS
- **WHEN** a user simulates a particle system with `LammpsSolver` in the core install
- **THEN** `MissingExtraError` names `LammpsSolver`, the extra `particles`, and
  `pip install 'scikit-complexity[particles]'`

#### Scenario: Analysis kind without its library
- **WHEN** a user asks `entropy` for the kind `'lempel-ziv'` in the core install
- **THEN** `MissingExtraError` names the analysis and the extra `analysis`

#### Scenario: Calibration without inference
- **WHEN** a user calibrates a system with the method `'mcmc'` in the core install
- **THEN** `MissingExtraError` names the calibration and the extra `inference`

#### Scenario: Import stays free
- **WHEN** a user imports `LammpsSolver`, `JaxBackend`, and `SystemDynamicsTranslator` in the core install
- **THEN** every import succeeds

#### Scenario: A broken library is not a missing extra
- **WHEN** every library of an extra is installed and one of them fails while it is imported
- **THEN** its own error is raised, not `MissingExtraError`

### Requirement: Ready-made systems declare their extras
Every ready-made system that needs an extra SHALL declare it in its class, readable without importing its module, and
SHALL report it in its tags. Without the extra it SHALL stay listed in the catalog, build, and raise
`MissingExtraError` when it is prepared. Every system that declares no extra SHALL prepare and simulate in the core
install, and the systems of the core SHALL include systems of every field.

#### Scenario: Core system
- **WHEN** a user prepares and simulates `LotkaVolterraSystem` and `LorenzSystem` in the core install
- **THEN** both run, and neither declares an extra

#### Scenario: System of an extra
- **WHEN** a user prepares `QuantumHeisenbergSystem` in the core install
- **THEN** `MissingExtraError` names the system and the extra `quantum`, and `all_systems()` lists the system

#### Scenario: Every field has core systems
- **WHEN** a user lists `all_systems(extras=())` and groups the systems by field
- **THEN** every field of the catalog holds at least one system

### Requirement: The table of extras agrees with the package metadata
The library SHALL know which modules every extra provides, and that table SHALL name the same extras and the same
libraries as the published metadata of the package.

#### Scenario: Drift
- **WHEN** a contributor adds a library to an extra in the manifest without adding its modules to the table
- **THEN** the test of the table fails and names the extra and the library

### Requirement: The install documentation names the extra of every feature
The README and the Install page of the user guide SHALL give the command of the core install, of one extra, and of
`all`, and SHALL hold a table of every extra with its libraries and the features that need it: solvers, backends,
analyses, experiments, translators, and families of ready-made systems.

#### Scenario: Finding the extra of a feature
- **WHEN** a reader looks up `LammpsSolver`, `calibrate(method='mcmc')`, or the quantum systems on the Install page
- **THEN** the table names `particles`, `inference`, and `quantum`, with the install command

#### Scenario: Breaking change stated
- **WHEN** a reader opens the changelog of the release that splits the dependencies
- **THEN** a breaking entry says that the default install no longer brings every library and that
  `scikit-complexity[all]` does
