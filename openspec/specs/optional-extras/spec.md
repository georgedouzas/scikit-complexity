# optional-extras Specification

## Purpose

The core install of scikit-complexity holds the libraries of the simple systems and the default visualization
backend, and every other library sits in an optional extra named by its purpose. This capability defines the
extras, how a feature loads the library of an extra and names it in its tags, and how a missing extra is reported.

## Requirements

### Requirement: The core install holds only the foundational libraries
`pip install scikit-complexity` SHALL install the core libraries alone: NumPy, SciPy, the passagemath symbolics and
Maxima distributions with cysignals, Numba, scikit-learn, NetworkX, pandas, xarray, the Rerun SDK, Mesa, XGI, Shapely,
and HiGHS. Importing any module of the package SHALL work in the core install and SHALL import
no library of an extra.

#### Scenario: Core install
- **WHEN** a user installs the package without extras into a new environment and lists its installed distributions
- **THEN** none of LAMMPS, JAX, scikit-fem, QuTiP, the passagemath GAP, groups, or polyhedra distributions,
  python-sat, the analysis libraries, PySINDy, PyDMD, ReservoirPy, SALib, Optuna, pyABC, NumPyro, pyPESTO, pymoo,
  PySD, COBRApy, Biopython, MDTraj, ViennaRNA, or EinsteinPy is installed

#### Scenario: Import without extras
- **WHEN** a user imports `skcomplex.experiments` in the core install
- **THEN** the import succeeds, and no module of a library of an extra is in `sys.modules`

### Requirement: Extras group whole features by purpose
The package SHALL offer the extras `physics-particles`, `physics-quantum`, `finite-elements`, `algebra`, `analysis`,
`learning`, `inference`, and `exchange`, each holding the libraries of one purpose, and the extra `all` SHALL install
every one of them. A new library SHALL join the extra of its purpose, and no extra SHALL be made for the libraries of a
single change.

#### Scenario: Everything
- **WHEN** a user installs `scikit-complexity[all]`
- **THEN** every library of every extra is installed, and every test of the suite can run

#### Scenario: One extra
- **WHEN** a user installs `scikit-complexity[physics-quantum]`
- **THEN** QuTiP is installed, and no library of another extra is

#### Scenario: Former names
- **WHEN** a user installs `scikit-complexity[jax]`, `[particles]`, `[quantum]`, or `[trajectories]`
- **THEN** the installer reports that the package offers no such extra

### Requirement: The extras of computing methods hold their libraries
The extras SHALL hold: `physics-particles` LAMMPS with MPICH, `physics-quantum` QuTiP, `finite-elements` scikit-fem,
and `algebra` the passagemath GAP, groups, and polyhedra distributions and python-sat.

#### Scenario: Particles bring MPI
- **WHEN** a user installs `scikit-complexity[physics-particles]`
- **THEN** LAMMPS and MPICH are installed, and the LAMMPS backend starts

#### Scenario: Structures read trajectories
- **WHEN** a user installs `scikit-complexity[biology-structures]`
- **THEN** the installer reports that the package offers no such extra, and Biopython and MDTraj come with the
  `gallery` group

### Requirement: The extras of analysis and experiments hold their libraries
The extras SHALL hold: `analysis` antropy, ordpy, nolds, powerlaw, ennemi, mrestimator, PyDTMC, dit, kEDM where it has
wheels, and igraph, `learning` JAX, Optax, Diffrax, PySINDy, PyDMD, and ReservoirPy, `inference` SALib, Optuna,
pyABC, NumPyro, pyPESTO, and the `learning` extra, and `exchange` PySD.

#### Scenario: Inference brings JAX
- **WHEN** a user installs `scikit-complexity[inference]`
- **THEN** NumPyro, JAX, and Optax are installed, and MCMC calibration runs on the JAX run of a system

#### Scenario: Learning brings the JAX backend
- **WHEN** a user installs `scikit-complexity[learning]` and trains a system by gradient steps
- **THEN** the JAX backend and the gradient solver run

### Requirement: A missing extra raises an error that names it
Every feature that needs a library of an extra, whether a solver, a backend, a compiler, a translator, an analysis
kind, an experiment method, or a component, SHALL raise `MissingExtraError` when it is used
without the extra. The message SHALL name the feature, the extra, and the command `pip install
'scikit-complexity[<extra>]'`. Importing the module of the feature SHALL NOT raise.

#### Scenario: Particle solver without LAMMPS
- **WHEN** a user simulates a particle system with `LammpsSolver` in the core install
- **THEN** `MissingExtraError` names `LammpsSolver`, the extra `physics-particles`, and
  `pip install 'scikit-complexity[physics-particles]'`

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

### Requirement: The table of extras agrees with the package metadata
The library SHALL know which modules every extra provides, and that table SHALL name the same extras and the same
libraries as the published metadata of the package.

#### Scenario: Drift
- **WHEN** a contributor adds a library to an extra in the manifest without adding its modules to the table
- **THEN** the test of the table fails and names the extra and the library

### Requirement: The install documentation names the extra of every feature
The README and the Install page of the user guide SHALL give the command of the core install, of one extra, and of
`all`, and SHALL hold a table of every extra with its libraries and the features that need it: solvers, backends,
analyses, experiments, and translators.

#### Scenario: Finding the extra of a feature
- **WHEN** a reader looks up `LammpsSolver`, `calibrate(method='mcmc')`, or the operator compiler on the Install page
- **THEN** the table names `physics-particles`, `inference`, and `physics-quantum`, with the install command

#### Scenario: Breaking change stated
- **WHEN** a reader opens the changelog of the release that splits the dependencies
- **THEN** a breaking entry says that the default install no longer brings every library and that
  `scikit-complexity[all]` does

### Requirement: Extras are named after their field or their feature
An extra whose libraries serve the systems of one field SHALL be named `<field>-<topic>` after that field. An extra
that serves a feature of the core that any field may use SHALL be named after that feature. No extra SHALL be named
after a library.

#### Scenario: Field extra
- **WHEN** a reader looks up the extra of the operator compiler on the Install page
- **THEN** it is `physics-quantum`

#### Scenario: Feature extra
- **WHEN** a reader looks up the extra of training a system by gradient steps
- **THEN** it is `learning`, and no extra is named `jax`

### Requirement: The libraries of the gallery sit in the gallery group
The package SHALL NOT offer the extras `physics-relativity`, `biology-metabolism`, `biology-structures`,
`biology-rna`, and `optimization`. Their libraries, EinsteinPy, COBRApy, StrainDesign, MICOM, Biopython, MDTraj,
ViennaRNA, and pymoo, SHALL sit in the `gallery` dependency group, which the documentation build and the gallery run
install.

#### Scenario: A removed extra
- **WHEN** a user installs `scikit-complexity[biology-rna]`
- **THEN** the installer reports that the package offers no such extra

#### Scenario: The gallery environment
- **WHEN** a contributor lists the distributions installed in the environment of the gallery run
- **THEN** EinsteinPy, COBRApy, StrainDesign, MICOM, Biopython, MDTraj, ViennaRNA, and pymoo are installed
