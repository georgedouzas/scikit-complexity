## Context

See proposal.md - Why. The Project Profile says that a library which `skcomplex.core.components`,
`skcomplex.core.engine`, or `skcomplex.core.analysis` uses MUST be a runtime dependency, and that an optional extra
holds only libraries that a model of `skcomplex.systems` alone needs. So all 46 entries of `[project] dependencies`
are installed by `pip install scikit-complexity`, and the five extras `metabolism`, `structures`, `rna`,
`trajectories`, and `relativity` serve single families of systems.

Two helpers defer imports today. `import_extra(module, system, extra)` in `src/skcomplex/systems/_extras.py`, public as
`skcomplex.systems.import_extra`, imports a module and raises `MissingExtraError` naming the system, the extra, and the
install command. The core cannot import it, since the core never imports `skcomplex.systems`. `load_module(name)` in
`src/skcomplex/core/analysis/_utils.py` is a cached `import_module` that the analyses use for antropy, dit,
mrestimator, igraph, kEDM, and python-sat, and `_identify.py` calls `import_module` directly for PySINDy, PyDMD, and
ReservoirPy. Neither names an extra, and neither is reachable from `components` or `engine`, which sit below
`analysis` in the import layers.

Most other libraries are imported at the top of core modules, so importing any part of the core imports them. The
imports of the libraries that leave the core, found by grepping `src/skcomplex`:

| Library | Eager imports in `skcomplex.core` | Eager imports in `skcomplex.systems` |
| --- | --- | --- |
| `lammps` | `engine/solvers/_lammps.py` | none |
| `jax` | `engine/types.py` (the alias `TracedArray`), `engine/backends/_jax.py`, `engine/compile/_learning_compiler.py`, `engine/solvers/_gradient_descent.py`, `analysis/_lyapunov.py`, `experiments/_calibration.py` | none |
| `optax`, `diffrax` | `engine/solvers/_gradient_descent.py`, `experiments/_calibration.py`; `engine/backends/_jax.py` | none |
| `skfem` | `components/spaces/_cell_complex.py`, `engine/compile/_field_lowering.py` | `physics/heat/_heat.py` |
| `qutip` | `engine/compile/_operator_compiler.py`, `engine/problems/_operator_lowering.py` | `physics/common/quantum/*`, `physics/statistical_mechanics/_quantum_spins.py` |
| `sage.groups`, `sage.libs.gap` | none | `computer_science/automata/_groups.py`, `_alphabets.py`, `computer_science/common/automata/_cayley.py` |
| `sage.all__sagemath_polyhedra` | `analysis/_elementary_modes.py` | none |
| `pysat` | none (`analysis/_automata.py` uses `load_module`) | `computer_science/neural_networks/_perceptron.py` |
| `ordpy`, `nolds`, `powerlaw`, `ennemi`, `pydtmc` | `analysis/_entropy.py`, `_information.py`, `_complexity.py`, `_scaling.py`, `_lyapunov.py`, `_fit.py`, `_markov.py`, `_passage.py` | none |
| `antropy`, `mrestimator`, `dit`, `kedm`, `igraph` | none (all through `load_module`) | none |
| `pysindy`, `pydmd` | none (`experiments/_identify.py` uses `import_module`) | none |
| `reservoirpy` | none (`experiments/_identify.py` uses `import_module`) | `computer_science/neural_networks/_echo_state.py` |
| `SALib`, `optuna`, `pyabc`, `numpyro`, `pypesto` | `experiments/_designs.py`, `_sensitivity.py`, `_calibration.py`, `_identifiability.py` | none |
| `pymoo` | none | `computer_science/evolutionary_computation/_optimisers.py` |
| `pysd` | `engine/translators/_system_dynamics.py`, `_expressions.py`, `_module_writer.py`, `_system_variables.py` | none |

The libraries the core components and the engine read at their heart are imported eagerly by them too: `sklearn`
(`core/base.py`, the root of every class), `networkx` (`components/spaces/_network.py`, `_cell_complex.py`, and twelve
analyses), `pandas` and `xarray` (`core/systems/_data.py`, `engine/runtime/types.py`), `numba` (the backends and the
kernels), `rerun` (`engine/viz`), `xgi` (`components/spaces/_network.py` for hyperedges and `_cell_complex.py` for
boundary matrices), `shapely` (`components/types.py`, `components/spaces/_continuous.py` for regions,
`engine/compile/_pass_compiler.py`, `_state_inference.py`), and `highspy` (`engine/problems/_linear_program_kernel.py`,
the only solver of the linear programs that `ObjectiveLaw` states). `mesa` (`engine/types.py`, the alias `MesaSpace`,
and `engine/solvers/_mesa.py`, which subclasses `mesa.Model`) gives `MesaSolver`, the default solver of the agent
form in `engine/solvers/_defaults.py`, so every agent system needs Mesa to run.

`nox -s tests` installs every extra and runs three groups of pytest with coverage. CI runs only `quick_tests` on four
platform and Python pairs, and a `default-install` job checks that `pip install .` imports the catalog.
`CONTRIBUTING.md` records the budget of the default run: 25 minutes with 3 workers on 8 CPUs, 19 minutes measured on
2026-12-13.

## Goals / Non-Goals

**Goals:**
- A core install that imports, lists every system, and runs every system that declares no extra.
- Extras by purpose, each a whole feature group, so a later change adds a library to an extra and never makes one of
  its own.
- One way to load a library of an extra, from any layer, and one error that names the extra.
- A fast default test run on the core install, sized from a measurement, and every extra tested in CI.

**Non-Goals:**
- Widening the platforms. Windows still lacks passagemath wheels, and macOS on Intel stays unsupported, even though
  `jaxlib` now sits in an extra.
- Removing or replacing a library. Every library stays at its version range.
- A plugin system or entry points for extras. The extras are fixed in the manifest.
- Speeding up the extras' own tests.

## Decisions

- **The grouping, checked against the code.** The agreed grouping holds with four libraries kept in the core and one
  composition. Final grouping:

  | Group | Libraries |
  | --- | --- |
  | core | `numpy`, `scipy`, `passagemath-symbolics`, `passagemath-maxima`, `cysignals`, `numba`, `scikit-learn`, `networkx`, `pandas`, `xarray`, `rerun-sdk`, `mesa`, `xgi`, `shapely`, `highspy` |
  | `particles` | `lammps`, `mpich` |
  | `jax` | `jax`, `optax`, `diffrax` |
  | `fields` | `scikit-fem` |
  | `quantum` | `qutip` |
  | `algebra` | `passagemath-gap`, `passagemath-groups`, `passagemath-polyhedra`, `python-sat` |
  | `analysis` | `antropy`, `ordpy`, `nolds`, `powerlaw`, `ennemi`, `mrestimator`, `pydtmc`, `dit`, `kedm` (with its platform marker), `igraph` |
  | `learning` | `pysindy`, `pydmd`, `reservoirpy` |
  | `inference` | `scikit-complexity[jax]`, `SALib`, `optuna`, `pyabc`, `numpyro`, `pypesto` |
  | `optimization` | `pymoo` |
  | `exchange` | `pysd` |
  | field extras | `metabolism`, `structures`, `rna`, `trajectories`, `relativity`, unchanged |
  | `all` | `scikit-complexity[particles,jax,fields,quantum,algebra,analysis,learning,inference,optimization,exchange,metabolism,structures,rna,trajectories,relativity]` |

  - `xgi` stays in the core, not in `analysis`. `NetworkSpace` checks and converts hyperedges with it and
    `CellComplexSpace` builds its boundary matrices with it, so core components use it, which by the agreed criterion
    makes it core.
  - `shapely` stays in the core, not in `fields`. `ContinuousSpace` checks and indexes its regions with it, the
    region accessor of `components/types.py` returns its `Polygon`, and the pass compiler and state inference read
    region values by its type. Core components use it, and its wheel depends on NumPy alone.
  - `highspy` stays in the core, not in `optimization`. It is the only solver of the linear programs of
    `ObjectiveLaw`, one of the seven law kinds, and `flux_balance` is specified to run without any extra. An extra
    would leave a law kind of the core unusable in the core install.
  - `mesa` stays in the core, not in an `agents` extra. `MesaSolver` is the default solver of the agent form, so an
    extra would take every agent system, a large part of the catalog, out of the core install. The user chose to
    keep it in the core over a native agent solver.
  - `inference` includes `scikit-complexity[jax]`. MCMC and variational calibration run NUTS and SVI of NumPyro on
    the JAX run of the system, and gradient calibration uses Optax, so the group cannot work without `jax`.
  - `networkx`, `scikit-learn`, `pandas`, and `xarray` are foundational: `BaseConfig` derives from scikit-learn's
    `BaseEstimator`, network spaces are NetworkX graphs, and systems take and return pandas and xarray data.
  - `passagemath-gap` and `passagemath-groups` are imported by no core module, only by the automaton systems of
    `computer_science`, and `passagemath-polyhedra` only by `elementary_modes`, so `algebra` needs no change of the
    symbolic layer. `fields` and `optimization` hold one library each now. They are named by purpose so that a later
    library of finite elements or of population optimisers joins them.
  - Alternative considered: extras per library or per change, such as `sbml` or `fmi`. The user rejected them, and
    they would multiply the CI jobs and the table of the docs with every change.
- **One helper in a new root module, the old ones kept.** `skcomplex.core.extras` holds the mapping `EXTRAS` from
  every extra to the top-level modules its libraries provide, `load_extra(module, extra, owner)`, and
  `has_extra(extra)`. `load_extra` first checks with `importlib.util.find_spec` that every module of the extra is
  importable, raises `MissingExtraError` when one is not, with the message of `import_extra` of today, `<owner> needs
  the extra '<extra>'. Install it with pip install 'scikit-complexity[<extra>]'.`, and otherwise imports the module with `importlib.import_module`,
  letting any other `ImportError` through, so a broken module of the library is not mistaken for a missing extra.
  `has_extra` runs the same check and imports nothing. kEDM is left out of the check of `analysis`, since the extra
  installs it only where it has wheels, and `embedding` keeps its own error for the other platforms.
  `skcomplex.systems.import_extra(module, system, extra)` keeps its home, its signature, and its message, and calls
  `load_extra(module, extra, f'The system {system}')`. `load_module(name)` of the analyses becomes
  `load_module(name, owner)`, keeps its cache, looks the extra of `name` up in `EXTRAS`, and calls `load_extra`. The
  root module imports only `skcomplex.core.errors` and joins the root layer of the import contracts beside `errors`
  and `enums`.
  - Alternative: move `import_extra` to the core, as `add-model-exchange` first planned. It breaks every import of
    `skcomplex.systems.import_extra`, so it was rejected.
  - Alternative: make `load_module` the shared helper. It lives in `analysis`, which `components` and `engine` cannot
    import, and moving it is the same break in another place.
  - Alternative: put the helper in `errors`. That module holds errors only, one concern per module.
- **How a core module defers a library.** A module that touches a library of an extra in a few calls calls
  `load_extra` or `load_module` where it needs it, as the analyses already do for dit. A module that subclasses a
  class of the library or names its types in many annotations, such as the JAX backend and its kernels,
  is split: its public class stays in a module that imports no library of an extra, and the code that touches the
  library moves to a private adapter module beside it, such as `engine/backends/_jax_kernels.py`, which
  imports the library at its top and which the public class loads with
  `load_extra('skcomplex.core.engine.backends._jax_kernels', 'jax', 'JaxBackend')` when it is prepared. The alias
  `TracedArray` of `engine/types.py`, which names a type of JAX, moves into that adapter module. The registries `SOLVERS` and `BACKENDS` of `core/systems/_base.py` keep their classes, since the classes
  import no extra library. System modules do the same through `import_extra`, so importing a subfield package never
  needs an extra.
  - Alternative: `if TYPE_CHECKING:` imports for the annotations. The constitution forbids them.
  - Alternative: a module `__getattr__` in the package `__init__`. The constitution allows an `__init__` only its
    docstring and its re-exports.
- **Tags name the extras.** `Tags` gains `extras: frozenset[str] = frozenset()`, the extras an object needs, read with
  `get_tags`. `LammpsSolver` names `particles`, `JaxBackend` and `GradientDescentSolver` `jax`,
  the translators `exchange`, and the analyses and experiments carry the extras of the kinds and methods they offer
  through `carry_tags`, such as `analysis` on `entropy` and `inference` on `calibrate`. A system reports the extras its
  class declares and those of the solver and backend it is given. The library has no `validate` function: the
  compiler builds a validation report in `_get_issues` and `prepare` raises it. `BaseCompiler._get_issues` adds one
  issue with the code `missing-extra` for every extra of the system, its solver, or its backend that is not
  installed, with a fix that gives the install command and the error `MissingExtraError`, so `prepare` raises it
  before compiling, together with the other issues of the report. `check_compatible` does not read extras, since an extra is
  about the install, not about what two objects can run together.
- **Ready-made systems declare their extras.** A system class that needs an extra gives the private class variable
  `_extras`, a tuple of extra names, in its own body, such as `_extras = ('quantum',)` for `QuantumHeisenbergSystem`. The catalog reads it from the sources with the
  reader of `_topics`, so filtering by extras imports nothing. `all_systems` gains `extras`: `None`, the default,
  keeps every system, `'installed'` keeps those whose extras `has_extra` finds, and a sequence keeps those whose
  extras are all in it, so `all_systems(extras=())` lists the systems of the core. A system without the extra stays
  listed, builds, and raises `MissingExtraError` when it is prepared, as the metabolism systems do today. The core CI
  job runs every system that declares no extra, so a missing declaration fails there.
- **Tests carry the extras they need.** `tests/conftest.py` registers the marker `extra(*names)` and the option
  `--extra NAME`. A test whose extras are not installed is skipped with the reason `needs the extra 'NAME'`. With
  `--extra NAME`, only tests marked with that extra are kept. Test modules of a feature of an extra set `pytestmark`.
  `_system_params` marks every system with the extras of its tags. Docstring examples take the extras of the object
  they document from `get_tags`, resolved from the name of the doctest item, so no table is kept by hand. A page of
  the user guide whose blocks need an extra marks those blocks with the fixture fence option of
  `pytest-markdown-docs`, `fixture:extra_NAME`, whose fixtures in `docs/overview/conftest.py` skip without the extra.
  - Alternative: turn any `MissingExtraError` into a skip. It would hide a core feature that wrongly loads an extra,
    so it was rejected.
- **Sessions and CI.** `nox -s tests` installs the core with the `tests` group, runs the three groups of today with
  `--slow` and coverage, and skips the tests of the extras. A new session `extras`, parametrized by the extras of
  `pyproject.toml` read with `tomllib`, installs one extra and runs `pytest --slow --extra NAME` with coverage.
  `quick_tests` installs the core and keeps only core paths in `QUICK_TESTS`. The constant `EXTRAS` of today becomes
  `-G all`, which `docs`, `gallery`, and the conventions check install. The dependency audit exports `-G all`, so
  every library stays audited. In CI the `tests` job keeps its matrix on the core install, a new `extras` job runs
  `nox -s "extras(extra='NAME')"` on Linux with the newest Python for every extra, the `default-install` job also
  simulates the systems of `all_systems(extras=())` that the test sample picks, one per subfield, and the
  `translators` job installs `.[exchange]`.
- **Measurement before the budget.** The first task measures today's suite, with every library installed, on an idle
  machine with 8 CPUs and 3 workers, and records the numbers below before any code moves. The method:
  1. Run the default run, `pytest -n 3 -p no:randomly --durations=0 --junitxml=default.xml`, and the gate groups of
     `nox -s tests` with `--slow`, each with its own junit file, and record the wall time of each.
  2. Classify every test file as core or as the extra it needs, from the subject module it mirrors and the table of
     Context, and every test of a system by the libraries its module imports and the form of its default solver. Sum the junit times by class. The audit of task 4.1 later confirms the classes of the
     systems.
  3. Record the start-up of a worker with `python -X importtime -c "import skcomplex.core.experiments"`, summed by
     top-level package, which splits Sage, JAX, QuTiP, PySD, and the rest.
  4. Record the Numba compile time of the core files with a listener on `numba:compile` of `numba.core.event`, and
     the time Sage takes outside its import with `--durations` of the symbolic tests.

  | Measure | Value |
  | --- | --- |
  | Default run, wall time | 23:42 on 2026-12-13, and 11:23 on 2026-12-14 at a load average of 8 |
  | Gate groups, wall time each | systems 35:44, other tests 23:53, documents 4:48, on 2026-12-14 at a load of 10 to 16 |
  | Test time of core files / of the extras | 69.3% / 30.7% of 3969 s on 2026-12-13, and 74.4% / 25.6% of 1866 s on 2026-12-14 |
  | Worker start-up, Sage / extras / rest | 1.5 s / 1.3 s / 4.9 s |
  | Numba compile time in core files | 135 s and 51 s in the two default runs |

  The machine was not idle: another project kept the load average between 4 and 37 over the runs, so the wall times of
  the two days differ by a factor of two, while the shares of the core differ by 5 points. The default runs on the
  core install after the split took 9:08 and 8:04 at a load average of 4 to 7, with 10088 tests passing, which matches
  the core share of the second default run, 1389 s of test time against 1472 s and 1283 s.

  Every collected test, 13400 with `--slow`, falls in one class from its `extra` marks: 12426 core, 974 of an extra,
  and 2 that need both `analysis` and `learning`. With the second default run, the one measured beside the runs on the
  core install, the budget is 74.4% of 11:23 plus a start-up of 6.4 s without the extras, 8:34, rounded up to 9 minutes.

  The budget of the fast run, the default run on the core install, is the measured core share, its test time plus a
  worker start-up without the extra libraries, rounded up to the next whole minute. Task 7.1 runs it on the core
  install after the split and records both the budget and the measured time in `CONTRIBUTING.md`. If the core share is
  close to the whole, the report says so, and the budget follows the measurement rather than a hoped-for number.
- **The constitution amendment.** The Project Profile of `openspec/constitution.md` changes:
  - Runtime dependencies: the core list of the grouping, each with its reason as now.
  - Optional extras: every extra of the grouping with its libraries and its purpose, and `all`.
  - Dependency placement, rewritten: "A library that a module of `skcomplex.core` imports at its top MUST be a runtime
    dependency, whatever its licence. Every other library MUST sit in an optional extra named by its purpose, such as
    `quantum` or `analysis`, which holds a whole feature group, never the library of one change, and a new library
    joins the extra of its purpose. A core or system module MUST load a library of an extra only through
    `skcomplex.core.extras.load_extra` or the helpers that delegate to it, when a feature runs, and every feature and
    ready-made system that needs an extra MUST name it in its tags and raise `MissingExtraError` naming it. `all`
    MUST hold every extra."
  - LAMMPS: the `particles` extra holds `lammps` with `mpich`.
  - Layout: `skcomplex.core.extras` joins the root modules that import no package.
  - The body rule on lazy imports names `skcomplex.core.extras.load_extra` as its example in place of
    `skcomplex.systems.import_extra`.

  The governance rule makes this MINOR, 1.18.0 to 1.19.0: code that obeyed the old rule obeys the new one, and the
  amendment adds the guidance on extras and tags.
- **Breaking, and in the changelog.** The commit that moves the dependencies is `build!: split the dependencies into
  extras by purpose`, with a `BREAKING CHANGE:` trailer that tells users to install `scikit-complexity[all]` for the
  previous install, so `nox -s changelog` lists it first.

### Audit of the ready-made systems

Task 4.1 audited the 726 systems of `all_systems()` on 2026-12-14, statically from the imports of their modules, the
extras of their default solvers, backends, and components, and the analyses and experiments their modules call, and
dynamically: in a process whose `sys.meta_path` hides every module of `EXTRAS` and the GAP, groups, and polyhedra
modules of Sage, every package of `skcomplex.systems` imports, and every system is built with `random_state=0`,
prepared, and simulated for three frames 0.05 apart, or in whole steps. 693 systems run, among them all 113 of the
agent form, since Mesa is core. The other 33 raise `MissingExtraError`, and each runs when only the extras it declares
are shown. Every field keeps core systems: physics 187 of 194, biology 189 of 198, computer science 27 of 42, social
63 of 63, economics 79 of 79, mathematics 87 of 88, chemistry 13 of 13, and engineering 48 of 49.

| System or family | Extras | Why |
| --- | --- | --- |
| `CometsSystem`, `CommunityFBASystem`, `DynamicMultispeciesFBASystem`, `DynamicFBASystem`, `MetabolicPerturbationsSystem`, `RegulatoryFBASystem` | `metabolism` | COBRApy, StrainDesign, or MICOM read or solve the network. `FluxBalanceSystem` runs on HiGHS and stays core. |
| `EarlyStageFoldingIntermediateSystem`, `FuzzyOilDropSystem` | `structures` | Biopython reads the structure or the hydrophobicity scale. |
| `RNANeutralNetworksSystem` | `rna` | ViennaRNA folds the sequences. |
| `LightBendingSystem`, `KerrFrameDraggingSystem`, `SchwarzschildPrecessionSystem`, `FLRWCosmologySystem`, `OppenheimerSnyderCollapseSystem` | `relativity` | `SpacetimeSpace`, whose tags now name `relativity`, derives its connection with EinsteinPy. |
| `FreeGroupAutomatonSystem`, `LamplighterAutomatonSystem`, `HeisenbergAutomatonSystem`, `BaumslagSolitarAutomatonSystem`, `GrigorchukAutomatonSystem`, `MullerAutomatonSystem`, `LifeInATreeSystem`, `SurjectiveLinearAutomatonSystem`, `SelfIndexedShiftSystem` | `algebra` | `CayleySpace`, whose tags now name `algebra`, enumerates the group with GAP, and the groups of `_groups.py` are GAP groups. |
| `GroupDifferenceAutomatonSystem` | `algebra` | Its default alphabet is the symmetric group of GAP. |
| `PerceptronSatisfiabilitySystem` | `algebra` | `SatisfiabilityInteraction` decides the constraints with PySAT. It is of the agent form, and Mesa is not why. |
| `EvolutionaryOptimisersSystem` | `optimization` | `OptimizationInteraction` runs the pymoo algorithms of its default `'differential-evolution'`. It is of the agent form, and its option `'annealing'` alone runs in the core. |
| `EchoStateNetworkSystem` | `learning` | ReservoirPy draws the recurrent weights. |
| `NextGenerationReservoirSystem`, `KoopmanModelPredictiveControlSystem` | `learning` | They fit their model with `identify`, whose methods need the extra. |
| `ElmanNetworkSystem` | `jax` | It trains with `GradientDescentSolver` on the JAX backend. |
| `NetworkStructureAnalysisSystem` | `analysis` | It runs `motifs`, whose kinds need igraph. |
| `HeatLShapeSystem` | `fields` | scikit-fem builds its L-shaped mesh. |
| `QuantumHeisenbergSystem` | `quantum` | Its default `LindbladSolver` runs QuTiP. |
| Helper modules: `biology/common/metabolism/_analyses.py`, `_cobra_io.py` | `metabolism` (module `_extras`) | Their functions call COBRApy and StrainDesign. The module constant `_extras` marks their docstring examples. |
| Helper modules: `biology/systems_biology/_structures.py`, `_backbone_geometry.py` | `structures` (module `_extras`) | Their functions read structures with Biopython. |
| Helper modules: `computer_science/automata/_groups.py`, `computer_science/common/automata/_cayley.py` | `algebra` (module `_extras`) | The groups and `CayleySpace` are built with GAP. |
| Helper modules: `physics/common/quantum/_measures.py`, `_mode.py` | `quantum` (module `_extras`) | `operator_measures` and `mode_space` call QuTiP. |
| Helper module: `physics/common/relativity/_spacetime.py` | `relativity` (module `_extras`) | `SpacetimeSpace` derives its connection with EinsteinPy. |
| Every other system, of every form | none | Its imports, solver, backend, components, and analyses are core. `SchrodingerSystem` is core by default, and with `formulation='operators'` its quantum solver raises `MissingExtraError` naming `quantum` when it runs. The qubit and spin one half operators are constant matrices, so building a quantum element needs no extra. |

## Risks / Trade-offs

- [A core module still imports a library of an extra at its top] → The core CI job imports every module of the
  package in an environment without the extras, and a test of `skcomplex.core.extras` asserts that importing
  `skcomplex.core.experiments` and calling `all_systems()` leaves no module of an extra in `sys.modules`.
- [A system needs an extra it does not declare] → The core job runs every system without `_extras`, and fails with
  the `MissingExtraError` that names the missing declaration.
- [The extras table drifts from the manifest] → A test compares `EXTRAS` with the `Requires-Dist` entries of the
  installed metadata of the package by their `extra ==` markers, through the module names of `importlib.metadata`.
- [The extra `learning` and the parameter `learning` of a system differ] → The parameter trains learned laws on the
  JAX backend and needs `jax`, while the extra identifies dynamics from data. The install page lists both.
- [Coverage is split across jobs] → Each job reports the coverage of what it runs, and a module of an extra is
  covered by the job of its extra, so the rule that a change does not lower the coverage of its module still holds
  there.
- [More CI jobs] → Sixteen extras run on one platform and one Python each, in parallel, and the core job keeps the
  matrix of today.

## Migration Plan

Users who relied on the full default install run `pip install 'scikit-complexity[all]'`, or install the extras that
the `MissingExtraError` messages name. Contributors install with `pdm install -G all` to work on any feature, and
`pdm tests` runs the core suite. No import path changes. Rollback restores the dependency lists of `pyproject.toml`;
the deferred imports stay correct with every library installed.
