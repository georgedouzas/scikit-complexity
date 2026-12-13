## 1. Measurement

- [ ] 1.1 Before any other change, with every library installed, on an idle machine with 8 CPUs and 3 workers, run the
  default run with `pytest -n 3 -p no:randomly --durations=0 --junitxml=default.xml` and each group of `TEST_GROUPS`
  of `noxfile.py` with `--slow` and a junit file of its own, record the start-up of a worker with `python -X
  importtime -c "import skcomplex.core.experiments"` summed by top-level package, and the Numba compile time of the
  core test files with a recorder of `numba:compile` events, and verify the table of the Measurement decision of
  `design.md` holds every value, with the date
- [ ] 1.2 Classify every test file as core or as the extra it needs, from the subject module it mirrors and the table of
  imports in Context, sum the junit times by class, write the core and extra shares and the resulting budget of the
  fast run into `design.md`, and verify the shares add up to the measured total within the run-to-run spread of two
  runs

## 2. The extras module and the helpers

- [ ] 2.1 Add the root module `src/skcomplex/core/extras.py` with `EXTRAS`, `has_extra(extra)`, and `load_extra(module,
  extra, owner)`, which checks the modules of the extra with `importlib.util.find_spec` before importing, add it to the
  root layer of the import contracts in `pyproject.toml`, and verify with `tests/core/test_extras.py` the scenarios of
  a missing extra, a module that loads, a broken library that is not a missing extra, and an unknown extra, and that
  `nox -s checks -- quality` passes with `import-linter`
- [ ] 2.2 Make `import_extra` of `src/skcomplex/systems/_extras.py` call `load_extra` with its signature and message
  unchanged, make `load_module` of `src/skcomplex/core/analysis/_utils.py` take `owner`, look its extra up in
  `EXTRAS`, and call `load_extra`, update its callers, and verify the tests of the metabolism, structure, RNA, and
  relativity systems and of the analyses pass unchanged
- [ ] 2.3 Add `extras` to `Tags` in `src/skcomplex/core/_tags.py`, report it from `get_tags`, and make `validate`
  report a missing extra with the code `missing-extra` and the install command, replacing its check of optional
  backends, and verify the scenarios of `capability-tags` with tests in `tests/core/test_tags.py` and the validation
  tests

## 3. Deferring the libraries in the core

- [ ] 3.1 `particles` and `agents`: make `LammpsSolver` load LAMMPS in its preparation, split the Mesa code of
  `src/skcomplex/core/engine/solvers/_mesa.py`, `_AgentSystem` and the agent classes, into the adapter module
  `_mesa_model.py` that `MesaSolver` loads with `load_extra`, move `MesaSpace` there from `engine/types.py`, tag both
  solvers with their extras, and mark their test modules, and verify their tests pass with the extras and that
  `import skcomplex.core.engine.solvers` imports neither library
- [ ] 3.2 `jax`: move the JAX code of `engine/backends/_jax.py`, `engine/compile/_learning_compiler.py`, and
  `engine/solvers/_gradient_descent.py` into adapter modules loaded with `load_extra`, move `TracedArray` from
  `engine/types.py`, load JAX in `analysis/_lyapunov.py` only for the kinds that need it, tag `JaxBackend`,
  `GradientDescentSolver`, and the learning compiler, mark their tests, and verify they pass with the extra and that
  `import skcomplex.core.systems` imports no JAX, Optax, or Diffrax
- [ ] 3.3 `fields` and `quantum`: load scikit-fem in the mesh preparation of `components/spaces/_cell_complex.py` and
  in the mesh assembly of `engine/compile/_field_lowering.py`, and QuTiP in `engine/compile/_operator_compiler.py` and
  `engine/problems/_operator_lowering.py`, tag the mesh and operator paths, mark their tests, and verify they pass with
  the extras and that the lattice tests of the cell complex pass without them
- [ ] 3.4 `algebra` and `analysis`: load Polyhedron of `passagemath-polyhedra` in `analysis/_elementary_modes.py` and
  ordpy, nolds, powerlaw, ennemi, and PyDTMC in the entropy, information, complexity, scaling, Lyapunov, fit, Markov,
  and passage analyses through `load_module`, carry the extras of their kinds in their tags, mark their tests, and
  verify the scenarios of `analysis-adapters` and `dynamical-invariants` with tests in both installs
- [ ] 3.5 `learning`, `inference`, and `exchange`: load SALib, Optuna, pyABC, NumPyro, pyPESTO, JAX, and Optax in the
  experiments of designs, sensitivity, calibration, and identifiability per method, PySINDy, PyDMD, and ReservoirPy in
  `identify` through `load_extra`, and PySD in an adapter module of the translators, tag the experiments and
  `SystemDynamicsTranslator`, mark their tests, and verify the calibration scenario of `optional-extras` and that a
  grid `sweep` runs in the core install
- [ ] 3.6 Add a test to `tests/core/test_extras.py` that imports every module of `skcomplex.core` in a subprocess whose
  import system hides the libraries of every extra, and verify it passes and that it fails when an eager import of
  Mesa is put back in `engine/types.py`

## 4. Ready-made systems

- [ ] 4.1 Audit every ready-made system for the extras it needs, from its imports, its default solver and backend, and
  its analyses, by running `all_systems()` in an environment of each extra, and verify the audit lists every system of
  the agent form under `agents`
- [ ] 4.2 Load the extra libraries of the system modules through `import_extra`: the quantum family of
  `physics/common/quantum` and the quantum spins, the finite-element systems of `physics/heat`, the automaton groups
  and alphabets of `computer_science`, the perceptron, the echo state network, and the evolutionary optimisers, and
  verify that every subfield package imports in the core install
- [ ] 4.3 Give every system of the audit its `_extras` in its class body, make `get_tags` of a system report them with
  the extras of its solver and backend, and verify the scenarios of `optional-extras` on ready-made systems with tests
- [ ] 4.4 Read `_extras` statically in `src/skcomplex/systems/_catalog.py`, add the parameter `extras` to
  `all_systems`, and verify the scenarios of `model-catalog` with tests in `tests/systems/test_catalog.py`, including
  that every field holds a system of the core

## 5. Manifest and tooling

- [ ] 5.1 Move the libraries of `[project] dependencies` into the extras of the grouping in `pyproject.toml`, add `all`,
  update the `deptry` ignores and module map, and relock, and verify `pdm install --prod` installs no library of an
  extra, `pdm install -G all` installs every one, and the metadata test of `tests/core/test_extras.py` passes
- [ ] 5.2 Add the marker `extra` and the option `--extra` to `tests/conftest.py`, mark the tests over every system from
  their tags in `_system_params`, the doctests from the tags of the objects they document, and add the fixtures
  `extra_<name>` to `docs/overview/conftest.py` for the guide blocks, and verify the scenarios of `test-suite` on tests
  of an extra
- [ ] 5.3 Make `nox -s tests` and `quick_tests` install the core alone, add the session `extras` parametrized by the
  extras of `pyproject.toml`, make `docs`, `gallery`, the conventions check, and the dependency audit install `-G all`,
  and verify `nox -s tests` reports the tests of the extras as skipped and `nox -s "extras(extra='quantum')"` runs them
- [ ] 5.4 Add the `extras` job to `.github/workflows/ci.yml` with one entry per extra, make the `default-install` job
  simulate the sampled systems of `all_systems(extras=())`, install `.[exchange]` in the `translators` job and `-G
  all` in the `gallery` job, and verify the workflow passes `actionlint` and a pushed branch shows one job per extra

## 6. Constitution and documentation

- [ ] 6.1 Amend `openspec/constitution.md` as the amendment decision of `design.md` states: the runtime dependencies,
  the optional extras, the rule of dependency placement, LAMMPS, the layout, the example of the lazy import rule, and
  the version 1.19.0 with the date, and verify the profile names every extra of `pyproject.toml` and that `nox -s
  checks -- specs` passes
- [ ] 6.2 Rewrite the Installation section of `README.md` with the core install, one extra, and `all`, add the page
  `docs/overview/user_guide/install.md` with the table of every extra, its libraries, and the solvers, backends,
  analyses, experiments, translators, and families of systems that need it, add it to the navigation of
  `properdocs.yml`, point the optional extras section of `select_a_ready_made_system.md` to it and to
  `all_systems(extras=...)`, update the missing extra entry of `troubleshooting.md`, and verify the strict docs build
  and that the Python blocks of both documents run in the core install
- [ ] 6.3 Update the test sessions, the extras session, and the installs of `CONTRIBUTING.md` and
  `docs/development/index.md`, and verify every command they give runs

## 7. Verification

- [ ] 7.1 Run the default run in the core install with the setup of task 1.1, record the budget set in task 1.2 and the
  measured time with the date in `CONTRIBUTING.md`, and verify the run meets the budget
- [ ] 7.2 Commit the manifest change as `build!: split the dependencies into extras by purpose` with a `BREAKING CHANGE:`
  trailer that names `scikit-complexity[all]`, and verify `nox -s changelog` lists it under the breaking changes
- [ ] 7.3 Run `nox -s formatting`, `nox -s checks`, the strict docs build, `nox -s tests`, and `nox -s extras`, and fix
  every finding
