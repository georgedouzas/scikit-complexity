# Tasks

Start only after `simplify-user-specs` (#81) is archived. Every test task edits the test module that mirrors the source
module it names, such as `tests/core/systems/test_base.py` for `src/skcomplex/core/systems/_base.py`. Agents that run
pytest in parallel set `NUMBA_NUM_THREADS`, `OMP_NUM_THREADS` and the BLAS thread counts to 1, at most four agents run
at a time, and each merges into `development` before the next wave starts.

## 1. Setup

- [x] 1.1 Rerun `openspec validate system-data-and-run-query --strict` after #81 is archived, and rebase every MODIFIED
  block of `base-interfaces`, `model-library`, `learning-dynamics` and `data-driven-dynamics` whose archived text
  differs from the copy in this change. Verify the command prints that the change is valid.
- [x] 1.2 Record a baseline outside the repository, in the scratchpad: for every system that `all_systems()` lists, the
  frame times and final state of `prepare().simulate()` with `random_state=0`, run in small groups to stay within
  memory. Verify the baseline file holds one entry per listed system.
- [x] 1.3 Add `xarray>=2025.11.0` to `[project] dependencies` in `pyproject.toml` and relock with PDM. Verify
  `pdm lock --check` passes and `deptry` reports no finding for `xarray`.
- [x] 1.4 Amend the Project Profile of `openspec/constitution.md`: replace the sentence that makes the end time and the
  time between frames constructor parameters with the rule of design decision 1, add `xarray` to the runtime
  dependencies, and bump the version to 1.18.0 with today's date. Verify by reading the amended paragraphs and
  checking that no sentence of the Profile names `until` or `dt` as settings.

## 2. One data structure

- [x] 2.1 Add the type alias `Data` to `src/skcomplex/core/engine/runtime/types.py`, naming a mapping of
  `(times, values)` or values, a pandas DataFrame, an `xarray.Dataset` and `TrajectoryResult`. Verify mypy passes on
  the package.
- [x] 2.2 Add `TrajectoryResult.to_dataset()` in `src/skcomplex/core/engine/runtime/_trajectories.py`, with states and
  observables over `time`, and `member` or space axes for groups and fields, with a docstring example. Verify new
  tests in `tests/core/engine/runtime/test_trajectories.py` for an ODE run, a group of agents and a lattice field pass.
- [x] 2.3 Add the public function `as_dataset` in a new module `src/skcomplex/core/systems/_data.py`, re-exported by
  `skcomplex.core.systems`, converting each accepted input and raising a named `ValidationError` for any other. Verify
  `tests/core/systems/test_data.py` covers the dict, DataFrame, Dataset and trajectory inputs, values at one time,
  `event` data and an unknown input.

## 3. Settings, history and query of systems

- [x] 3.1 In `src/skcomplex/core/engine/runtime/_simulations.py`, replace `until` and `dt` of `Simulation` with frame
  `times`, walk them in `_advance_frames`, reject times that are not whole steps for discrete, learning and rewriting
  forms, and give `apply` and `extend` times. Update `run_problem` in `_utils.py` to match. Verify
  `tests/core/engine/runtime/test_simulations.py` and `test_utils.py` pass, with new cases for irregular times and
  fractional steps.
- [x] 3.2 Replace the schedule of `Simulation` with a private table of drive data, set at every frame by the last data
  time at or before it, keeping the domain and matrix checks. Verify the scenarios of the requirement on drive data
  and "Scheduled probability above one" pass as tests in `tests/core/engine/runtime/test_simulations.py`.
- [x] 3.3 In `src/skcomplex/core/systems/_base.py` and `_system.py`, remove `until` and `dt` from the constructors, add
  `bindings`, `learning` and `learning_params`, check them in `_check` with errors that name the system and the
  parameter, and remove the class attribute `schedule`. Verify `tests/core/systems/test_base.py` and
  `tests/core/systems/test_system.py` pass, including a test that `System(until=5.0)` raises `TypeError`.
- [x] 3.4 Make `prepare(data=None)` convert and align data, resolve `bindings_` with the default roles, set start values
  and `start_time_`, read `_get_default_data` when `data` is `None`, and skip compiling when only data changed. Verify
  tests in `tests/core/systems/test_base.py` for the default roles, free names bound to an interaction parameter,
  member and space checks, and one compile across two preparations with new data.
- [x] 3.5 Make `simulate(horizon=None, data=None, observers=(), clock=None, checked=False, record_draws=False,
  replay=None)` run from the prepared state, read `_horizon` when no horizon is given, and reject start or compare
  variables in its data. Verify tests in `tests/core/systems/test_base.py` for the scenarios of the requirements
  "Simulating is a method of a prepared system" and "A simulation holds a default end time".
- [x] 3.6 Add the learning option: `'run'` simulates over the history, and `'nudging'` appends a private interaction of
  `_base.py` that adds `strength * (d - x)` to the rate or update law of each compared state, and both set
  `initial_state_` and `start_time_`. Verify tests in `tests/core/systems/test_base.py` for the Lorenz nudging scenario,
  an agent with adaptive weights under `'run'`, the default that learns nothing, and the error for a form of jumps.
- [x] 3.7 Update the docstrings and examples of `BaseSystem`, `System`, `simulate`, `prepare` and `run_problem`, with
  the settings, history and query described in plain words and examples from several fields. Verify the doctests of
  `skcomplex.core.systems` and `skcomplex.core.engine.runtime` pass and `pydoclint` reports nothing.
- [x] 3.8 Update every call site in `tests/core/components`, `tests/core/engine` and `tests/core/analysis` to `horizon`
  and start data. Verify `pytest tests/core/components tests/core/engine tests/core/analysis` passes in small groups.

## 4. Training data and translators

- [x] 4.1 Remove `data` from `GradientDescentSolver` in `src/skcomplex/core/engine/solvers/_gradient_descent.py`, and
  make the learning compiler in `src/skcomplex/core/engine/compile/_learning_compiler.py` read drive bindings over
  `sample` or `episode` and `step`, step weights from compare bindings of the loss and metrics, and inner step ends from
  the `step` coordinate. Verify `tests/core/engine/solvers/test_gradient_descent.py` and
  `tests/core/engine/compile/test_learning_compiler.py` pass, with the scenarios of "Datasets feed inner parameters at
  every step".
- [x] 4.2 Rename every test of `tests/core/engine/solvers/test_gradient_descent.py` and
  `tests/core/engine/compile/test_learning_compiler.py` whose name or docstring still says training interaction or
  gradient-step law, so each names `GradientDescentSolver`. Verify the scenarios of the `learning-dynamics` requirements
  this change rewrites, from "Losses and metrics are observables of the inner system" to "Tensors couple k members",
  pass with the tests named after them.
- [x] 4.3 Give `ElmanNetworkSystem` in `src/skcomplex/systems/computer_science/neural_networks/_elman.py` the hook
  `_get_default_data` that returns its temporal XOR stream. Verify
  `tests/systems/computer_science/neural_networks/test_elman.py` passes the temporal XOR scenario and a run on data
  the user gives.
- [x] 4.4 Make the module writer of `src/skcomplex/core/engine/translators/_module_writer.py` write `_horizon` from the
  start, stop and step of a Vensim or XMILE file instead of `until` and `dt` parameters. Verify
  `tests/core/engine/translators/test_module_writer.py`, created to mirror the module, and `test_system_dynamics.py` pass, and a translated module
  simulates to the end time of its file with no arguments.

## 5. Experiments

- [x] 5.1 Replace `until` and `dt` of `simulate_system` in `src/skcomplex/core/experiments/_utils.py` and of `_Task` in
  `_runs.py` with `horizon` and `data`, remove `_step_function` and `_schedule`, and give scenarios the key `data` in
  place of `schedule`. Verify `tests/core/experiments/test_utils.py` and `test_runs.py` pass.
- [x] 5.2 Give `sweep`, `ensemble`, `compare_scenarios`, `sensitivity`, `basin_stability`, `orbit_diagram` and
  `virtual_population` the keywords `horizon` and `data` in place of `until` and `dt`, with dotted state rows sent as
  start data. Verify their mirrored tests in `tests/core/experiments` pass, including one compile for a sweep of start
  values.
- [x] 5.3 Make `calibrate`, `calibrate_individuals`, `identifiability` and `posterior_coverage` convert their data with
  `as_dataset`, prepare each candidate with it, simulate at the data times, score the variables `bindings_` compares,
  and drop `dt`. Verify their mirrored tests pass, with the scenario of forcing and observations in one dataset.
- [x] 5.4 Make `identify` in `src/skcomplex/core/experiments/_identify.py` take `Data` or a list of it, read the spacing
  from `time`, drop `dt`, and reject uneven times for methods that need even ones. Replace `Run` and `Runs` in
  `types.py` with `Data`. Verify `tests/core/experiments/test_identify.py` passes the scenarios of "Identification
  reads the data of systems".
- [x] 5.5 Update the docstrings and examples of every experiment to `horizon` and data. Verify the doctests of
  `skcomplex.core.experiments` pass.

## 6. Ready-made systems by field

Each task applies a rewrite script kept in the scratchpad, not in the repository, that turns tuned `until` and `dt`
defaults into `_horizon = np.arange(n + 1) * dt` or `_horizon = until`, adds one docstring sentence that states the
default horizon, and rewrites `simulate(until=..., dt=...)`, `initial_state=` and `schedule=` call sites. Hand edits
finish what the script cannot. Each task covers the sources in `src/skcomplex/systems/<field>`, the mirrored tests in
`tests/systems/<field>` and the gallery examples in `docs/examples/<field>`, and verifies that
`pytest tests/systems/<field>` passes in small groups and that every system of the field matches the baseline of 1.2.

- [x] 6.1 Migrate `general`, the general recipes `DynamicalSystem`, `NetworkDynamicalSystem`, `ReactionDiffusionSystem`,
  `ReactionNetworkSystem` and `StockFlowSystem` first, since field systems subclass them. Verify as above.
- [x] 6.2 Migrate `biology`. Verify as above.
- [x] 6.3 Migrate `physics`. Verify as above.
- [x] 6.4 Migrate `economics` and `social`. Verify as above.
- [x] 6.5 Migrate `mathematics`, `chemistry`, `computer_science` and `engineering`. Verify as above.
- [x] 6.6 Check that no system of `src/skcomplex/systems` takes `until` or `dt` and that every ready-made system with a
  default run sets `_horizon` and states it in its docstring. Verify with a new check in
  `openspec/scripts/check_conventions.py` that `pdm checks conventions` runs without a finding.

## 7. User guide and README

The guide pages run ready-made systems of every field, so they follow group 6. Only existing pages change.

- [x] 7.1 Update `docs/overview/user_guide/simulate.md` and `core_components/systems.md` to the settings, history and
  query, with a short runnable example of each role of data: a forecast with forcing, start values, nudging toward
  observations, and training data over samples. Verify `pytest-markdown-docs` passes on both pages.
- [x] 7.2 Update `calibrate.md`, `run_experiments.md`, `observe.md`, `analyse.md`, `troubleshooting.md` and
  `glossary.md` to `horizon`, data and bindings, with the new errors in the troubleshooting page. Verify
  `pytest-markdown-docs` passes on them and the troubleshooting check of `check_conventions.py` finds nothing.
- [x] 7.3 Update every other guide page under `docs/overview/user_guide` that holds a call site, including
  `build_a_custom_system/learning_by_gradient_steps.md` and `build_a_custom_system/delays_events_drivers_and_noise.md`.
  Verify a search for `until=`, `dt=`, `initial_state=` and `schedule=` in simulate calls under `docs/overview` finds
  nothing and `pytest-markdown-docs` passes.
- [x] 7.4 Update `README.md` to `horizon` and data. Verify its Python blocks pass under `pytest-markdown-docs` and its
  prose has no semicolon.

## 8. Static checks

- [x] 8.1 Run `nox -s checks` (ruff, mypy, bandit, pip-audit, deptry, pydoclint, interrogate, import-linter) and
  `pdm checks conventions`, and fix every finding in code with no suppression. Verify both exit with 0.
- [x] 8.2 Search the changed prose, docstrings, comments and error messages for semicolons, dashes used as punctuation,
  and hard-coded counts of models. Verify the search finds none.

## 9. Integration

- [x] 9.1 Compare every catalog system with the baseline of 1.2: frame times equal and final states within the
  conformance tolerances. Verify the comparison reports no difference.
- [x] 9.2 Measure `python -X importtime -c "import skcomplex.core.systems"` before and after the xarray import and record
  the difference in the commit message. Verify the measurement is recorded.
- [x] 9.3 Run the full suite with `nox -s tests`, the documentation build with `nox -s docs`, and the gallery with
  `nox -s gallery`. Verify all three pass.

## Workflow follow-up

- Archive the change after the user's review, then verify the archived specs with `openspec validate --strict`.
