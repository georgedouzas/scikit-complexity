## ADDED Requirements

### Requirement: A fast tier checks a change
The `fast` session of nox SHALL run the formatter check, the linter, and the type checker, then every test under
`tests/core` without the `slow` marker, with no docstring examples, documentation blocks, or coverage, in an
environment of the core install with the test and check tools alone. `pdm tests` SHALL run it on
the latest declared Python version alone.

#### Scenario: Local check of a change
- **WHEN** a contributor runs `pdm tests`
- **THEN** the formatter check, the linter, the type checker, and the unit tests of the core run on one Python version

#### Scenario: Environment of the fast tier
- **WHEN** a contributor lists the distributions installed in the environment of `nox -s fast`
- **THEN** it holds the core libraries, the test tools, and the check tools, and no library of an extra or of the
  `references` group

### Requirement: The fast tier answers within a minute
`pdm tests` SHALL finish within 60 seconds on a machine with 8 CPUs in everyday use, at a load average up to 10, once
its environment and caches exist. The contributing docs SHALL record that budget and the measured time with its date
and load.

#### Scenario: Repeat run
- **WHEN** a contributor runs `pdm tests` a second time on a machine with 8 CPUs at a load average up to 10
- **THEN** the run installs nothing and finishes within 60 seconds

### Requirement: Unit tests of the core stay under the fast limit
Every test under `tests/core` that takes more than 0.2 seconds on an idle machine with 8 CPUs SHALL carry the `slow`
marker or be made faster.

#### Scenario: A slow unit test
- **WHEN** a test under `tests/core` without the `slow` marker takes more than 0.2 seconds on an idle machine
- **THEN** the measurement of the fast tier lists it, and it is marked `slow` or made faster

### Requirement: A plain pytest run is the fast tier
A plain `pytest` run SHALL run the tests under `tests/core` alone. The docstring examples, the documentation blocks,
and the tests under `tests/systems` SHALL run when their paths are named, and the `tests` session of nox, which
`pdm tests-full` runs on every declared Python version, SHALL run all of them.

#### Scenario: Default run
- **WHEN** a contributor runs `pytest` with no options
- **THEN** only the tests under `tests/core` run

#### Scenario: Named paths
- **WHEN** a contributor runs `pytest src/skcomplex/core/engine tests/systems/physics`
- **THEN** the docstring examples of the engine and the tests of the physics systems run

### Requirement: Reference libraries are installed only for the full suite
A library that a test reads only to compare a result against SHALL sit in the `references` dependency group, not in the
`tests` group. A test that reads one SHALL carry the `slow` marker and SHALL be skipped with a reason that names the
library when it is not installed. The `tests` session of nox SHALL install the `references` group.

#### Scenario: Fast environment
- **WHEN** the fast tier runs without QuantEcon, TopoNetX, or mfapy installed
- **THEN** no test fails to collect, and the tests that read them are not run

#### Scenario: Full suite
- **WHEN** the `tests` session of nox runs
- **THEN** QuantEcon, TopoNetX, and mfapy are installed, and the tests that read them run

### Requirement: A nightly run covers every core test
Continuous integration SHALL run the `tests` session on every declared Python version every night on the `development`
branch.

#### Scenario: Nightly run
- **WHEN** the nightly schedule fires
- **THEN** the `tests` session runs on `development` on every declared Python version, its slow tests included

## MODIFIED Requirements

### Requirement: Slow tests run on request
A test that takes more than 10 seconds on an idle machine SHALL carry the `slow` marker. A plain `pytest` run SHALL
skip slow tests, and `pytest --slow` SHALL run them. The `tests` session of nox SHALL run them.

#### Scenario: Default run
- **WHEN** a contributor runs `pytest` with no options
- **THEN** every test marked `slow` is reported as skipped with the reason that names `--slow`

#### Scenario: Gate run
- **WHEN** the `tests` session of nox runs
- **THEN** the slow tests, the docstring examples, the documentation blocks, and the system tests run

### Requirement: The default run meets a recorded budget
The full run without `--slow`, `pytest tests src/skcomplex README.md docs/overview/user_guide` in the core install,
SHALL finish within a time budget that the contributing docs record, measured on an idle machine with the worker count
the docs name. The budget SHALL be set from a measurement of the share of the run time that the core takes, and the
docs SHALL record that measurement with its date.

#### Scenario: Budget recorded
- **WHEN** a contributor reads the contributing docs
- **THEN** they state the budget of the full run in the core install, the worker count it assumes, and the measured
  core and extra shares it was set from, measured with every test over 10 seconds marked `slow`

#### Scenario: Budget met
- **WHEN** the full run executes in the core install on an idle machine with the documented worker count
- **THEN** it finishes within the recorded budget

### Requirement: Tests of an extra run with that extra
A test, docstring example, or documentation block that needs an extra SHALL be marked with it. A run without the extra
SHALL skip it with a reason that names the extra, and a run with `--extra <name>` SHALL keep only the tests marked with
that extra. The tests over every ready-made system and the docstring examples SHALL take their extras from the tags of
the object they exercise.

#### Scenario: Core run
- **WHEN** a contributor runs `pytest tests/core/engine/solvers` in the core install
- **THEN** the tests of `LammpsSolver` are skipped with the reason `needs the extra 'physics-particles'`, and the tests
  of `RungeKuttaSolver` and `MesaSolver` run

#### Scenario: Run of one extra
- **WHEN** a contributor runs `pytest --extra physics-quantum tests src/skcomplex` with the `physics-quantum` extra
  installed
- **THEN** only the tests marked `physics-quantum` run, the tests of the quantum systems and the doctests of their
  modules among them

#### Scenario: System test of an extra
- **WHEN** a test over every system runs in the core install
- **THEN** every system that declares an extra is skipped with the reason that names it

### Requirement: The test sessions split by install
The `tests` session of nox SHALL install the core alone with the `references` group and run every test that needs no
extra, slow tests, docstring examples, documentation blocks, and system tests included, with coverage. The `extras`
session SHALL take one extra, install it, and run the tests marked with it, slow tests included. Continuous
integration SHALL run the fast tier on every declared Python version and the tests of every extra in a job of its own
on every push.

#### Scenario: Core session
- **WHEN** a contributor runs `nox -s tests`
- **THEN** no library of an extra is installed in its environment, and the tests that need one are reported as skipped

#### Scenario: Session of one extra
- **WHEN** a contributor runs `nox -s "extras(extra='physics-quantum')"`
- **THEN** its environment holds QuTiP and no other library of an extra, and the tests marked `physics-quantum` run

#### Scenario: CI jobs
- **WHEN** a contributor pushes a branch
- **THEN** the CI run holds the fast tier on every declared Python version and one job per extra, and a failure in
  any of them fails the run
