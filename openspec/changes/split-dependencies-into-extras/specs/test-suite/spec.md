## MODIFIED Requirements

### Requirement: The default run meets a recorded budget
The default run, `pytest` without `--slow` or `--benchmarks` in the core install, SHALL finish within a time budget
that the contributing docs record, measured on an idle machine with the worker count the docs name. The budget SHALL be
set from a measurement of the share of the run time that the core takes, and the docs SHALL record that measurement
with its date.

#### Scenario: Budget recorded
- **WHEN** a contributor reads the contributing docs
- **THEN** they state the budget of the default run in the core install, the worker count it assumes, and the measured
  core and extra shares it was set from, measured with every test over 10 seconds marked `slow`

#### Scenario: Budget met
- **WHEN** the default run executes in the core install on an idle machine with the documented worker count
- **THEN** it finishes within the recorded budget

## ADDED Requirements

### Requirement: Tests of an extra run with that extra
A test, docstring example, or documentation block that needs an extra SHALL be marked with it. A run without the extra
SHALL skip it with a reason that names the extra, and a run with `--extra <name>` SHALL keep only the tests marked with
that extra. The tests over every ready-made system and the docstring examples SHALL take their extras from the tags of
the object they exercise.

#### Scenario: Core run
- **WHEN** a contributor runs `pytest tests/core/engine/solvers` in the core install
- **THEN** the tests of `LammpsSolver` are skipped with the reason `needs the extra 'particles'`, and the tests of
  `RungeKuttaSolver` and `MesaSolver` run

#### Scenario: Run of one extra
- **WHEN** a contributor runs `pytest --extra quantum` with the `quantum` extra installed
- **THEN** only the tests marked `quantum` run, the doctests of the operator compiler and the quantum systems among
  them

#### Scenario: System test of an extra
- **WHEN** a test over every system runs in the core install
- **THEN** every system that declares an extra is skipped with the reason that names it

### Requirement: The test sessions split by install
The `tests` session of nox SHALL install the core alone and run every test that needs no extra, slow tests included,
with coverage. The `extras` session SHALL take one extra, install it, and run the tests marked with it, slow tests
included. Continuous integration SHALL run the core tests on every declared Python version and the tests of every
extra in a job of its own.

#### Scenario: Core session
- **WHEN** a contributor runs `nox -s tests`
- **THEN** no library of an extra is installed in its environment, and the tests that need one are reported as skipped

#### Scenario: Session of one extra
- **WHEN** a contributor runs `nox -s "extras(extra='quantum')"`
- **THEN** its environment holds QuTiP and no other library of an extra, and the tests marked `quantum` run

#### Scenario: CI jobs
- **WHEN** a contributor pushes a branch
- **THEN** the CI run holds one job per extra, and a failure in one of them fails the run
