## ADDED Requirements

### Requirement: The test groups are the core and the documents
`TEST_GROUPS` of the noxfile SHALL hold the groups `core` and `documents` alone. The `tests` session SHALL run both,
and the `suite` session SHALL run one of them. No group SHALL run a gallery script or a ready-made system.

#### Scenario: Listing the groups
- **WHEN** a contributor lists the `suite` sessions of nox
- **THEN** they are the sessions of the groups `core` and `documents`, and no session names `catalog`, `catalog-runs`,
  or a `systems-<field>` group

### Requirement: The gallery runs per field without building the site
The nox session `gallery-run` SHALL take one field as its parameter, install the `gallery` group, put `docs/examples`
on `sys.path`, and run every gallery script of that field with its checks, without building the documentation site.
It SHALL fail when a script raises or a check fails, and SHALL name the script.

#### Scenario: One field
- **WHEN** a contributor runs `nox -s "gallery-run(field='biology')"`
- **THEN** every script under `docs/examples/biology` runs with its checks, and no page of the site is written

#### Scenario: A failing script
- **WHEN** a script of the field raises an error or fails an `assert` statement
- **THEN** the session fails and names the script

## MODIFIED Requirements

### Requirement: Slow tests run on request
A test that takes more than 10 seconds on an idle machine SHALL carry the `slow` marker. A plain `pytest` run SHALL
skip slow tests, and `pytest --slow` SHALL run them. The `tests` session of nox SHALL run them.

#### Scenario: Default run
- **WHEN** a contributor runs `pytest` with no options
- **THEN** every test marked `slow` is reported as skipped with the reason that names `--slow`

#### Scenario: Gate run
- **WHEN** the `tests` session of nox runs
- **THEN** the slow tests, the docstring examples, and the documentation blocks run

### Requirement: Coverage only in the gate
A plain `pytest` run SHALL not measure coverage, and the `tests` session of nox SHALL measure branch coverage of `src`
and `tests`.

#### Scenario: Plain run
- **WHEN** a contributor runs `pytest tests/components/laws`
- **THEN** the run reports no coverage and writes no coverage file

#### Scenario: Gate coverage
- **WHEN** the `tests` session of nox runs
- **THEN** it reports branch coverage and writes the combined coverage report

### Requirement: Long test modules keep a fast default part
A test module whose tests together exceed the slow limit SHALL keep a representative fast part in the default run and
mark the rest `slow`, so the behaviour it covers is still checked by a plain `pytest` run.

#### Scenario: Observables tests
- **WHEN** a contributor runs `pytest tests/engine/compile/test_observables.py` without `--slow`
- **THEN** a representative subset runs in well under a minute, and the remaining tests are skipped as `slow`

### Requirement: Tests of an extra run with that extra
A test, docstring example, or documentation block that needs an extra SHALL be marked with it. A run without the extra
SHALL skip it with a reason that names the extra, and a run with `--extra <name>` SHALL keep only the tests marked with
that extra. The docstring examples SHALL take their extras from the tags of the object they exercise.

#### Scenario: Core run
- **WHEN** a contributor runs `pytest tests/engine/solvers` in the core install
- **THEN** the tests of `LammpsSolver` are skipped with the reason `needs the extra 'physics-particles'`, and the tests
  of `RungeKuttaSolver` and `MesaSolver` run

#### Scenario: Run of one extra
- **WHEN** a contributor runs `pytest --extra physics-quantum tests src/skcomplex` with the `physics-quantum` extra
  installed
- **THEN** only the tests marked `physics-quantum` run, the tests of the operator compiler and the doctests of its
  modules among them

#### Scenario: System test of an extra
- **WHEN** a docstring example builds a system whose tags name an extra and runs in the core install
- **THEN** it is skipped with the reason that names the extra

### Requirement: The test sessions split by install
The `tests` session of nox SHALL install the core alone with the `references` group and run every test that needs no
extra, slow tests, docstring examples, and documentation blocks included, with coverage. The `extras`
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

### Requirement: A fast tier checks a change
The `fast` session of nox SHALL run the formatter check, the linter, and the type checker, then every test under
`tests` without the `slow` marker, with no docstring examples, documentation blocks, or coverage, in an
environment of the core install with the test and check tools alone. `pdm tests` SHALL run it on
the latest declared Python version alone.

#### Scenario: Local check of a change
- **WHEN** a contributor runs `pdm tests`
- **THEN** the formatter check, the linter, the type checker, and the unit tests of the core run on one Python version

#### Scenario: Environment of the fast tier
- **WHEN** a contributor lists the distributions installed in the environment of `nox -s fast`
- **THEN** it holds the core libraries, the test tools, and the check tools, and no library of an extra or of the
  `references` group

### Requirement: Unit tests of the core stay under the fast limit
Every test under `tests` that takes more than 0.2 seconds on an idle machine with 8 CPUs SHALL carry the `slow`
marker or be made faster.

#### Scenario: A slow unit test
- **WHEN** a test under `tests` without the `slow` marker takes more than 0.2 seconds on an idle machine
- **THEN** the measurement of the fast tier lists it, and it is marked `slow` or made faster

### Requirement: A plain pytest run is the fast tier
A plain `pytest` run SHALL run the tests under `tests` alone. The docstring examples and the documentation blocks
SHALL run when their paths are named, and the `tests` session of nox, which
`pdm tests-full` runs on every declared Python version, SHALL run all of them.

#### Scenario: Default run
- **WHEN** a contributor runs `pytest` with no options
- **THEN** only the tests under `tests` run

#### Scenario: Named paths
- **WHEN** a contributor runs `pytest src/skcomplex/engine`
- **THEN** the docstring examples of the engine run

### Requirement: A nightly run covers every core test
Continuous integration SHALL run every group of the `tests` session on every declared Python version every night on
the `development` branch, each group in a job of its own, and the `gallery-run` session in one job per field.

#### Scenario: Nightly run
- **WHEN** the nightly schedule fires
- **THEN** every group of the `tests` session runs on `development` on every declared Python version in a job of its
  own, its slow tests included, and every field of the gallery runs in a job of its own
