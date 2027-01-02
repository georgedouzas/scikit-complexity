# test-suite Specification

## Purpose
Keeps the default test run fast, while the gate still runs every test with branch coverage.

## Requirements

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

### Requirement: No test runs for minutes
No single test SHALL take more than 60 seconds on an idle machine.

#### Scenario: Slowest test
- **WHEN** the full suite runs with `--slow --durations=5` on an idle machine
- **THEN** every reported duration is below 60 seconds

### Requirement: Tests of stochastic outcomes are seeded
A test that asserts the outcome of a stochastic run SHALL fix the seed of that run, and SHALL pass on every run of the
suite, in any order and under any number of workers.

#### Scenario: A full run under workers
- **WHEN** the suite runs with `-n 6` ten times in a row
- **THEN** none of the stochastic tests fails

#### Scenario: An unseeded stochastic test
- **WHEN** a test simulates a stochastic system without a `random_state`
- **THEN** the convention check names the test and the line

### Requirement: Tests build plain grids with one helper
A test that runs a system to an end time at a fixed step SHALL build that grid with the shared helper of the test
suite, so the number of frames and the last time are computed in one place.

#### Scenario: A run to an end time
- **WHEN** a test runs a system to the time 30 at the step 0.1
- **THEN** it passes the grid that the helper builds from 30 and 0.1, which ends at 30

### Requirement: Correctness tests assert no wall-clock limit
A test that checks correctness SHALL NOT assert on elapsed wall-clock time, so its result does not depend on how busy
the machine is. A test that only guards against a hang SHALL use a per-test timeout instead of an assertion on elapsed
time.

#### Scenario: A busy machine
- **WHEN** the default run executes the RK4 switch test, the Life real-time test, or the flux modes test while the
  machine is under load
- **THEN** each test passes or fails on its results alone, and none fails because a step took longer than a limit

#### Scenario: A hang guard
- **WHEN** a test exists to show that a run does not hang
- **THEN** it carries a pytest timeout, and its body asserts nothing about `perf_counter` or `time.time`

### Requirement: Speed checks run only as benchmarks
A test that exists to check speed SHALL carry the `benchmark` marker, and SHALL run only when `--benchmarks` is given.

#### Scenario: Default run skips speed checks
- **WHEN** a contributor runs `pytest` without `--benchmarks`
- **THEN** every test marked `benchmark` is reported as skipped

#### Scenario: Benchmark run
- **WHEN** a contributor runs `pytest --benchmarks` on an idle machine
- **THEN** the speed checks run and assert their limits

### Requirement: The convention check rejects unmarked timing assertions
The convention check SHALL fail when a test that carries neither the `slow` nor the `benchmark` marker asserts on a
value read from `perf_counter` or `time.time`, and SHALL name the file and the test.

#### Scenario: A timing assertion in a default test
- **WHEN** an unmarked test asserts `perf_counter() - start < 30`
- **THEN** `openspec/scripts/check_conventions.py` fails and names the file and the test

#### Scenario: A timing assertion in a benchmark
- **WHEN** a test marked `benchmark` asserts on elapsed time
- **THEN** the convention check passes

### Requirement: Long test modules keep a fast default part
A test module whose tests together exceed the slow limit SHALL keep a representative fast part in the default run and
mark the rest `slow`, so the behaviour it covers is still checked by a plain `pytest` run.

#### Scenario: Observables tests
- **WHEN** a contributor runs `pytest tests/engine/compile/test_observables.py` without `--slow`
- **THEN** a representative subset runs in well under a minute, and the remaining tests are skipped as `slow`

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

### Requirement: The fast tier answers within a minute
`pdm tests` SHALL finish within 60 seconds on a machine with 8 CPUs in everyday use, at a load average up to 10, once
its environment and caches exist. The contributing docs SHALL record that budget and the measured time with its date
and load.

#### Scenario: Repeat run
- **WHEN** a contributor runs `pdm tests` a second time on a machine with 8 CPUs at a load average up to 10
- **THEN** the run installs nothing and finishes within 60 seconds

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
Continuous integration SHALL run every group of the `tests` session on every declared Python version every night on
the `development` branch, each group in a job of its own, and the `gallery-run` session in one job per field.

#### Scenario: Nightly run
- **WHEN** the nightly schedule fires
- **THEN** every group of the `tests` session runs on `development` on every declared Python version in a job of its
  own, its slow tests included, and every field of the gallery runs in a job of its own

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
