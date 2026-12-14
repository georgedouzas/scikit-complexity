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
- **THEN** the slow tests run

### Requirement: Coverage only in the gate
A plain `pytest` run SHALL not measure coverage, and the `tests` session of nox SHALL measure branch coverage of `src`
and `tests`.

#### Scenario: Plain run
- **WHEN** a contributor runs `pytest tests/core/components/laws`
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
- **WHEN** a contributor runs `pytest tests/core/engine/compile/test_observables.py` without `--slow`
- **THEN** a representative subset runs in well under a minute, and the remaining tests are skipped as `slow`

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
