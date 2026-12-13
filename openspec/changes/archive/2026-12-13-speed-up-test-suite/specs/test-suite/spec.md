## ADDED Requirements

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
The default run, `pytest` without `--slow` or `--benchmarks`, SHALL finish within a time budget that the contributing
docs record, measured on an idle machine with the worker count the docs name.

#### Scenario: Budget recorded
- **WHEN** a contributor reads the contributing docs
- **THEN** they state the budget of the default run and the worker count it assumes, measured with every test over 10
  seconds marked `slow`

#### Scenario: Budget met
- **WHEN** the default run executes on an idle machine with the documented worker count
- **THEN** it finishes within the recorded budget
