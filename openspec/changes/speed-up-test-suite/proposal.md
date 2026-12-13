## Why

The default test run is far too slow to use while working. Without `--slow`, the ecology and systems biology folders took almost two hours on 2026-12-01, and `tests/core/engine/compile/test_observables.py` alone takes about an hour. The `slow` marker exists (more than 10 seconds, run with `--slow`), but many tests over that limit carry no marker. Several correctness tests also assert wall-clock limits, such as `perf_counter() - start < 30`, and fail only when the machine is busy: the RK4 switch test, the Life real-time test and the flux modes limit.

## What Changes

- Measure every test's duration once on an idle machine and mark every test over 10 seconds `slow`, as the conftest already defines.
- Shrink the slowest tests where a smaller system checks the same behaviour, before marking them.
- Run one system of each subfield in the default run of the tests over every system, such as `test_observables.py`
  and the catalog, and the rest with `--slow`.
- Drop wall-clock limits from correctness tests. A test that exists to check speed moves under the existing `benchmark` marker, which runs only with `--benchmarks` on an idle machine.
- Add a convention check that fails when a test without `slow` or `benchmark` asserts on `perf_counter` or `time.time`.
- Set a budget for the default run and record it in the contributing docs.

## Capabilities

### Modified Capabilities

- `test-suite`: the default run stays fast and free of timing flakes. Correctness tests assert no wall-clock limit, speed checks run only as benchmarks, a convention check rejects unmarked timing assertions, long modules keep a fast default part, and the default run meets a recorded budget.

## Impact

Tests, `tests/conftest.py`, `noxfile.py`, `openspec/scripts/check_conventions.py` and the contributing docs. No library code changes.
