## Context

`tests/conftest.py` already defines the `slow`, `benchmark` and `network` markers and skips each unless requested. `noxfile.py` runs `--slow` in CI groups. About 29 test files read `perf_counter` or `time.time`, and some of them only assert a limit to show that a run does not hang.

## Decisions

- A hang guard becomes a pytest timeout on that test, not an assertion on elapsed time.
- The slow limit stays at 10 seconds. The default run took 41 minutes with `-n 4` on 2026-12-13, 8400 seconds of
  tests. Marking every test over 10 seconds and sampling the tests over every system still leaves about 3800 seconds,
  about 1000 of them in the user guide and the docstring examples, which cannot be marked. A ten-minute budget would
  need a limit near 3 seconds and would leave much of the behaviour to `--slow`, so the budget is the measured time of
  the default run with the 10-second limit instead.
- A test over every ready-made system runs one system of each subfield, the first by name, in the default run, and the
  rest with `--slow`. `tests/conftest.py` builds these parameters, so the catalog and the observables tests sample the
  same systems, and a system over 10 seconds in a test is marked in that test.
- A pacing test of a clock reads a fake clock, the `wall_clock` fixture, which only sleeping advances. It then checks
  exactly how long a run sleeps, whatever the load of the machine.
- A test whose limit only guarded against a run that never ends gets a `pytest-timeout` timeout. A test that exists to
  show speed becomes a `benchmark`, and a test that checks a result keeps the result and drops the limit.
- The convention check follows a clock reading through the names and the helpers of a test module, so a helper that
  returns an elapsed time counts as a reading.
