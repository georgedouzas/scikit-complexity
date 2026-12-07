## Context

`tests/conftest.py` already defines the `slow`, `benchmark` and `network` markers and skips each unless requested. `noxfile.py` runs `--slow` in CI groups. About 29 test files read `perf_counter` or `time.time`, and some of them only assert a limit to show that a run does not hang.

## Decisions

- A hang guard becomes a pytest timeout on that test, not an assertion on elapsed time.
- The budget of the default run is to be fixed when the durations are known. A first target is under ten minutes with `-n 3`.
