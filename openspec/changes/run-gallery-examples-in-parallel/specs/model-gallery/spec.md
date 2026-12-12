## ADDED Requirements

### Requirement: Stale examples run in parallel worker processes
A documentation build SHALL run its stale examples in a pool of `SKCOMPLEX_GALLERY_JOBS` worker processes, half the
CPUs by default, each worker running examples one after the other, before the galleries are assembled, and SHALL produce the same pages
as a serial build. An example that fails in a worker SHALL run again in the build, which reports its error.

#### Scenario: Change to the core
- **WHEN** the core package changes and every example of a full build is stale
- **THEN** the examples run on the worker processes, and the build writes the same pages as one run with a single
  worker

#### Scenario: Failing example
- **WHEN** an example raises an error in its worker
- **THEN** the build runs it again and reports the error as a serial build does
