## Why

Two slow tests have failed since earlier refactors, and both point at library gaps rather than at the tests.

- `posterior_coverage(..., executor='process')` fails because every `CalibrationResult` holds its prepared system,
  and a prepared system does not pickle: the compiled problem holds generated functions. The spec says that every
  system built from valid observables pickles, which holds only before it is prepared.
- Calibration data cannot name a report of agent-based rules, such as `pricing.deviation` of Brock-Hommes, even
  though the trajectory records it and calibration compares through the trajectory. Only states, parameters, and
  observables are bindable.

## What Changes

- Every calibration of `posterior_coverage` holds its fitted system unprepared, as a clone with the fitted parameters,
  so the calibrations run on processes. The spec states that systems pickle before they are prepared. The library
  defines no pickling or copying hooks, as its conventions forbid magic methods.
- The reports that interactions and agents declare in `_reports` are bindable variables of kind observable, so data
  over time named after one compares with it.
- The stale assertions of three slow tests are fixed: the seeded-run test compares against an unseeded run and states
  the horizon of its Poisson runs, the nematic test reads the activity from the constants of the gel, and the orbit
  test expects period 0 for chaotic orbits, as the library defines since aperiodic orbits got period 0.
- A root `conftest.py` imports the package in the main thread of every pytest run, so a parallel run of the doctests
  no longer loses a worker when the controller rebuilds a warning of the package and Sage refuses to import in its
  background thread.
- The source loader writes the file of generated code to every directory it is given, even when an earlier load
  already imported the same code, so a backend with its own cache directory always finds its kernels there.
- A Rerun observer that saves its recording with a blueprint closes the stream Rerun writes the blueprint through, so a
  process that runs many examples, as the docs build does, no longer runs out of threads.

## Capabilities

### New Capabilities

### Modified Capabilities

- `system-modeling`: systems pickle before they are prepared, and cross processes unprepared.
- `experiments`: the calibrations of posterior coverage hold their fitted systems unprepared.
- `system-data`: reports of agent-based rules are observables that data compare with.

## Impact

`src/skcomplex/core/systems/_base.py`, `src/skcomplex/core/experiments/_coverage.py`, `src/skcomplex/core/engine/problems/_source_loader.py`, `src/skcomplex/core/engine/viz/_rerun.py`, `conftest.py`, the tests of systems, calibration, coverage, the orbit diagram, the catalog,
and nematics. Coverage runs on process pools now work.
