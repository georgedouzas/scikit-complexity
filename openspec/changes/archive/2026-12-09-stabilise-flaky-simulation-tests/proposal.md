## Why

Five tests failed in full runs of the suite on 2026-12-08, under `-n 6`, and passed when run alone:

- `tests/systems/physics/synchronization/test_adaptive.py::test_adaptive_kuramoto_splits_identical_oscillators_into_frequency_clusters`
- `tests/systems/physics/synchronization/test_pulses.py::test_mirollo_strogatz_oscillators_fire_in_unison`
- `tests/systems/physics/pattern_formation/test_conserved.py::test_nonreciprocal_cahn_hilliard_domains_travel_above_threshold`,
  at `alpha = 0.05`
- `tests/systems/physics/synchronization/test_swarmalators.py::test_swarmalators_form_static_states`
- `tests/systems/physics/active_matter/test_chemotaxis.py::test_keller_segel_collapses_above_the_chemotactic_threshold`

Each asserts the outcome of a stochastic or chaotic run, such as the number of frequency clusters or a perfect firing in
unison, and several build their system without a `random_state`. A failure that disappears on a rerun hides real
regressions and teaches contributors to ignore red runs. The flux modes test, which asserts a wall-clock limit, is
already covered by `speed-up-test-suite`.

## What Changes

- Find the cause of each failure: an unseeded draw, a tolerance at the edge of what the run reaches, or a dependence on
  the order or the process the test runs in.
- Seed every run whose outcome a test asserts, and set each tolerance from the spread of the outcome over many seeds,
  so a correct system passes on every seed the test uses.
- Add a convention check that a test simulating a stochastic system passes a `random_state`.

## Capabilities

### Modified Capabilities

- `test-suite`: tests of stochastic outcomes are seeded and pass on every run of the suite.

## Impact

The five test modules and `openspec/scripts/check_conventions.py`. Library code changes only if a cause lies in it, such
as a system that ignores its `random_state`.
