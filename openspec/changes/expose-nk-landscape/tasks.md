# Tasks

## 1. Landscape functions

- [x] 1.1 Move `_get_nk_tables` and `_get_nk_fitness` from `ClimberElement` to private static methods of
  `ClimbingInteraction` in `src/skcomplex/systems/biology/evolution/_finite_populations.py`, update
  `ClimbingInteraction` and `NKLandscapeSystem._build_system`, and verify with a seeded regression test that a run of
  `NKLandscapeSystem` keeps its trajectory
- [x] 1.2 Compute the landscape of all genomes vectorised in `NKLandscapeSystem.get_landscape`, and verify with a test
  that it equals the scalar fitness of every genome exactly for `n = 10` and `k = 2`

## 2. Public methods

- [x] 2.1 Add `NKLandscapeSystem.get_fitness(genome)` for integers and bit sequences, with the checks of the invalid
  genome scenario, and verify the same-landscape, integer-and-bits, and invalid scenarios with tests in
  `tests/systems/biology/evolution/test_finite_populations.py`
- [x] 2.2 Add `NKLandscapeSystem.get_landscape()` with the limit of 20 bits, and verify the ten-bit and too-long
  scenarios with tests
- [x] 2.3 Add `NKLandscapeSystem.get_local_maxima()`, and verify the single-peak, random-landscape, and
  climbers-end-on-maxima scenarios with tests
- [x] 2.4 Document the three methods, the genome encoding, and the limit in the docstring of `NKLandscapeSystem`, with a
  doctest of `len(NKLandscapeSystem(n_bits=6, k=0).get_local_maxima())`, and verify the doctest runs
- [x] 2.5 Add a section to `docs/examples/biology/evolution/plot_nk_landscape.py` that plots the count of local maxima
  against `k` with the reference `2^n / (n + 1)` at `k = n - 1`, and verify `nox -s gallery` runs it
- [ ] 2.6 Commit the work as a conventional `feat` commit that references #116, and verify `nox -s changelog` lists it

## 3. Verification

- [ ] 3.1 Run `nox -s checks`, the tests of the touched modules, and the strict docs build, and fix every finding
