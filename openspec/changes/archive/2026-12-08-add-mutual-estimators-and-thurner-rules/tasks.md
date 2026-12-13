## 1. Mutual information estimators

- [x] 1.1 Add `method` and `n_neighbors` to `'mutual'` in `KINDS` of `src/skcomplex/core/analysis/_information.py`,
  checked against `JOINT_METHODS`, and send `'gaussian'` and `'knn'` in `_compute_pair` to `_total` of the two columns
  over `log(base)`, with `inf` on the diagonal, and verify with tests in `tests/core/analysis/test_information.py` that
  20,000 samples of two Gaussians with correlation 0.6 give 0.322 bits within 0.01 off the diagonal by both methods
- [x] 1.2 Add tests that the default method keeps the plug-in values of the existing tests and that
  `method='binning'` raises `AnalysisError` naming the three methods, and verify they pass
- [x] 1.3 Document `method` for `'mutual'` in the docstring of `information`, with a doctest of the Gaussian method on
  correlated samples, and add the estimators of the mutual information to the information section of
  `docs/overview/user_guide/analyse.md`, and verify the doctest runs and the page builds

## 2. Restart of the sample-space-reducing process

- [x] 2.1 Add `restart`, `'top'` (default) or `'random'` in the module constant `RESTARTS`, to
  `ReducingJumpInteraction` and `SampleSpaceReducingSystem` in
  `src/skcomplex/systems/mathematics/stochastic_processes/_reducing.py`, raising a named error for other values, and
  verify with tests in `tests/systems/mathematics/stochastic_processes/test_reducing.py` the two restart scenarios of
  the spec with 200 balls on 10 states for 2000 steps
- [x] 2.2 State in both docstrings that the default restart visits the top state as often as state 1, cite Thurner et
  al. 2018 for `'random'`, and verify the doctests run
- [x] 2.3 Add the random restart to `docs/examples/mathematics/stochastic_processes/plot_sample_space_reducing.py`,
  plotting the visits of both restarts against `1/i`, and verify the gallery check passes

## 3. Ageing walks

- [x] 3.1 Check whether Hanel, Thurner, and Gell-Mann 2014 state the rule `p / (1 + k)^nu`, then rewrite the docstrings
  of `AgeingStepInteraction` and `AgeingRandomWalkSystem` in
  `src/skcomplex/systems/mathematics/stochastic_processes/_walks.py` to state the rule as distinct from Thurner's walk,
  drop Thurner et al. 2018 and keep the 2014 paper only if it states the rule, and verify the doctests run
- [x] 3.2 Add a test in `tests/systems/mathematics/stochastic_processes/test_walks.py` that 2000 walkers with `p = 0.5`
  and `nu = 1` have a mean number of up steps within 5 percent of `sqrt(1000)` after 1000 steps, and verify it passes
- [x] 3.3 Add `PersistentAgeingWalkerElement`, `PersistentAgeingStepInteraction`, and `PersistentAgeingWalkSystem` with
  `n_walkers`, `beta`, and `random_state` to `_walks.py`, exported from the subfield, and verify their doctests
- [x] 3.4 Add tests that walkers with `beta = 0.5` share their decision times and make within 2 of 200 decisions in
  10,000 steps, and that `beta = 0` makes a simple random walk with a mean squared displacement within 5 percent of
  `t`, and verify they pass
- [x] 3.5 Change the sources of `ageing_random_walk` in `docs/overview/inventory.toml` to the one found in 3.1, add the
  entry `persistent_ageing_walk` under `mathematics.stochastic_processes` with source `Th 6.4.3.1`, its primitives, and
  status `implemented`, and verify the inventory check passes
- [x] 3.6 Add `docs/examples/mathematics/stochastic_processes/plot_persistent_ageing_walk.py`, plotting the decisions
  against `t^(1 - beta) / (1 - beta)` for several `beta`, point `plot_ageing_random_walk.py` to it, and verify the
  gallery check passes

## 4. Commit and verification

- [x] 4.1 Commit as conventional `feat` and `docs` commits that close #120, and verify `nox -s changelog` lists them
- [x] 4.2 Run `nox -s checks`, the tests of the touched modules, the gallery examples, and the strict docs build, and
  fix every finding
