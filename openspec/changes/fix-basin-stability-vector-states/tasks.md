## 1. Indexed paths

- [x] 1.1 Add a private `_parse_index` to `src/skcomplex/core/experiments/_runs.py` that splits `path[i]` and
  `path[i, j]` into the base path and an index tuple, and verify with tests in `tests/core/experiments/test_runs.py`
  that `bob.x[1]`, `grid.u[2, 3]`, and `bob.x` parse, and that `bob.x[a]` raises `ValidationError`
- [x] 1.2 Resolve indexed paths in `_split_paths`, starting from the initial value of the base path and setting each
  named component, and raise `ValidationError` naming the path and the shape for an index out of range or on a
  scalar, and verify the per-component-ranges, one-component-given, and index-out-of-range scenarios with tests in
  `tests/core/experiments/test_basin_stability.py`
- [x] 1.3 Verify with a test in `tests/core/experiments/test_sweep.py` that a sweep over `{'bob.x[1]': [0.0, 1.0]}`
  starts its two runs from `[1.0, 0.0]` and `[1.0, 1.0]`

## 2. Components of vector states in basin stability

- [x] 2.1 Expand a range on a path whose entry is not a scalar into one range per component `path[i]` before
  `_get_rows` in `src/skcomplex/core/experiments/_basin_stability.py`, let indexed ranges override it, and read the
  integer kinds from the entry of the base path, and verify the two-components-off-the-diagonal scenario with a test
  on an element whose state `x` has shape `(2,)` and the rate law `x' = -x`
- [x] 2.2 Assemble the indexed columns into one array of shape `(n, *shape)` per base path in `_run_replicated` of
  `src/skcomplex/core/experiments/_replicate.py`, and raise a `ValidationError` naming the path and both shapes for
  values of the wrong shape, and verify the vectorised-runs-match-the-serial-runs scenario with a test (on the batched
  states instead, if `add-batched-runs` has removed `_replicate.py`)
- [x] 2.3 Verify the nodes-of-a-network-element scenario with a test of `TippingCascadeNetworkSystem` on
  `nx.path_graph(2)` in serial runs
- [x] 2.4 Verify that `test_double_well_basins_are_symmetric` and the other existing tests of
  `tests/core/experiments/test_basin_stability.py` pass unchanged, so scalar paths draw the same samples

## 3. Classifiers and labels

- [x] 3.1 Add a private `_check_picklable` to `_basin_stability.py` that runs for `executor='process'` and for a
  `ProcessPoolExecutor`, and raises `ExperimentError` naming the classifier by its `__qualname__`, module level, and
  `executor='thread'`, and verify the lambda-classifier-on-processes scenario with a test
- [x] 3.2 Add a regression test, marked `slow`, that runs `basin_stability(MagneticPendulumSystem, {'x': (-2, 2),
  'y': (-2, 2)}, cls, n=4, until=1, executor='process')` with a module-level `cls` and checks that the fractions sum
  to 1, pinning the fix of commit `ebfbc0990`
- [x] 3.3 Read the labels so they keep the type the classifier returned, and raise `ValidationError` for a label that
  is not hashable, and verify the tuple-labels scenario with a test

## 4. Documentation

- [x] 4.1 Update the docstring of `basin_stability` (the `bounds` argument names vector states and indexed paths, and
  `Raises` lists the new errors) and add a doctest with an indexed path, and verify the doctest runs
- [x] 4.2 Document vector states and indexed paths in the basin stability section of
  `docs/overview/user_guide/run_experiments.md`, and verify the page's Python blocks run under `pytest-markdown-docs`
- [ ] 4.3 Commit the work as a conventional `fix(experiments)` commit that references #121, and verify
  `nox -s changelog` lists it

## 5. Verification

- [ ] 5.1 Run `nox -s checks`, the tests of `tests/core/experiments`, and the strict docs build, and fix every finding
