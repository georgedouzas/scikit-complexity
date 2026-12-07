## 1. Regression tests

- [ ] 1.1 Add `test_stability_includes_neighbour_sums` to `tests/core/analysis/test_stability.py` for
  `TippingCascadeNetworkSystem(graph=None, c=[1.2, 0, 0, 0], d=0.17)` at `x = [1.199, -0.633, -0.967, -0.997]`,
  asserting the Jacobian equals `diag(1 - 3 x_i^2) + d A` of `networkx.path_graph(4)` and the eigenvalues match NumPy
  (largest about -0.175, `stable node`), and verify it fails before the fix (today -0.2021)
- [ ] 1.2 Add `test_stability_finds_fixed_points_of_a_network` asserting that `stability` without `points` returns
  points whose rates vanish within 1e-8, and verify it fails before the fix with the `TypeError`

## 2. Neighbour sums

- [ ] 2.1 Expand `problem.neighbourhoods` of kinds `sum`, `mean`, `count`, and `normalized-mean` per reader member in
  `_Expansion` of `src/skcomplex/core/analysis/_groups.py`, with weights and coefficients, and verify the tests of 1.1
  and 1.2 pass once `fix-stability-member-parameters` gives every node its control
- [ ] 2.2 Raise `AnalysisError` naming the reduction for the other kinds, hyperedge reductions, and searches that move
  with the state, and verify with a test of a rate law reading a neighbour maximum
- [ ] 2.3 Check every expanded rate in `_Dynamics._get_dynamics_of` for a leftover reduction placeholder and raise
  `AnalysisError`, and verify with the test of 2.2 that no wrong Jacobian is returned
- [ ] 2.4 Verify with a test that a consensus or epidemic network system with a neighbour mean gets the Jacobian of its
  closed form

## 3. Group states in points

- [ ] 3.1 Split a point key that names a group state with a sequence of member values into its component names in
  `stability`, raising `AnalysisError` on a wrong count, and verify both scenarios of the spec with tests
- [ ] 3.2 Document the two forms of a point in the `kind_params` docstring of `stability`, with a doctest on the tipping
  cascade, and verify the doctest runs

## 4. Docs and checks

- [ ] 4.1 Add the neighbour sums and the point forms to the stability section of
  `docs/overview/user_guide/analyse.md`, and verify the strict docs build passes
- [ ] 4.2 Commit as a conventional `fix(analysis)` commit referencing #134, and verify `nox -s changelog` lists it
- [ ] 4.3 Run `nox -s formatting`, `nox -s checks`, `nox -s docs`, and the tests of the touched modules, and fix every
  finding
