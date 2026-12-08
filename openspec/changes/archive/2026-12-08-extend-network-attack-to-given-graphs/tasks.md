## 1. Given graphs

- [x] 1.1 Add `graph: nx.Graph | npt.ArrayLike | None = None` to `NetworkAttackSystem` in
  `src/skcomplex/systems/mathematics/networks/_ensembles.py`, copied or read with `nx.from_numpy_array` in
  `_build_system`, with the Barabási-Albert graph for `None`, and verify with tests in
  `tests/systems/mathematics/networks/test_ensembles.py` the scenarios Erdős-Rényi graph and Adjacency matrix
- [x] 1.2 Raise `ValidationError` naming `graph` for a directed graph or a matrix that is not square and symmetric, and
  verify the Directed graph rejected scenario with a test

## 2. Removal option

- [x] 2.1 Replace the flag `targeted` of `AttackInteraction` with `strategy='random' | 'targeted'`, add
  `removal='gradual' | 'once'` and the declared parameter `keep: Annotated[npt.ArrayLike, PerMember('target'),
  RealSet.closed(0, 1)] = 1.0`, whose removal law under `'once'` is `1 - keep` in the first step only, and verify with
  a unit test the Kept probabilities per node scenario
- [x] 2.2 Replace `rate` of `NetworkAttackSystem` with `removal: str = 'gradual'` and
  `removal_params: Mapping[str, object] | None = None`, with the module constant
  `REMOVALS = {'gradual': {'rate': 0.01}, 'once': {}}`, check the removal and the keys of `removal_params` in `_check`,
  and verify the scenarios Unknown removal, Setting of another removal, Missing kept probability, and Rate of a
  targeted attack with tests
- [x] 2.3 Move the callers that pass `rate=`, the random-failure test of `test_ensembles.py` and
  `docs/examples/mathematics/networks/plot_network_attack.py`, to `removal_params={'rate': ...}`, and verify the
  Default removal unchanged scenario: the existing tests of `NetworkAttackSystem` pass with the same values
- [x] 2.4 Under `removal='once'`, turn `keep` into per-node probabilities from the initial degrees in `_build_system`,
  passed to `AttackInteraction(keep=...)`, and verify with tests the scenarios Random site removal,
  Degree-dependent immunisation, and Reproducible removal
- [x] 2.5 Rank by degree with random tie-breaking under `strategy='targeted'` with a float `keep`, reject a dict or a
  callable there, and verify the scenarios Targeted fraction and Targeted with degree-dependent keep rejected
- [x] 2.6 Check every kept probability in `[0, 1]` and every degree of the graph present in a dict `keep`, with a
  `ValidationError` naming `keep` and the degree, and verify the Probabilities by degree scenario with a test
- [x] 2.7 Add a test of the Site percolation threshold scenario on `nx.gnp_random_graph(2000, 0.002, seed=1)`, and
  verify it passes
- [x] 2.8 Update the docstrings of `NetworkAttackSystem` and `AttackInteraction` (the arguments `graph`, `removal`,
  `removal_params`, `strategy`, and `keep`, their errors, and a doctest of
  `removal='once', removal_params={'keep': 0.4}` on a given graph), and verify the doctests run

## 3. Documentation

- [x] 3.1 Add a site-percolation section to `docs/examples/mathematics/networks/plot_network_attack.py` that plots the
  giant component of the kept graph of an Erdős-Rényi graph against `b` with the threshold `<k>/<k(k-1)>`, and verify
  the gallery check passes
- [x] 3.2 Update the inventory entry `network_attack` in `docs/overview/inventory.toml` if its primitives change, and
  verify the inventory check passes
- [x] 3.3 Commit the change as a conventional `feat` commit that references #128, with a `BREAKING CHANGE` footer that
  names `rate` of `NetworkAttackSystem` moved into `removal_params` and `targeted` of `AttackInteraction` replaced by
  `strategy`, and verify `nox -s changelog` lists it

## 4. Verification

- [x] 4.1 Run `nox -s checks`, `pytest tests/systems/mathematics/networks/test_ensembles.py`, and the strict docs
  build, and fix every finding
