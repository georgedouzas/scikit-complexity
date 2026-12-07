## 1. Random uniform hypergraph system

- [ ] 1.1 Add `HypergraphNodeElement`, a `NetworkNodeElement` with the state `hyperdegree`, to
  `src/skcomplex/systems/mathematics/networks/_hypergraphs.py`, exported from `skcomplex.systems.mathematics.networks`
  and its `__all__`, and verify its doctest
- [ ] 1.2 Add `RandomUniformHypergraphSystem` with `n_nodes`, `n_hyperedges`, `size`, and the run settings of every
  system, whose `_build_system` draws the hyperedges from `check_random_state(self.random_state)`, builds the
  `xgi.Hypergraph` over all nodes and its projection by `xgi.to_graph`, and returns a static `System` of
  `NetworkSpace(projection, hyperedges=hypergraph)` and the node element, and verify with tests in
  `tests/systems/mathematics/networks/test_hypergraphs.py` the hyperedges-of-one-size and reproducible-draw scenarios
- [ ] 1.3 Raise `ValidationError` naming `size` for `size < 2` or `size > n_nodes`, and naming `n_hyperedges` for a
  negative count, and verify the size-checked scenario with a test
- [ ] 1.4 Verify with tests on `n_nodes=20000`, `n_hyperedges=6666`, `size=3` the mean degree within 0.05 of 2, the
  local clustering within 0.02 of `1/(2h - 1)` for `h = 1, 2, 3`, the transitivity within 0.02 of `1/(1 + 2c)`, and
  the giant component within 0.02 of `1 - u` with `u = exp(-c (1 - u^2))`
- [ ] 1.5 Verify with a test that the hypergraph of a prepared system, passed as `hypergraph` to
  `HypergraphRandomWalkSystem`, prepares on the same nodes and hyperedges
- [ ] 1.6 Write the docstring of the system (the ensemble, the projection, where the hypergraph and the graph are
  read, the references) with a doctest of a small draw, and verify the doctest runs
- [ ] 1.7 Add the inventory entry `random_uniform_hypergraph` under `mathematics.networks` in
  `docs/overview/inventory.toml` with its sources, the primitives `hypergraphs`, `networks`, and
  `network-generators`, and status `implemented`, and verify the inventory check passes
- [ ] 1.8 Add the gallery example `docs/examples/mathematics/networks/plot_random_uniform_hypergraph.py` that plots
  the local clustering against the hyperedge degree with `1/(2h - 1)`, and the giant component of the projection
  against `c` with the branching prediction and against an Erdős-Rényi graph of the same mean degree, and verify the
  gallery check passes
- [ ] 1.9 Commit the system as a conventional `feat` commit that closes #129, and verify `nox -s changelog` lists it

## 2. Verification

- [ ] 2.1 Run `nox -s checks`, the tests of `tests/systems/mathematics/networks/test_hypergraphs.py`, and the strict
  docs build, and fix every finding
