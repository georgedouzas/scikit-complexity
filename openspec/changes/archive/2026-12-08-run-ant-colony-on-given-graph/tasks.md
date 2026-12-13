# Tasks

## 1. Parallel edges in the search

- [x] 1.1 Make `ColonySearchInteraction._walk` in
  `src/skcomplex/systems/biology/collective_behaviour/_colony_optimization.py` track the segments it takes with loop
  erasure on both lists, remove `_get_index`, and verify with a test in
  `tests/systems/biology/collective_behaviour/test_colony_optimization.py` that a hand-built system on two parallel
  edges sends the pheromone to the shorter edge in either order of the edges
- [x] 1.2 Make `_disrupt` keep parallel edges with an `nx.MultiGraph`, and verify with a test that cutting one of two
  parallel edges leaves the other open
- [x] 1.3 Verify with a seeded regression test that `AntColonyOptimizationSystem(n_points=20, random_state=0)` keeps
  its trajectory

## 2. Given graph, source, and target

- [x] 2.1 Add `graph`, `source`, and `target` to `AntColonyOptimizationSystem`, build the segments from the edges of the
  graph in their documented order with relabelled nodes, and verify the shortest-path-on-a-small-graph and
  pheromone-per-edge scenarios with tests
- [x] 2.2 Add the checks of the invalid graph scenario to `_check`, and verify each case with a test
- [x] 2.3 Verify with a test that string node labels give the same run as integer labels
- [x] 2.4 Add tests of the two-bridge experiment of #130 (200 ants, weights `13.09` and `10.91`) and of lock-in, the
  share over 50 fixed seeds of runs that end on the longer edge with 2 ants against 200 ants
- [x] 2.5 Document `graph`, `source`, `target`, the edge order, and the parallel edges in the docstring of
  `AntColonyOptimizationSystem`, with a doctest of the two-bridge multigraph, and verify the doctest runs

## 3. Documentation

- [x] 3.1 Add a two-bridge section to `docs/examples/biology/collective_behaviour/plot_ant_colony_optimization.py`, the
  share of pheromone on the short edge over rounds and the share of seeds locked on the long edge against `ants`, and
  verify `nox -s gallery` runs it
- [x] 3.2 Add the source of the two-bridge experiment (Goss et al. 1989, Deneubourg et al. 1990) and keep the
  primitives of the `ant_colony_optimization` entry of `docs/overview/inventory.toml`, and verify the inventory check
  passes
- [x] 3.3 Commit the fix of parallel edges as a conventional `fix` commit and the given graph as a `feat` commit, both
  referencing #130, and verify `nox -s changelog` lists them

## 4. Verification

- [x] 4.1 Run `nox -s checks`, the tests of the touched modules, and the strict docs build, and fix every finding
