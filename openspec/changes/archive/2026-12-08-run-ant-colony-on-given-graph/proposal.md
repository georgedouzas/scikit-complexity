# Proposal

## Why

Issue #130: `AntColonyOptimizationSystem` runs ant colony optimisation on a network that it builds itself, a Delaunay
network of `n_points` random points, between nodes it chooses. There is no way to run the same algorithm on a given
graph between given nodes. That is what is needed to study the algorithm itself on small networks whose answer is
known, such as the two-bridge experiment, the mean-field fixed points of the pheromone shares and their stability,
and lock-in on the longer route for small colonies under changes of the evaporation `rho` and the number of ants, or
to apply it to a road or transport network and compare it with Dijkstra's algorithm.

What the code offers today (checked on the `development` branch after `simplify-user-specs`):

- The signature is `AntColonyOptimizationSystem(*, n_points=40, ants=20, steps=80, alpha=0.8, beta=1.0, rho=0.5,
  Q=1.0, cut=None, label='system', random_state=None, until=100, ...)` in
  `src/skcomplex/systems/biology/collective_behaviour/_colony_optimization.py`. The seed is now `random_state`, not
  `seed` as the issue's 0.9.0 snippet shows. `AntColonyOptimizationSystem(graph=G, source='A', target='B', ants=200)`
  raises `TypeError`, as the issue reports.
- The underlying `ColonySearchInteraction(segments, edges, lengths, start, target, ...)` already takes a list of
  edges, their lengths, and integer start and target vertices, so a hand-built `System` can run it on a given simple
  graph. The pheromone `roads.tau` of every segment is recorded at every round, and the length of the best path of
  every round as `search.shortest`.
- Parallel edges are broken in that interaction. A walk records the vertices it visits and maps each pair back to a
  segment through `frozenset(pair)`, so all parallel edges collapse onto the last one listed. On two parallel edges
  `0-1` of lengths `13.09` and `10.91` with 200 ants, all pheromone goes to the second edge, and listing the lengths
  the other way round sends all pheromone to the longer edge, with `shortest` reported as `13.09`.
- Node labels other than integers are not supported, and there is no check of the vertices or the lengths.

The issue expects optional `graph` (a NetworkX graph or multigraph whose edges carry a `weight` length), `source` and
`target` arguments, used in place of the built-in Delaunay network, with `alpha`, `beta`, `rho`, `Q`, `ants`, and
`steps` unchanged, a run that records the pheromone on each edge per step and, as now, the best path found, and
parallel edges, so that the classic two-route experiment can be set up directly. For the issue's snippet (`A-B` with
weights `13.09` and `10.91`, 200 ants), the pheromone should move to the shorter edge, and for small colonies the run
can lock in on either edge, with a probability that can be measured over seeds.

## What Changes

- `AntColonyOptimizationSystem` gains `graph`, an undirected NetworkX `Graph` or `MultiGraph` whose edges carry a
  positive `weight` length, and `source` and `target`, two distinct nodes of it joined by a path. With a graph, the
  system runs on it instead of the Delaunay network, and `n_points` is unused. Without one it is unchanged.
- The segments of the group `roads` follow the order of `graph.edges(keys=True)` for a multigraph and
  `graph.edges()` for a graph, so `roads.tau` holds the pheromone of each edge at every round in that order.
- `ColonySearchInteraction` tracks the segment each ant takes, not only the vertex, so the loop erasure and the
  deposit credit the parallel edge actually walked. This fixes the collapse of parallel edges.
- Node labels of any hashable type are relabelled to integers inside the system, and `source` and `target` are given
  by their labels.
- A gallery section of the ant colony example runs the two-bridge experiment and plots the share of pheromone on the
  short edge over rounds and the share of seeds locked on the long edge against the number of ants.

Not breaking: without `graph`, the system and its trajectories are unchanged.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds ant colony optimisation on a given graph between given nodes, with parallel edges.

## Impact

- Code: `src/skcomplex/systems/biology/collective_behaviour/_colony_optimization.py` (`ColonySearchInteraction`,
  `AntColonyOptimizationSystem`).
- Tests: `tests/systems/biology/collective_behaviour/test_colony_optimization.py`.
- Docs: `docs/examples/biology/collective_behaviour/plot_ant_colony_optimization.py` and the
  `ant_colony_optimization` entry of `docs/overview/inventory.toml`.
- No new dependencies. NetworkX is already a runtime dependency.
