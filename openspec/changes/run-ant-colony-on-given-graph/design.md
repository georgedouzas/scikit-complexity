# Design

## Context

`AntColonyOptimizationSystem._build_system` draws `n_points` points from `random_state`, triangulates them with
`scipy.spatial.Delaunay`, sorts the edges as pairs `(a, b)` with `a < b`, takes their Euclidean lengths, and picks the
points nearest the corners `(0, 0)` and `(1, 1)` as start and target. It builds one `TrailSegmentElement` group
`roads` of one member per edge, with the states `tau` and `passable`, and one `ColonySearchInteraction` that holds the
edges, lengths, start, target, and the colony parameters. Every round, `_walk` moves an ant among `(other, edge)`
options of the open segments by `tau^alpha (1 / d)^beta`, keeps a list of visited vertices with loop erasure, and on
arrival maps consecutive vertices back to segments through `_get_index`, a dict keyed by `frozenset(pair)`. With
parallel edges that dict keeps only the last edge of each pair, which is the defect shown in the proposal. `_disrupt`
rebuilds an `nx.Graph` from the open pairs to keep the network connected when it cuts.

## Goals / Non-Goals

**Goals:**

- The same algorithm on any undirected graph or multigraph between any two nodes, with the recorded pheromone of
  every edge.
- Correct credit of parallel edges, so the two-bridge experiment is a one-liner.

**Non-Goals:**

- Directed graphs. Ants walk both ways on the built-in network, and the issue asks for road networks and two bridges.
  A directed graph raises a validation error.
- Variants of the algorithm, such as the elitist, rank-based, or max-min ant systems, and the mean-field fixed points
  of the pheromone shares. The fixed points stay in the gallery example as reference curves.
- Recording the best path itself per round. The best length is recorded as now, and the pheromone per edge shows the
  path.

## Decisions

- **Optional arguments of the existing system.** `graph=None`, `source=None`, and `target=None` keep the built-in
  network as the default, as the issue asks. A given graph is a value, not a variant, so no string option is needed,
  as `ReplicatorDynamicsSystem` takes `payoff=None`.
- **Edge order and relabelling.** `_build_system` lists the edges as `graph.edges(keys=True, data='weight')` for a
  multigraph and `graph.edges(data='weight')` for a graph, so member `e` of `roads` is edge `e` of that order, and maps
  the nodes to integers in the order of `graph.nodes`. The interaction keeps working on integers, and the docstring
  states the order. `graph` is stored unmodified, as the constitution requires.
- **Walks track segments.** `_walk` keeps the list of segments taken next to the list of vertices. On a revisit of
  vertex `v` both lists are cut back to the first visit of `v`, and the path returned is the segment list, so
  `_get_index` and its `frozenset` keys are removed. On a simple graph the loop-erased segments are those the current
  code finds, so the built-in network keeps its trajectories.
- **Checks in `_check`.** The system raises `ValidationError` naming itself and the parameter when `graph` is not a
  `nx.Graph` or `nx.MultiGraph`, is directed, has an edge without a positive finite `weight`, or when `source` or
  `target` is missing, not a node, equal to the other, or not joined to it, and when `source` or `target` is given
  without a graph. The connectivity check uses `nx.has_path`.
- **`cut` on a given graph.** `_disrupt` builds an `nx.MultiGraph` of the open segments, so cutting one of two parallel
  edges keeps the nodes joined, as the multigraph is.

## Risks / Trade-offs

- [The lock-in scenario is statistical] → The test fixes the 50 seeds and sets `rho` and `until` when it is written,
  and compares the shares of seeds, not single runs.
- [Large road networks are slow] → Each ant walk is a Python loop of up to `steps` moves. The docstring states it, and
  the comparison with Dijkstra's algorithm in the example uses a network of a few hundred edges.
- [Edge order of NetworkX] → It is the insertion order of the graph, stable across runs, and documented.

## Migration Plan

None. Without `graph` the system is unchanged.
