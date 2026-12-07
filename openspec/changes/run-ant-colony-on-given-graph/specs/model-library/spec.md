## ADDED Requirements

### Requirement: Ant colony optimisation on a given graph
`AntColonyOptimizationSystem` SHALL take an undirected NetworkX `graph` or multigraph whose edges carry a positive
`weight` length, and `source` and `target` nodes of it. With a graph, the ants SHALL walk it from `source` to `target`
in place of the Delaunay network, with `ants`, `steps`, `alpha`, `beta`, `rho`, `Q`, and `cut` unchanged, and the run
SHALL record the pheromone of every edge, in the edge order of the graph, and the best path length every round.

#### Scenario: Shortest path on a small graph
- **WHEN** the system runs on a graph of five nodes whose shortest path from `source` to `target` is known
- **THEN** after the last round the edges of that path hold the most pheromone, and the last best length equals the
  length that `networkx.shortest_path_length` gives with `weight='weight'`

#### Scenario: Pheromone per edge and round
- **WHEN** the system runs on a graph of `E` edges for `R` rounds
- **THEN** the trajectory holds `roads.tau` of shape `(R + 1, E)`, column `e` being edge `e` of the graph, and
  `search.shortest` at every round

#### Scenario: Labels of any type
- **WHEN** the graph has the string nodes `'A'` to `'E'` and `source='A'` and `target='E'`
- **THEN** the run behaves as on the same graph with the integer nodes `0` to `4`, and no label is required to be an
  integer

#### Scenario: Invalid graph
- **WHEN** `source` or `target` is missing or not a node of the graph, they are equal or not joined by a path, an edge
  has no positive `weight`, the graph is directed, or `source` or `target` is given without a graph
- **THEN** `prepare` raises a validation error that names `AntColonyOptimizationSystem` and the parameter

#### Scenario: Built-in network unchanged
- **WHEN** the system runs without a graph and with a seed
- **THEN** its trajectory equals the one recorded before the change with the same seed

### Requirement: Parallel edges in ant colony optimisation
Ant colony optimisation SHALL treat parallel edges between two nodes of a multigraph as distinct segments: an ant
SHALL choose among them by their own pheromone and length, and it SHALL deposit pheromone only on the edges it walked.

#### Scenario: Two-bridge experiment
- **WHEN** the system runs with 200 ants on a multigraph with two edges between `'A'` and `'B'` of weights `13.09` and
  `10.91`, in either order of the edges
- **THEN** the pheromone moves to the edge of weight `10.91`, and the last best length is `10.91`

#### Scenario: Lock-in of small colonies
- **WHEN** the two-bridge experiment runs for 50 fixed seeds with 2 ants and with 200 ants
- **THEN** the share of seeds whose pheromone ends mostly on the longer edge is measurable from the trajectories, and it
  is larger with 2 ants than with 200 ants
