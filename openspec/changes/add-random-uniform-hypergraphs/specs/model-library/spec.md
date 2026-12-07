## ADDED Requirements

### Requirement: Random uniform hypergraphs
The library SHALL provide `RandomUniformHypergraphSystem` in `mathematics/networks`: `n_hyperedges` hyperedges drawn
independently, each of `size` distinct nodes chosen uniformly among `n_nodes`, held as an `xgi.Hypergraph` over all
`n_nodes` nodes, with the same hyperedges for the same `random_state`.

#### Scenario: Hyperedges of one size
- **WHEN** `RandomUniformHypergraphSystem(n_nodes=50, n_hyperedges=20, size=4, random_state=0)` is prepared
- **THEN** its hypergraph has 50 nodes and 20 hyperedges, each of 4 distinct nodes

#### Scenario: Reproducible draw
- **WHEN** the system is prepared twice with `random_state=7`
- **THEN** both hypergraphs have the same hyperedges in the same order

#### Scenario: Size checked
- **WHEN** the system is prepared with `size=1`, or with `size` above `n_nodes`
- **THEN** it raises a `ValidationError` that names `size`

### Requirement: The projection of a random uniform hypergraph
`RandomUniformHypergraphSystem` SHALL hold as the graph of its network the projection of its hypergraph, in which two
nodes are linked when they share a hyperedge, and SHALL give every node of the group `nodes` its degree and local
clustering in the projection and its hyperedge degree, the number of hyperedges it belongs to.

#### Scenario: Mean degree of the minimal example
- **WHEN** the system is prepared with `n_nodes=20000`, `n_hyperedges=6666`, and `size=3`
- **THEN** the mean degree of the projection is within 0.05 of 2

#### Scenario: Clustering of a 3-uniform projection
- **WHEN** the same system is prepared
- **THEN** the mean local clustering of the nodes in `h` hyperedges is within 0.02 of `1/(2h - 1)` for `h = 1, 2, 3`,
  and the transitivity of the projection is within 0.02 of `1/(1 + 2c)` at the mean hyperedge degree `c`

#### Scenario: Giant component from hyperedges
- **WHEN** the same system is prepared
- **THEN** the largest component of the projection holds a share of the nodes within 0.02 of `1 - u`, where `u`
  solves `u = exp(-c (1 - u^2))`

#### Scenario: Hypergraph shared with other systems
- **WHEN** the hypergraph of a prepared system is passed as `hypergraph` to `HypergraphRandomWalkSystem`
- **THEN** that system prepares on the same nodes and hyperedges

### Requirement: Random uniform hypergraphs are recorded in the inventory
The inventory SHALL record `RandomUniformHypergraphSystem` as `random_uniform_hypergraph` under
`mathematics.networks`, implemented, with its sources, primitives, and a gallery example.

#### Scenario: Inventory entry
- **WHEN** the inventory check runs
- **THEN** the system registers as `random_uniform_hypergraph` under `mathematics.networks` with an implemented entry
  and a gallery example
