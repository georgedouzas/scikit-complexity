## ADDED Requirements

### Requirement: Network attacks run on a given graph
`NetworkAttackSystem` SHALL take `graph`, an undirected NetworkX graph or a symmetric adjacency matrix, and remove the
nodes of that graph in place of its Barabási-Albert graph of `n_nodes` and `edges`, which it SHALL keep building when
`graph` is `None`. It SHALL NOT modify the given graph, and SHALL raise a `ValidationError` naming `graph` for a
directed graph or a matrix that is not square and symmetric.

#### Scenario: Erdős-Rényi graph
- **WHEN** `NetworkAttackSystem(graph=nx.gnp_random_graph(2000, 0.002, seed=1), strategy='random', random_state=0)` is
  prepared and simulated
- **THEN** the network of frame 0 has the nodes and edges of the given graph, and the given graph still has 2000 nodes

#### Scenario: Adjacency matrix
- **WHEN** the system is prepared with `graph=nx.to_numpy_array(nx.path_graph(5))`
- **THEN** the network of frame 0 is the path of 5 nodes

#### Scenario: Default graph unchanged
- **WHEN** the system is prepared without `graph`
- **THEN** it runs on the Barabási-Albert graph of `n_nodes` and `edges`

#### Scenario: Directed graph rejected
- **WHEN** the system is prepared with a directed graph
- **THEN** it raises a `ValidationError` that names `graph`

### Requirement: Network attacks choose their removal
`NetworkAttackSystem` SHALL take the string option `removal`, `'gradual'` by default or `'once'`, with the settings of
the chosen removal in the dict `removal_params`: `rate`, `0.01` by default, for `'gradual'`, and `keep`, required, for
`'once'`. It SHALL NOT take `rate` as a parameter of its own.

#### Scenario: Default removal unchanged
- **WHEN** the system runs without `removal` and `removal_params`, and with `removal_params={'rate': 0.02}` under
  `strategy='random'`
- **THEN** both runs remove nodes per step as the system did before this change with `rate` of 0.01 and 0.02, with the
  same results for the same seed

### Requirement: Network attacks check their removal settings
`NetworkAttackSystem` SHALL raise a `ValidationError` that names the system and `removal_params` for an unknown
removal, for a setting the chosen removal does not read, and for a missing `keep`, and one that names `removal_params`
and `strategy` for a `rate` under `strategy='targeted'`.

#### Scenario: Unknown removal
- **WHEN** the system is prepared with `removal='slow'`
- **THEN** it raises a `ValidationError` that names `removal` and the removals `'gradual'` and `'once'`

#### Scenario: Setting of another removal
- **WHEN** the system is prepared with `removal='once'` and `removal_params={'keep': 0.5, 'rate': 0.1}`
- **THEN** it raises a `ValidationError` that names `removal_params` and `rate`

#### Scenario: Missing kept probability
- **WHEN** the system is prepared with `removal='once'` and no `removal_params`
- **THEN** it raises a `ValidationError` that names `removal_params` and `keep`

#### Scenario: Rate of a targeted attack
- **WHEN** the system is prepared with `strategy='targeted'` and `removal_params={'rate': 0.1}`
- **THEN** it raises a `ValidationError` that names `removal_params` and `strategy`

### Requirement: The attack interaction holds the removal parameters
`AttackInteraction` SHALL take `strategy`, `'random'` or `'targeted'`, in place of a flag, and `removal`, `'gradual'`
or `'once'`, and SHALL hold `rate` and the kept probability `keep`, one value per node or one shared value, as its
parameters.

#### Scenario: Kept probabilities per node
- **WHEN** `AttackInteraction(strategy='random', removal='once')` runs on a graph of 10 nodes with `keep` of 0 on
  three of them and 1 on the others
- **THEN** exactly those three nodes are removed in the first step, and none later

### Requirement: Network attacks keep nodes with a given probability
With `removal='once'`, `NetworkAttackSystem` SHALL remove nodes once, in the first step, and none later: under
`strategy='random'` every node independently with the probability `1 - b` for `keep=b`, or `1 - b_k` for a node of
initial degree `k` with `keep={k: b_k}` or a callable `keep(k)`, and under `strategy='targeted'` the fraction `1 - b`
of the nodes of the largest degree. With `removal='gradual'` it SHALL remove nodes per step as before.

#### Scenario: Random site removal
- **WHEN** `NetworkAttackSystem(graph=G, strategy='random', removal='once', removal_params={'keep': 0.4},
  random_state=0)` runs 3 steps on
  `G = nx.gnp_random_graph(2000, 0.002, seed=1)`
- **THEN** the number of kept nodes is within 70 of 800, and the networks of frames 1, 2, and 3 are the same
  subgraph of `G` induced by the kept nodes

#### Scenario: Site percolation threshold
- **WHEN** random removal with `removal='once'` and `keep=b` runs on `nx.gnp_random_graph(2000, 0.002, seed=1)`, whose
  threshold `b_c = <k>/<k(k-1)>` is about 0.25
- **THEN** the largest component holds more than 70 percent of the kept nodes at `b = 0.6`, and less than 10 percent
  at `b = 0.15`

#### Scenario: Degree-dependent immunisation
- **WHEN** random removal once runs with `removal_params={'keep': lambda k: 0.0 if k >= 6 else 1.0}`
- **THEN** the kept nodes are exactly the nodes of initial degree below 6

#### Scenario: Probabilities by degree
- **WHEN** random removal once runs with a dict `keep` that lacks a degree present in the graph, or holds a value
  outside `[0, 1]`
- **THEN** it raises a `ValidationError` that names `keep` and the degree

#### Scenario: Targeted fraction
- **WHEN** `strategy='targeted'`, `removal='once'`, and `keep=0.9` run on a Barabási-Albert graph of 1000 nodes
- **THEN** exactly 100 nodes are removed in the first step, none later, and no kept node has a larger initial degree
  than a removed node

#### Scenario: Targeted with degree-dependent keep rejected
- **WHEN** `strategy='targeted'` and `removal='once'` are prepared with a dict or a callable `keep`
- **THEN** it raises a `ValidationError` that names `keep` and `strategy`

#### Scenario: Reproducible removal
- **WHEN** random removal once with `keep=0.5` runs twice with `random_state=2`
- **THEN** both runs keep the same nodes
