## Context

The network systems of `src/skcomplex/systems/mathematics/networks` build a `System` in `_build_system` around a
`NetworkSpace`, which takes a NetworkX graph and, through `hyperedges`, an `xgi.Hypergraph` or sequences of nodes.
`HypergraphRandomWalkSystem` wraps a given hypergraph as `NetworkSpace(nx.empty_graph(nodes), hyperedges=hypergraph)`.
`KroneckerGraphSystem._get_static_system` builds a static system of one `NetworkNodeElement` that holds the `degree`
and `clustering` of every node, with `until=1` and `dt=1`, which `ConfigurationModelSystem` reuses. A prepared
system exposes its network as `system_.space`, with `graph` and `hyperedges`. XGI 1.0.0 has
`uniform_erdos_renyi_model(n, m, p, p_type='prob' | 'degree')`, whose number of hyperedges is random, and `to_graph`,
the projection.

## Goals / Non-Goals

**Goals:**
- The ensemble of a fixed number of hyperedges of one size, with its projection, as a static ready-made system.
- Node states that the use cases read: projected degree, local clustering, and hyperedge degree.

**Non-Goals:**
- Non-uniform ensembles, such as hyperedges of mixed sizes, the configuration model of hypergraphs, or the Bernoulli
  ensemble of a probability per hyperedge. `xgi.uniform_erdos_renyi_model` and `xgi.fast_random_hypergraph` already
  draw the Bernoulli ensembles, and a string option `ensemble` can add them later.
- Dynamics on the hypergraph. Spreading and synchronisation run in the systems that take a hypergraph, fed with the
  one this system draws.
- A public helper function. The model library holds systems, and a system holds the draw, its seed, and its
  parameters for `set_params` and `clone`.

## Decisions

- **A system, `RandomUniformHypergraphSystem(BaseSystem)`, in `_hypergraphs.py`.** The issue allows a system or a
  helper. A system follows `RandomGraphEnsemblesSystem` and `ConfigurationModelSystem`, the ensembles of ordinary
  graphs, and its parameters `n_nodes`, `n_hyperedges`, `size`, and `random_state` are seen by `set_params` and
  `clone`, so sweeps over `n_hyperedges` run as experiments. It is keyword-only, as every system is.
- **Independent draws of a fixed count.** Every hyperedge is `rng.choice(n_nodes, size, replace=False)` from
  `check_random_state(random_state)`, drawn at once as `rng.integers(n_nodes, size=(n_hyperedges, size))` with
  the rows that repeat a node drawn again until none does, which is uniform over sets of distinct nodes and needs no
  matrix of all nodes. Hyperedges are independent, so the same node set may repeat, as in the
  ensemble of the issue, and the hypergraph keeps repeats as separate hyperedges of XGI. A fixed count, not the
  Bernoulli count of `uniform_erdos_renyi_model`, is what the issue asks and what makes `c = size * n_hyperedges /
  n_nodes` exact.
- **Projection by `xgi.to_graph`**, with every node from 0 to `n_nodes - 1` added to the hypergraph first, so isolated
  nodes stay in the graph and in the node order of the group. The projection is a simple graph, as the clustering
  formulas assume.
- **Static system of the projection.** `_build_system` returns a `System` with
  `NetworkSpace(projection, hyperedges=hypergraph)` and one node element. A new `HypergraphNodeElement`, a subclass of
  `NetworkNodeElement` with the state `hyperdegree`, holds `degree`, `clustering`, and `hyperdegree`, so the static
  builder of `KroneckerGraphSystem` is not changed. Defaults `until=1` and `dt=1`, as the other static ensembles.
  The hypergraph and its projection are read as `system_.space.hyperedges` and `system_.space.graph`.
- **Checks.** `size` below 2, which `NetworkSpace` refuses for a hyperedge, or above `n_nodes`, and a negative
  `n_hyperedges` raise a `ValidationError` that names the system and the parameter, in `_build_system` as the other
  ensembles check.
- **Defaults** `n_nodes=1000`, `n_hyperedges=333`, `size=3`, a mean hyperedge degree near 1, the regime of the
  minimal example at a size that prepares fast.

## Risks / Trade-offs

- [Drawing 6666 hyperedges one by one is slow in Python] → The draw is vectorised over hyperedges, and the clustering
  of the projection by NetworkX is the main cost, about a second for 20000 nodes.
- [Repeated or overlapping hyperedges make the clustering of a node fall below `1/(2h - 1)`] → They are rare in the
  sparse regime of the use cases, and the scenarios state tolerances for them.

## Migration Plan

None. The system is new.

## Open Questions

- The sources of the inventory entry, such as Ghoshal, Zlatić, Caldarelli, and Newman (2009) on random hypergraphs
  and Newman (2009) on random graphs with clustering, in the format of the inventory. They do not change the system.
