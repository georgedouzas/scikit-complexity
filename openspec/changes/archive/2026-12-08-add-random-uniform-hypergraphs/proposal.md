## Why

Issue #129. The package works with hypergraphs (higher-order interactions) through its own systems, but has no random
ensemble of hypergraphs: there is no way to draw a random uniform hypergraph (every hyperedge of the same size, chosen
at random) together with its projection onto an ordinary graph. That ensemble is the higher-order analogue of the
Erdős-Rényi graph, and the baseline against which clustering, giant components and spreading on hypergraphs are
measured.

The snippet of the issue, on scikit-complexity 0.9.0:

```python
import skcomplex.systems.mathematics.networks as n
print([c for c in dir(n) if "yper" in c])
```

There is no random-hypergraph system or helper among the network systems, so a random 3-uniform hypergraph and its
projection have to be drawn by hand (NumPy for the hyperedges, NetworkX for the projected graph). On the current code,
after `simplify-user-specs`, the snippet prints `['HypergraphRandomWalkSystem', '_hypergraphs']`. The hypergraph
systems of `src/skcomplex/systems/mathematics/networks/_hypergraphs.py` take a given `xgi.Hypergraph`
(`HypergraphRandomWalkSystem`) or grow one (`GrowingSimplicialComplexSystem`), and some systems draw an
`xgi.fast_random_hypergraph` or `xgi.random_simplicial_complex` as a private default, with a Bernoulli probability per
order rather than a given number of hyperedges, and none exposes the projection. XGI 1.0.0, a runtime dependency,
offers `uniform_erdos_renyi_model(n, m, p)`, also with a probability or a mean degree rather than a count, and
`to_graph`, the projection.

The issue expects, for example, `RandomUniformHypergraphSystem(n_nodes, n_hyperedges, size=3, random_state=...)` (or a
helper of the same signature) that:

- draws `n_hyperedges` hyperedges, each a set of `size` distinct nodes chosen uniformly at random;
- returns the hypergraph (as an `xgi.Hypergraph`, like the package's other higher-order objects) and its projection,
  the NetworkX graph in which two nodes are linked when they share a hyperedge;
- is reproducible with `random_state`.

Minimal example: `n_nodes=20000, n_hyperedges=6666, size=3` gives a projection with mean degree close to 2 (each node
lies in about one triangle). A draw by hand confirms it: mean degree 1.9998, transitivity 0.3336, and a giant
component of 54 percent of the nodes.

Use cases of the issue:

- Clustering of the projection: for 3-uniform hyperedges the local clustering of a node in `h` hyperedges is
  `1/(2h - 1)`, and the overall clustering is `1/(1 + 2c)` at mean hyperedge degree `c`, against near-zero clustering
  of an Erdős-Rényi graph of the same mean degree.
- The giant component of the projection, from a branching process over hyperedges.
- Spreading and synchronisation on random hypergraphs as a null model for empirical higher-order networks.

## What Changes

- New ready-made system `RandomUniformHypergraphSystem(*, n_nodes=1000, n_hyperedges=333, size=3, random_state=None,
  ...)` in `mathematics/networks`. It draws `n_hyperedges` hyperedges independently, each of `size` distinct nodes
  chosen uniformly at random, and builds a static system whose network space holds the projection as its graph and
  the hypergraph as an `xgi.Hypergraph` in its hyperedges, over all `n_nodes` nodes, isolated ones included.
- The group `nodes` holds, for every node, its degree and its local clustering in the projection and its hyperedge
  degree, the number of hyperedges it belongs to.
- The hypergraph it draws can be passed to the systems that take one, such as `HypergraphRandomWalkSystem`.
- An inventory entry and a gallery example that compare the clustering and the giant component of the projection with
  their analytic values.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds the random uniform hypergraph ensemble with its graph projection.

## Impact

- Code: `src/skcomplex/systems/mathematics/networks/_hypergraphs.py` (the new system and its node element, exported
  from `skcomplex.systems.mathematics.networks`). Tests in `tests/systems/mathematics/networks/test_hypergraphs.py`.
- No new dependencies. NumPy draws the hyperedges, XGI holds the hypergraph and gives the projection, NetworkX the
  clustering.
- Docs: an inventory entry `random_uniform_hypergraph` under `mathematics.networks` in `docs/overview/inventory.toml`
  and a gallery example `docs/examples/mathematics/networks/plot_random_uniform_hypergraph.py`.
- Not breaking.
