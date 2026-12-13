## Why

Issue #128. `NetworkAttackSystem` removes nodes from a Barabási-Albert graph that it builds itself, either by degree
(`strategy='targeted'`) or at random, at a fixed rate per step. Two things are missing for robustness and
immunisation studies: running the same removal on a graph the user supplies (an Erdős-Rényi graph, a
configuration-model graph, an empirical network), and removing a fixed fraction at once, independently per node,
possibly with a probability that depends on the degree.

On scikit-complexity 0.9.0, and on the current code:

```python
import inspect
import networkx as nx
from skcomplex.systems.mathematics.networks import NetworkAttackSystem

print(inspect.signature(NetworkAttackSystem))
G = nx.gnp_random_graph(2000, 0.002, seed=1)
NetworkAttackSystem(graph=G, strategy="random", keep=0.4)
```

The call raises `TypeError` (no `graph` and no `keep` argument). The model parameters of the signature are
`n_nodes=300, *, edges=2, strategy='targeted', rate=0.01`, with `random_state` and `label`; since the refactor
`simplify-user-specs` they are all keyword-only and the signature also lists the run settings (`until`, `dt`,
`observables`, `invariants`, `solver`, `solver_params`, `backend`, `backend_params`).

What the current code offers, checked on 2026-12-07 against `src/skcomplex/systems/mathematics/networks/_ensembles.py`:

- `NetworkAttackSystem._build_system` always builds `nx.barabasi_albert_graph(n_nodes, edges, seed=random_state)`.
- `AttackInteraction(target, rate, targeted)` sets the degree of every node from its edges at every step and states
  one `UpdateLaw` with `request='remove-node'`: every node with the probability `rate` per step, or under
  `targeted=True` every node of the largest degree, one degree class per step. Nothing removes a fraction at once,
  and no removal probability depends on the degree.
- The trajectory already gives the network of every frame through `trajectory.get_network(frame).get_graph()`, from
  which the largest component is read, as `tests/systems/mathematics/networks/test_ensembles.py` does.
- Other network systems already take a user graph as `graph: nx.Graph | None = None`, such as
  `NetworkDiffusionSystem` and `PagerankSystem` in `_processes.py`.

## What Changes

- `NetworkAttackSystem` gains `graph`: any undirected NetworkX graph, or a symmetric adjacency matrix, in place of the
  built-in Barabási-Albert graph. With `graph=None`, the default, it builds the Barabási-Albert graph of `n_nodes` and
  `edges` as now. The given graph is not modified.
- `NetworkAttackSystem` gains the string option `removal`, which chooses how nodes are removed, with the settings of
  the chosen removal in the dict `removal_params`, as scikit-learn pairs `metric` with `metric_params`:
  - `removal='gradual'`, the default, is the per-step removal of today, with `removal_params={'rate': r}`, the
    probability that a node fails in a step under random failures, `0.01` by default;
  - `removal='once'` removes nodes once, in the first step, with `removal_params={'keep': ...}`: with `keep=b` and
    `strategy='random'` every node is kept independently with probability `b`; with `keep={k: b_k}` or a callable
    `keep(k)` a node of degree `k` is kept with probability `b_k`; with `strategy='targeted'` the highest-degree
    fraction `1 - b` of the nodes is removed.
- **BREAKING**: the top-level `rate` of `NetworkAttackSystem` moves into `removal_params`, since it is a setting of the
  gradual removal only, and the constitution puts the settings of a variant in the dict named after its option.
  `NetworkAttackSystem(rate=0.02)` becomes `NetworkAttackSystem(removal_params={'rate': 0.02})`. A setting that the
  chosen removal does not read, such as `rate` under `'once'`, `keep` under `'gradual'`, or `rate` under
  `strategy='targeted'`, raises a `ValidationError` that names `removal_params` and the setting.
- The run returns the kept subgraph as the network of the frames after the removal, and, as now, the trajectory of
  the network, its largest component, and the other observables, reproducible with `random_state`.
- **BREAKING (interaction)**: `AttackInteraction` takes `strategy='random' | 'targeted'` in place of the flag
  `targeted`, one name for the concept the system already calls `strategy`, and `removal='gradual' | 'once'`. It holds
  the model parameters `rate`, shared, and `keep`, one kept probability per node with `PerMember('target')`, which the
  system computes from `removal_params` and the initial degrees, so the model parameters live on the interaction.

Use cases the change serves:

- Site percolation on a given network: the size of the giant component of the kept graph against `b`, compared with
  the generating-function threshold `b_c = <k>/<k(k-1)>`.
- Random or degree-dependent immunisation before an epidemic: how removing a fraction of nodes moves the epidemic
  threshold of SIS or SIR dynamics run on the kept graph.
- Robustness of empirical networks to random failures against targeted attacks, on the same graph.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: `NetworkAttackSystem` runs on a given graph, chooses its removal with `removal` and
  `removal_params`, and with `removal='once'` keeps nodes once with a given, possibly degree-dependent, probability.

## Impact

- Code: `src/skcomplex/systems/mathematics/networks/_ensembles.py` (`NetworkAttackSystem` parameters `graph`,
  `removal`, and `removal_params` in place of `rate`, the module constant `REMOVALS`; `AttackInteraction` parameters
  `strategy` in place of `targeted`, `removal`, and the per-member `keep`). Tests in
  `tests/systems/mathematics/networks/test_ensembles.py`.
- No new dependencies.
- Docs: the docstrings of both classes, a site-percolation section in
  `docs/examples/mathematics/networks/plot_network_attack.py`, and the inventory entry if its primitives change.
- Breaking in signature only: `rate` of `NetworkAttackSystem` moves into `removal_params`, and `targeted` of
  `AttackInteraction` becomes `strategy`. Code and tests that pass `rate=` or `targeted=` change; the defaults keep
  the results of today for the same seed, so the existing tests and gallery example keep their values once their
  calls are updated.
