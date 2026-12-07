## Why

Many runs matter as much to the user as huge single runs: ensembles, sweeps, scenarios, basin stability, orbit
diagrams, calibration, inference, and reinforcement learning rollouts. Today the experiments run one task per run, and
each task steps its own state from Python. The only vectorised path, `vectorized=True` of `basin_stability` and
`orbit_diagram`, rebuilds the system with every single element replaced by an element of many members (`n_members=`),
through the private `_replicate_prepared` and `_run_replicated`. That path has three limits:

- It rejects systems with nested systems or elements of many members, on a space, or on edges, so most large systems
  cannot use it.
- A replicated `ReactionInteraction`, now in `skcomplex.systems.general.reactions`, failed its role check, as the
  archived change `fix-error-reporting-defects` recorded.
- Only two experiments offer it, and the result reads members of one trajectory rather than runs.

A batch of runs of one compiled problem needs no new system. It is the same problem with a leading run axis on its
states, parameters, and random keys. On the JAX backend `jax.vmap` runs the batch as one device program. On the Numba
backend the loops run on threads, one run per thread. This change adds batched runs to every experiment of runs and
retires the replication.

Closes #135, which was planned as the separate change `batch-basin-stability-of-networks` and is folded in here
because it is a thin layer on top of the batched runs.

### Issue #135: basins of groups, fields, and networks

`basin_stability(..., vectorized=True)` replicates only systems made of plain single elements. Systems built on a
graph or a field, for example `TippingCascadeNetworkSystem`, are refused, so their basins must be sampled one run at a
time, or by packing many independent copies into one large network by hand.

The snippet of the issue (scikit-complexity 0.9.0):

```python
import networkx as nx
from skcomplex.core.experiments import basin_stability
from skcomplex.systems.physics.climate import TippingCascadeNetworkSystem

basin_stability(TippingCascadeNetworkSystem(nx.path_graph(2)), {"elements.x": (-2, 2)},
                lambda trajectory: 0, n=4, until=1, vectorized=True)
```

Actual: `ValidationError: Only systems of plain single elements and their interactions replicate, but 'system' has
child systems, groups, fields, or agents. Build the ensemble as a GroupElement with per-member values instead.`

Expected: vectorised replication of systems with groups, fields, or a network space: the ensemble of `n` copies run as
one batched system, with each copy given its own sampled initial state, including per-member ranges such as
`{"elements.x[0]": (-2, 2), "elements.x[1]": (-2, 2)}` (see also #121 for vector states).

Use cases:

- The basin stability of the joint states of two or more coupled tipping elements, and how coupling enlarges or
  shrinks each basin.
- Basins of synchronised and incoherent states of oscillator networks.
- Any Monte Carlo estimate over initial conditions of a network model, at the speed of the vectorised path for single
  elements.

State on the current code (2026-12-07, after `simplify-user-specs`): it still reproduces.
`TippingCascadeNetworkSystem` now takes the graph as a keyword, `graph=nx.path_graph(2)`, and the message changed
wording:

- `{"elements.x": (-2, 2)}` with `vectorized=True`: `ValidationError: Only systems of single elements and their
  interactions replicate, but 'system' has nested systems or elements of many members. Build the ensemble as an
  element with n_members= instead.`
- `{"elements.x[0]": (-2, 2), "elements.x[1]": (-2, 2)}` with `vectorized=True`: the same error. Serially it raises
  `ValidationError: elements.x[0] is neither a state nor a parameter of the system. Available paths are: elements.x,
  coupling.d, coupling.c.`
- Serially `{"elements.x": (-2, 2)}` runs, but both nodes start from one value, such as `[0.548 0.548]`, the defect
  of #121.

## What Changes

- **Batched runs in the engine.** A private runtime function runs a batch of states, parameters, keys, and schedules
  of one compiled problem with a solver that has an accelerated loop, and returns one trajectory per run. The JAX
  backend batches its loops with `jax.vmap`. The Numba backend compiles its loops with `nogil=True` and runs them on a
  thread pool, each run with its own generator. The NumPy backend loops over the runs, as the reference.
- **`vectorized` for every experiment of runs.** `ensemble`, `sweep`, and `compare_scenarios` gain
  `vectorized=False` and `batch_size=None`, and `basin_stability` and `orbit_diagram` keep `vectorized` and gain
  `batch_size`. With `vectorized=True`, runs that share a compiled structure run in batches, and the result equals the
  result of the runs one by one on the same backend.
- **Memory-aware batch sizes.** `batch_size=None` sizes a batch from the bytes one run needs, its state, parameters,
  loop workspace, and kept frames, and from the free memory of the device, or of the host for the CPU.
- **Every kind of system.** Single elements, elements of many members, nested systems, fields, and reaction networks
  batch, since the batch never rebuilds the system. Lattices, networks, and agent groups whose laws are symbolic batch
  once
  `add-large-system-kernels` gives their solvers loops. A solver without an accelerated loop, such as a SciPy integrator
  or Mesa, runs its runs one by one, and the experiment warns with `BackendWarning`, which names the solver and the
  solvers that batch, so a fallback is reported and never silent.
- **Basins of groups, fields, and networks (#135).** `basin_stability(vectorized=True)` runs systems with elements of
  many members, fields on lattices, network spaces, and nested systems as one batch of runs of one prepared system,
  each run with its own sampled initial state. The batch reads per-member ranges and ranges on whole groups through
  the indexed paths and the component sampling of `fix-basin-stability-vector-states` (#121), so the vectorised and
  the serial runs start from the same states and give the same labels. The refusal message of the replication goes
  away with the replication. Tests and docs cover the use cases of the issue: two coupled tipping elements, an
  oscillator network, and a field.
- **A benchmark gate.** Benchmarks time every experiment of runs with and without batches, on every backend and at
  small and large run counts. Batched runs must never lose before they become the default.
- **BREAKING: `vectorized=True` becomes the default** of `ensemble`, `sweep`, `compare_scenarios`, `basin_stability`,
  and `orbit_diagram` once the gate passes, as the last task of the change. Seeded results stay identical on the NumPy
  and Numba backends and within 1e-10 on the JAX backend, but users see the fallback warning for systems that cannot
  batch, and batches hold more memory at once. `vectorized=False` keeps runs one by one.
- **BREAKING (private only): `_replicate_prepared` and `_run_replicated` are removed.** The replication module and its
  tests go, and the test that imported it read batched runs through the public experiments instead.

## Capabilities

### New Capabilities

- `batched-runs`: runs of one compiled problem over a leading axis of states, parameters, and keys, on every backend.

### Modified Capabilities

- `experiments`: `vectorized` and `batch_size` for every experiment of runs, results equal to the unbatched runs,
  basin stability of systems with groups, fields, networks, and nested systems with per-member initial states (#135),
  the reported fallback, and batched runs as the default.

## Impact

- Core: a new private module `core/engine/runtime/_batches.py`. `core/engine/backends/_jax.py` and
  `core/engine/backends/_numba.py` gain the batched loops. `core/experiments/_runs.py` groups tasks into batches.
  `core/experiments/_replicate.py` and `tests/core/experiments/test_replicate.py` are removed.
- API: batches are options of the experiment functions, which clone the system, set parameters, prepare it once per
  structure, and simulate it, as every experiment does since `redesign-core-api`. No class and no verb is added, and
  `simulate` of a prepared system is unchanged.
- Dependencies: none.
- Basins of #135: `core/experiments/_basin_stability.py` reads the members of a batch through the indexed paths, with
  its tests in `tests/core/experiments/test_basin_stability.py`. No new module.
- Docs: a batched runs section in the run experiments page of the user guide, the basins of a network in its basin
  stability section, the gallery example `docs/examples/physics/climate/plot_tipping_cascade_basins.py`, and the
  changelog entry of the new default.
- Drafts that gain from it without changes: `add-state-estimation`, whose ensemble and particle filters advance many
  members, `add-learning-foundation`, whose `train_policy` runs rollouts through the runner of `ensemble`,
  `add-off-policy-learning`, `add-diversity-search`, and `add-experimental-design`, whose batches go through the same
  runner.
- Order: after `add-device-execution`, whose loops it batches. Before `add-multi-device-sharding`, which splits a batch
  over devices. The part of #135 depends on `fix-basin-stability-vector-states` (#121) for indexed paths `path[i]` and
  the sampling of every component of a state that is not a scalar. Network and lattice laws batch on the device once
  `add-large-system-kernels` gives their solvers loops. On the Numba backend an ODE on a network batches with
  `RungeKuttaSolver('rk4')` as soon as this change lands.
