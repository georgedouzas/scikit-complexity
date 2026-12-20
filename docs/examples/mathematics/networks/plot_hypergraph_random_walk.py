"""
# Random walk on a hypergraph

A walker on a hypergraph crosses a hyperedge to each of its other members with a weight that grows with the size of
the hyperedge. The probability of the walker spreads from one node and settles on the weight of the hyperedges around
every node.
"""

# %%
# The hypergraph holds 30 nodes and random hyperedges of sizes 2 to 5. The walker starts at node 0.


import matplotlib.pyplot as plt
import numpy as np
import xgi

from shared.checks import check_system
from shared.mathematics.hypergraphs import HypergraphRandomWalkSystem
from skcomplex.core.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'hypergraph_random_walk'

system = HypergraphRandomWalkSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(81) * 0.5)

# %%
# Stationary distribution
# -----------------------
# The probability at every node should approach `D_i / sum_l D_l`, where `D_i` sums `(|e| - 1)^2` over the hyperedges
# `e` of node `i`.

probabilities = np.asarray(trajectory.get_values('nodes.p'))[-1]
weights = np.asarray(system.prepare().system_.elements[0].D)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(weights / weights.sum(), probabilities, 'o')
ax.plot([0, probabilities.max()], [0, probabilities.max()], '--', color='black')
ax.set_xlabel('weight of the hyperedges of the node, normalized')
ax.set_ylabel('probability of the walker at t = 40')
ax.set_title('Size-biased random walk on a hypergraph')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the walk drifts by the master equation and settles on
# the hyperedge weights of every node.


def _transitions(hypergraph: xgi.Hypergraph) -> np.ndarray:
    """Return the size-biased transition matrix of Carletti and coworkers from the incidence matrix of a hypergraph."""
    incidence = xgi.incidence_matrix(hypergraph, sparse=False)
    sizes = incidence.sum(axis=0)
    weights = incidence @ np.diag(sizes - 1) @ incidence.T
    np.fill_diagonal(weights, 0.0)
    return weights / weights.sum(axis=1, keepdims=True)


check_system(HypergraphRandomWalkSystem(random_state=0))

# Check that the drift equals `p T - p` for the size-biased transition matrix of the incidence matrix.
for backend in [NumpyBackend(), NumbaBackend()]:
    hypergraph = xgi.fast_random_hypergraph(12, [0.2, 0.05, 0.01], seed=2)
    problem = (
        PassCompiler(backend=backend)
        .prepare(HypergraphRandomWalkSystem(hypergraph=hypergraph, random_state=0).prepare().system_)
        .apply()
        .problem_
    )
    state = problem.initial_state.copy()
    state[:] = np.random.default_rng(0).dirichlet(np.ones(state.size))
    drift = problem.states.read(problem.drift(0.0, state, problem.initial_parameters), 'nodes.p')
    probabilities = problem.states.read(state, 'nodes.p')
    expected = probabilities @ _transitions(hypergraph) - probabilities
    assert np.allclose(drift, expected, atol=1e-12)

# Check that the probability keeps its sum and settles on the weights of the hyperedges of every node.
system = HypergraphRandomWalkSystem(random_state=0).prepare().system_
trajectory = system.simulate(horizon=np.arange(61.0))
probabilities = np.asarray(trajectory.get_values('nodes.p'))
weights = np.asarray(system.elements[0].D)
assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
assert np.allclose(probabilities[-1], weights / weights.sum(), atol=1e-6)
