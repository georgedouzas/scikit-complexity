"""
# Random walk

Six walkers on the integers step left or right with equal probability at exponentially distributed times. Their
paths spread without a preferred direction, and their typical distance from the origin grows only as the square root
of time: diffusion. Walkers on a network visit its nodes in proportion to their degrees.
"""

# %%
# The walkers step at rate 1 without bias for 100 time units. The default blueprint shows their positions as time
# series.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy import stats

from skcomplex.core.analysis import passage
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.stochastic_processes import RandomWalkSystem

SYSTEM = 'random_walk'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    RandomWalkSystem(n_walkers=6, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# Diffusive spreading
# -------------------
# Each step moves a walker by ±1 and steps come at rate 1, so over 2000 walkers the mean position should stay at 0 and
# the variance should grow as `t`, with or without bias, since steps come as a Poisson stream of unit jumps. The
# positions at `t = 100` should follow the Gaussian of variance 100, and with a bias of 0.7 to the right the mean
# should drift at `2 * 0.7 - 1 = 0.4` per unit time.

fig, (spread, distribution) = plt.subplots(1, 2, figsize=(11, 4))
for bias in (0.5, 0.7):
    run = RandomWalkSystem(n_walkers=2000, bias=bias, random_state=1).prepare().simulate(horizon=np.arange(101))
    positions = run.get_values('walkers.x')
    spread.plot(run.times, positions.var(axis=1), label=f'variance, bias {bias}')
    spread.plot(run.times, positions.mean(axis=1), '--', label=f'mean, bias {bias}')
    if bias == 0.5:
        final = positions[-1]
spread.plot([0, 100], [0, 100], 'k:', label='t')
spread.plot([0, 100], [0, 40], 'k-.', label='0.4 t')
spread.set_xlabel('time')
spread.set_ylabel('position statistics')
spread.set_title('Variance grows as t')
spread.legend(fontsize=8)
grid = np.arange(-40, 41)
distribution.hist(final, bins=np.arange(-40.5, 41.5, 2), density=True, label='simulated, unbiased, t = 100')
distribution.plot(grid, stats.norm.pdf(grid, 0, 10), 'k', label='Gaussian, variance 100')
distribution.set_xlabel('position')
distribution.set_ylabel('probability')
distribution.set_title('Positions are Gaussian')
distribution.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Walks on a network
# ------------------
# With `walk='network'` every walker steps once per unit of time to a neighbouring node drawn uniformly. Two hundred
# walkers start at random nodes of Zachary's karate club and take 200 steps.

graph = nx.karate_club_graph()
trajectory = (
    RandomWalkSystem(walk='network', graph=graph, n_walkers=200, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201.0))
)

# %%
# Occupation proportional to degree
# ---------------------------------
# The stationary distribution of a random walk on an undirected graph is `π_i = k_i / 2m`, for the degree `k_i` and
# `m` links. The share of walker-steps on each node, counted after 20 steps of transient, should match it, so the
# hubs 0 and 33 should hold about 5 and 6 times the share of a node of degree 3.

nodes = np.concatenate(
    [
        np.asarray(trajectory.get_agents('walkers', frame).locations).ravel()
        for frame in range(20, len(trajectory.times))
    ],
)
share = np.bincount(nodes.astype(int), minlength=graph.number_of_nodes()) / nodes.size
degree = np.array([graph.degree(node) for node in graph.nodes])
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(degree / (2 * graph.number_of_edges()), share, 'o', label='nodes')
line = np.array([0, degree.max() / (2 * graph.number_of_edges())])
ax.plot(line, line, 'k--', label=r'$\pi_i = k_i / 2m$')
ax.set_xlabel(r'degree share $k_i / 2m$')
ax.set_ylabel('share of walker-steps')
ax.set_title('Walkers visit nodes in proportion to their degree')
ax.legend()
plt.show()

# %%
# Master equation and return times
# --------------------------------
# With `walk='master'` the system evolves the probability `p_i` of one walker at every node by `p(t + 1) = p(t) P`
# with `P = D^-1 A`, here started at node 0 with `start=0`. It should forget its start and tend to `k_i / 2m`, the law
# the walkers sampled above. The mean time between two visits of a node is then `2m / k_i`, which `passage` gives
# exactly from the graph, and walkers started together at node 0 should come back to it after that time on average.

master = (
    RandomWalkSystem(walk='master', graph=graph, start=0, random_state=0).prepare().simulate(horizon=np.arange(61.0))
)
ranks = master.get_values('nodes.rank')
stationary = degree / (2 * graph.number_of_edges())
returns = passage(graph, kind='mean-return-times').mean_return_times
walk = (
    RandomWalkSystem(walk='network', graph=graph, n_walkers=500, start=0, random_state=1)
    .prepare()
    .simulate(horizon=np.arange(401.0))
)
visits = np.asarray(walk.get_values('walkers.node'))[1:] == 0
first = np.where(visits.any(axis=0), visits.argmax(axis=0) + 1, np.nan)
fig, (law, back) = plt.subplots(1, 2, figsize=(11, 4))
law.semilogy(master.times, np.abs(ranks - stationary).sum(axis=1))
law.set_xlabel('step t')
law.set_ylabel(r'$\sum_i |p_i(t) - k_i / 2m|$')
law.set_title('The master equation forgets its start')
back.bar(degree, returns, width=0.6, color='tab:blue', label=r'$2m / k_i$ of passage')
back.axhline(np.nanmean(first), color='k', linestyle='--', label=f'walkers back at node 0: {np.nanmean(first):.1f}')
back.set_xlabel('degree k_i')
back.set_ylabel('mean return time')
back.set_title('Mean return times of the karate club')
back.legend()
fig.tight_layout()
plt.show()
