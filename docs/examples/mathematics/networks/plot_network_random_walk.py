"""
# Random walk on a network

Walkers hop from node to node of Zachary's karate club along random links. Whatever their start, they soon crowd onto
the hubs: on a connected graph a random walker spends a share of its time on every node proportional to the node's
degree.
"""

# %%
# Two hundred walkers start at random nodes and take 200 steps. After the run the number of walkers on every
# node at every step is logged as the size and colour of the nodes of the club, and the blueprint shows this graph as
# the primary view.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from skcomplex.core.analysis import passage
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.networks import NetworkRandomWalkSystem

SYSTEM = 'network_random_walk'

graph = nx.karate_club_graph()
blueprint = rrb.Blueprint(
    rrb.GraphView(origin='/club', name='walkers on every node'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    NetworkRandomWalkSystem(graph=graph, n_walkers=200, random_state=0)
    .prepare()
    .simulate(until=200, observers=[observer])
)
layout = nx.spring_layout(graph, seed=1)
positions = np.array([layout[node] for node in graph.nodes]) * 300
observer.recording_.log('club', rr.GraphEdges(list(graph.edges), graph_type='undirected'), static=True)
for frame, time in enumerate(trajectory.times):
    located = np.asarray(trajectory.get_agents('walkers', frame).locations).ravel().astype(int)
    crowd = np.bincount(located, minlength=graph.number_of_nodes())
    observer.recording_.set_time('sim_time', duration=time)
    observer.recording_.log(
        'club',
        rr.GraphNodes(
            list(graph.nodes),
            positions=positions,
            colors=plt.get_cmap('plasma')(np.minimum(crowd / 25, 1))[:, :3],
            radii=3 + 1.2 * crowd,
            show_labels=False,
        ),
    )
observer.recording_.flush()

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
# With `mode='master'` the system evolves the probability `p_i` of one walker at every node by `p(t + 1) = p(t) P`
# with `P = D^-1 A`, here started at node 0 with `start=0`. It should forget its start and tend to `k_i / 2m`, the law
# the walkers sampled above. The mean time between two visits of a node is then `2m / k_i`, which `passage` gives
# exactly from the graph, and walkers started together at node 0 should come back to it after that time on average.

master = NetworkRandomWalkSystem(graph=graph, mode='master', start=0, random_state=0).prepare().simulate(until=60)
ranks = master.get_values('nodes.rank')
stationary = degree / (2 * graph.number_of_edges())
returns = passage(graph, kind='mean-return-times').mean_return_times
walk = NetworkRandomWalkSystem(graph=graph, n_walkers=500, start=0, random_state=1).prepare().simulate(until=400)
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
