"""
# Random uniform hypergraphs

A random uniform hypergraph joins `size` distinct nodes, chosen uniformly at random, in each of its hyperedges. Its
projection links two nodes when they share a hyperedge, so every hyperedge of three nodes becomes a triangle. The
projection is clustered where an Erdős-Rényi graph of the same mean degree is not, and its giant component follows a
branching process over hyperedges.
"""

# %%
# The example draws 333 hyperedges of three of 1000 nodes, a mean hyperedge degree near 1. The observer draws the
# projection in a graph view, with the nodes colored by their degree in it.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.optimize import brentq

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.networks import RandomUniformHypergraphSystem

SYSTEM = 'random_uniform_hypergraph'

visuals = {'nodes': ('sites', {'states': ['degree']})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', visuals=visuals)
RandomUniformHypergraphSystem(random_state=0).prepare().simulate(horizon=np.arange(2), observers=[observer])

# %%
# Clustering of the projection
# ----------------------------
# A node in `h` hyperedges of three nodes has `2h` neighbours, which share the `h` links within its triangles out of
# `h (2h - 1)` pairs, so its local clustering should be `1 / (2h - 1)` while the hyperedges rarely overlap.

n_nodes = 20000
system = RandomUniformHypergraphSystem(n_nodes=n_nodes, n_hyperedges=6666, random_state=0).prepare().system_
hyperdegree, clustering = system.elements[0].hyperdegree, system.elements[0].clustering
degrees = np.arange(1, 6)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(degrees, [clustering[hyperdegree == h].mean() for h in degrees], 'o', label='projection')
ax.plot(degrees, 1 / (2 * degrees - 1), color='black', linestyle='--', label='1 / (2h - 1)')
ax.set_xlabel('hyperedge degree h')
ax.set_ylabel('mean local clustering')
ax.set_title(f'Transitivity {nx.transitivity(system.space.graph):.3f}, against 1 / (1 + 2c) = 0.333')
ax.legend()
plt.show()

# %%
# The giant component
# -------------------
# A node reached through a hyperedge reaches the two other nodes of it, each in a Poisson number of further hyperedges
# of mean `c`. The share of nodes outside the giant component should solve `u = exp(-c (1 - u^2))`, so the giant
# component appears at `c = 1/2`, where the projection has the mean degree 1 of an Erdős-Rényi graph at its threshold,
# and stays below that of the Erdős-Rényi graph of the same mean degree `2c`.

n_nodes = 5000
means = np.linspace(0.1, 1.5, 15)
giant, random_graph = [], []
for index, c in enumerate(means):
    hypergraph = RandomUniformHypergraphSystem(
        n_nodes=n_nodes,
        n_hyperedges=round(c * n_nodes / 3),
        random_state=index,
    ).prepare()
    projection = hypergraph.system_.space.graph
    giant.append(max(map(len, nx.connected_components(projection))) / n_nodes)
    erdos_renyi = nx.gnp_random_graph(n_nodes, 2 * c / (n_nodes - 1), seed=index)
    random_graph.append(max(map(len, nx.connected_components(erdos_renyi))) / n_nodes)
fine = np.linspace(0.1, 1.5, 200)
branching = [1 - brentq(lambda u, c=c: u - np.exp(-c * (1 - u**2)), 0.0, 1 - 1e-12) if c > 0.5 else 0.0 for c in fine]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(means, giant, 'o', label='projection')
ax.plot(fine, branching, color='black', linestyle='--', label='u = exp(-c (1 - u^2))')
ax.plot(means, random_graph, 's', label='Erdős-Rényi of mean degree 2c')
ax.set_xlabel('mean hyperedge degree c')
ax.set_ylabel('share of nodes in the giant component')
ax.set_title('Triangles waste links, so the giant component is smaller')
ax.legend()
plt.show()
