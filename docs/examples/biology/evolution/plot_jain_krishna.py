"""
# Jain-Krishna autocatalytic networks

Molecular species catalyse each other, and the least populated species is replaced at every graph update by a new one
with random links. For a long time the network stays sparse and few species hold the population. Once a cycle of
catalysts forms by chance it wins the selection, and the autocatalytic set grows until it spans nearly every species.
"""

# %%
# The example builds `JainKrishnaSystem` with 40 species, links of probability 0.02, and a graph update every 10 steps,
# saved every fifth step in 299 frames. The observer uses the default blueprint, whose primary view is the catalytic
# network colored by the population of every species.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.evolution import JainKrishnaSystem

SYSTEM = 'jain_krishna'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = JainKrishnaSystem(random_state=1).prepare().simulate(observers=[observer], horizon=np.arange(299) * 5.0)

# %%
# The rise of the autocatalytic set
# ---------------------------------
# The Perron eigenvalue of the catalytic network is 0 without cycles and at least 1 with an autocatalytic set. It
# should jump to 1 when the populated species rise from a few to nearly all, and the number of links should grow
# afterwards.

populated = np.nansum(trajectory.get_values('species.x') > 1e-3, axis=1)
eigenvalues, links = [], []
for frame in range(len(trajectory.times)):
    snapshot = trajectory.get_network(frame)
    graph = nx.DiGraph()
    graph.add_nodes_from(snapshot.nodes.tolist())
    graph.add_edges_from(zip(snapshot.sources.tolist(), snapshot.targets.tolist(), strict=True))
    adjacency = nx.to_numpy_array(graph, nodelist=snapshot.nodes.tolist())
    eigenvalues.append(max(abs(np.linalg.eigvals(adjacency))))
    links.append(snapshot.sources.size)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(trajectory.times, populated, label='populated species')
ax.plot(trajectory.times, links, label='links')
ax.plot(trajectory.times, 10 * np.asarray(eigenvalues), label='10 x Perron eigenvalue')
ax.set_xlabel('step')
ax.set_title('An autocatalytic set forms and spans the network')
ax.legend()
plt.show()

# %%
# A given fixed network
# ---------------------
# A catalytic matrix `M`, nonzero at `(i, j)` when species `j` catalyses species `i`, replaces the random network, and
# `network='fixed'` keeps it. Species 0 and 1 catalyse each other, species 1 catalyses species 2, and species 3 has no
# catalyst. Without graph updates the populations should approach the Perron eigenvector of `M`, `(1/3, 1/3, 1/3, 0)`,
# so the species outside the autocatalytic set die out.

catalysis = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=float)
fixed = JainKrishnaSystem(n_species=4, matrix=catalysis, network='fixed').prepare().simulate(horizon=np.arange(31.0))
eigenvalues, eigenvectors = np.linalg.eig(catalysis)
perron = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
fig, ax = plt.subplots(figsize=(8, 4))
for index in range(4):
    ax.plot(fixed.times, fixed.get_values('species.x')[:, index], label=f'species {index}')
ax.scatter(np.full(4, fixed.times[-1]), perron / perron.sum(), color='black', zorder=3, label='Perron eigenvector')
ax.set_xlabel('step')
ax.set_title('On a fixed network the populations reach the Perron eigenvector')
ax.legend()
plt.show()
