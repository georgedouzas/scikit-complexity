"""
# Configuration model

Every node gets as many half-links as its degree, and half-links are paired at random. The network has exactly the
degrees asked for and is otherwise as random as possible, and the friends of a node have on average more friends than
it has, the friendship paradox.
"""

# %%
# A thousand nodes with power-law degrees of exponent 2.5 are paired, and the self-loops and multilinks are rewired
# away. The observer draws the nodes in a graph view at a spring layout of the network and colors them by degree.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.networks import ConfigurationModelSystem

SYSTEM = 'configuration_model'

system = ConfigurationModelSystem(random_state=0)
visuals = {'nodes': ('sites', {'states': ['degree']})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', visuals=visuals)
trajectory = system.prepare().simulate(horizon=np.arange(2), observers=[observer])

# %%
# The friendship paradox
# ----------------------
# Following a random link reaches a node in proportion to its degree, so the mean degree of a neighbour should be
# `<k²> / <k>`, above the mean degree `<k>`, and further above it the broader the degrees (Thurner et al., section
# 4.5.1.3). Without rewiring, dropping the self-loops and multilinks lowers the degrees of the hubs a little.

exponents = np.linspace(2.1, 3.5, 8)
means, neighbours = [], []
for exponent in exponents:
    graph = ConfigurationModelSystem(n_nodes=3000, exponent=exponent, random_state=0).prepare().system_.space.graph
    degrees = np.array([degree for _, degree in graph.degree])
    means.append(degrees.mean())
    neighbours.append(np.mean([graph.degree(end) for edge in graph.edges for end in edge]))
graph = system.prepare().system_.space.graph
asked = system.prepare().system_.elements[0].degree
dropped = ConfigurationModelSystem(simple=False, random_state=0).prepare().system_.space.graph
fig, (paradox, degrees_kept) = plt.subplots(1, 2, figsize=(10, 4))
paradox.plot(exponents, means, 'o-', label='mean degree <k>')
paradox.plot(exponents, neighbours, 's-', label='mean degree of a neighbour')
paradox.set_xlabel('exponent of the degrees')
paradox.set_ylabel('degree')
paradox.set_title('Your friends have more friends')
paradox.legend()
degrees_kept.plot(asked, [graph.degree(node) for node in graph.nodes], 'o', markersize=3, label='rewired')
degrees_kept.plot(asked, [dropped.degree(node) for node in dropped.nodes], '.', markersize=3, label='dropped')
degrees_kept.set_xlabel('degree asked for')
degrees_kept.set_ylabel('degree in the graph')
degrees_kept.set_title('Rewiring keeps every degree')
degrees_kept.legend()
fig.tight_layout()
plt.show()
