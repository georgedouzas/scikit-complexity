"""
# Kronecker graphs

The Kronecker graph of two graphs has a node for every pair of their nodes, and two pairs are linked when both of
their parts are linked. Degrees multiply, so two heterogeneous graphs make a product with an even broader spread of
degrees and a mean degree that is the product of theirs.
"""

# %%
# The product of a Barabási-Albert graph of 30 nodes and one of 20 nodes has 600 nodes. The observer draws them in a
# graph view at a spring layout of the product and colors them by degree.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system
from shared.mathematics.ensembles import KroneckerGraphSystem
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'kronecker_graph'

visuals = {'nodes': ('sites', {'states': ['degree']})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', visuals=visuals)
trajectory = KroneckerGraphSystem(random_state=0).prepare().simulate(horizon=np.arange(2), observers=[observer])

# %%
# Degrees multiply
# ----------------
# The degree of the node `(i, j)` should equal the product of the degrees of `i` and `j`, so the degree distribution of
# the product is the distribution of products of the degrees of the factors (Gros, chapter 1).

first, second = nx.barabasi_albert_graph(30, 2, seed=1), nx.barabasi_albert_graph(20, 1, seed=2)
product = KroneckerGraphSystem(first=first, second=second, random_state=0).prepare().system_.space.graph
expected = [first.degree(pair[0]) * second.degree(pair[1]) for _, pair in product.nodes(data='pair')]
observed = [product.degree(node) for node in product.nodes]
fig, (scatter, tail) = plt.subplots(1, 2, figsize=(10, 4))
scatter.plot(expected, observed, 'o', markersize=3)
scatter.set_xlabel('product of the degrees of the parts')
scatter.set_ylabel('degree in the Kronecker graph')
scatter.set_title(f'Mean degree {np.mean(observed):.2f} = {2 * first.size() / 30 * 2 * second.size() / 20:.2f}')
for graph, label in ((first, 'first'), (second, 'second'), (product, 'product')):
    degrees = np.sort([degree for _, degree in graph.degree])
    tail.loglog(degrees, 1 - np.arange(degrees.size) / degrees.size, 'o', markersize=3, label=label)
tail.set_xlabel('degree k')
tail.set_ylabel('share of nodes of degree k or more')
tail.set_title('A broader spread of degrees')
tail.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the degree of a node of a Kronecker graph is the product
# of the degrees of its factors.

check_system(KroneckerGraphSystem(random_state=0))

# Check that the degree of the node `(i, j)` of a Kronecker graph is the product of the degrees of `i` and `j`.
first, second = nx.barabasi_albert_graph(12, 2, seed=1), nx.cycle_graph(5)
graph = KroneckerGraphSystem(first=first, second=second, random_state=0).prepare().system_.space.graph
assert graph.number_of_nodes() == 60
for node, pair in graph.nodes(data='pair'):
    assert graph.degree(node) == first.degree(pair[0]) * second.degree(pair[1])
degrees = [degree for _, degree in graph.degree]
np.testing.assert_allclose(np.mean(degrees), np.mean([d for _, d in first.degree]) * 2, rtol=1e-06, atol=1e-12)
