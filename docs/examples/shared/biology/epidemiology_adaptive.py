"""The parts that the gallery scripts of epidemics on adaptive and temporal networks share.

They are the edges that carry the contacts and the random network of the hosts.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import networkx as nx
import numpy as np

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import NetworkSpace


class ContactEdgeElement(Element):
    """Contact between two hosts, hidden from the drawing."""

    _visual = ('sites', {'states': []})


def get_random_network(n: int, k: float, seed: int | np.random.Generator | None) -> NetworkSpace:
    """Return an Erdős-Rényi network of `n` nodes with mean degree `k`."""
    return NetworkSpace(nx.gnp_random_graph(n, k / (n - 1), seed=seed))
