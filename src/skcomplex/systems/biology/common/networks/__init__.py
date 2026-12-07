"""Network realizations shared by the biology packages.

They cover weighted edges, infected hosts, degree classes, and Boolean nodes.
"""

from ._boolean_node import BooleanNodeElement
from ._degree_class_infection import DegreeClassInfectionInteraction
from ._edge_draw import EdgeDrawInteraction
from ._host import HostElement
from ._spreading import SpreadingInteraction
from ._weighted_edge import WeightedEdgeElement

__all__: list[str] = [
    'BooleanNodeElement',
    'DegreeClassInfectionInteraction',
    'EdgeDrawInteraction',
    'HostElement',
    'SpreadingInteraction',
    'WeightedEdgeElement',
]
