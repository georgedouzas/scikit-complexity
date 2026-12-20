"""Define the dynamical systems that the systems of several fields share.

States evolve by their equations, in continuous or discrete time, on the nodes of a graph, as fields on a lattice, or as
stocks that change through named flows.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.general.dynamics._annotated_element import AnnotatedElement
from shared.general.dynamics._dynamical import DynamicalSystem
from shared.general.dynamics._equation import EquationInteraction
from shared.general.dynamics._flow import FlowInteraction
from shared.general.dynamics._network_dynamical import NetworkDynamicalSystem
from shared.general.dynamics._reaction_diffusion import ReactionDiffusionSystem
from shared.general.dynamics._relaxation import RelaxationInteraction
from shared.general.dynamics._stock_flow import StockFlowSystem

__all__: list[str] = [
    'AnnotatedElement',
    'DynamicalSystem',
    'EquationInteraction',
    'FlowInteraction',
    'NetworkDynamicalSystem',
    'ReactionDiffusionSystem',
    'RelaxationInteraction',
    'StockFlowSystem',
]
