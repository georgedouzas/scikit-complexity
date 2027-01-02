"""Define the spaces members live on and the neighbourhoods laws read.

A space places the members of a group and says who neighbours whom, such as a lattice, a network, or a continuous box. A
neighbourhood picks the members a law reads around a member.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ._base import BaseNeighborhood, BaseSpace, CellSpace
from ._cell_complex import CellComplexSpace
from ._continuous import ContinuousSpace
from ._lattice import LatticeSpace
from ._neighborhood import Neighborhood
from ._network import NetworkSpace
from ._phase import PhaseSpace

__all__: list[str] = [
    'BaseNeighborhood',
    'BaseSpace',
    'CellComplexSpace',
    'CellSpace',
    'ContinuousSpace',
    'LatticeSpace',
    'Neighborhood',
    'NetworkSpace',
    'PhaseSpace',
]
