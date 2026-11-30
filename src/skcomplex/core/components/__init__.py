"""Define the components of a system and the frozen values they read.

An element holds values, such as `Element('ball', values={'x': 10.0, 'm': 1.0})`, an interaction reads them through its
roles and states its laws in `laws_` when it is prepared, a law is one equation or rule for one value, and a space
places the members of a group. The frozen values here name observables, tensors, and the other values components read.
"""

from ._entry import Entry
from ._matrix_group import MatrixGroup
from ._observable import Observable
from ._power_series import PowerSeries
from ._role_binding import RoleBinding
from ._subshift import Subshift
from ._tags import Tags
from ._tensor_entries import TensorEntries

__all__: list[str] = [
    'Entry',
    'MatrixGroup',
    'Observable',
    'PowerSeries',
    'RoleBinding',
    'Subshift',
    'Tags',
    'TensorEntries',
]
