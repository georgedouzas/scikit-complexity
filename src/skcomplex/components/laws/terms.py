"""Define the terms that the two laws lower into, which the compiler reads.

A `DynamicLaw` or a `StaticLaw` lowers itself into one term per field it uses, such as a `RateTerm` for a `rate` or a
`JumpTerm` for a jump. Users write the two laws and never these terms. The compiler, the solvers, and the analyses read
them, so the module is internal and the package `laws` does not export it.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ...enums import TopologyKind
from ._base import REQUEST_PARAMS, BaseTerm
from ._constraint import ConstraintTerm
from ._dissipator import DissipatorTerm
from ._event import EventTerm
from ._generator import GeneratorTerm
from ._jump import JumpTerm
from ._noise import NoiseTerm
from ._objective import ObjectiveTerm
from ._rate import RateTerm
from ._update import UpdateTerm

__all__: list[str] = [
    'REQUEST_PARAMS',
    'BaseTerm',
    'ConstraintTerm',
    'DissipatorTerm',
    'EventTerm',
    'GeneratorTerm',
    'JumpTerm',
    'NoiseTerm',
    'ObjectiveTerm',
    'RateTerm',
    'TopologyKind',
    'UpdateTerm',
]
