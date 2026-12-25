"""Define laws, the equations and rules that change the values of elements.

A law says how values change or what they satisfy. `DynamicLaw(target=s.ball.x.diff(s.t, 2), rate=-s.g)` drops a
ball, and a `DynamicLaw` also gives the next value after a step, random jumps, and events. `StaticLaw` gives an equation
the compiler solves or an objective a solver minimises. Interactions return laws in `laws_`, and the compiler
turns them into a problem that a solver runs.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ._base import BaseTerm
from ._constraint import ConstraintLaw
from ._dissipator import DissipatorLaw
from ._dynamic import DynamicLaw
from ._event import EventLaw
from ._generator import GeneratorLaw
from ._jump import JumpLaw
from ._noise import NoiseLaw
from ._objective import ObjectiveLaw
from ._rate import RateLaw
from ._static import StaticLaw
from ._update import UpdateLaw

__all__: list[str] = [
    'BaseTerm',
    'ConstraintLaw',
    'DissipatorLaw',
    'DynamicLaw',
    'EventLaw',
    'GeneratorLaw',
    'JumpLaw',
    'NoiseLaw',
    'ObjectiveLaw',
    'RateLaw',
    'StaticLaw',
    'UpdateLaw',
]
