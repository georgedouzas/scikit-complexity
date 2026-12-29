"""Define laws, the equations and rules that change the values of elements.

A law says how values change or what they satisfy. `DynamicLaw(target=s.get_value('ball.x', order=2), rate=-9.81)` drops
a ball, and a `DynamicLaw` also gives the next value after a step, random jumps, and events. `StaticLaw` gives an
equation the compiler solves or an objective a solver minimises. Interactions return laws in `laws_`, and the compiler
turns them into a problem that a solver runs.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ._dynamic import DynamicLaw
from ._static import StaticLaw

__all__: list[str] = [
    'DynamicLaw',
    'StaticLaw',
]
