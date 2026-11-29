"""Define the rewriting of words and tilings that several fields share.

A word grows by productions, as an L-system, and a patch of tiles grows by substitutions, as a fractal tiling. The
package brings the compiler, the solver, and the drawing of these systems.
"""

from ._geometry_visual import GeometryVisual
from ._patch import PatchElement
from ._production import ProductionLaw
from ._rewriting_interaction import RewritingInteraction
from ._rewriting_solver import RewritingSolver
from ._substitution import SubstitutionLaw
from ._word import WordElement

__all__: list[str] = [
    'GeometryVisual',
    'PatchElement',
    'ProductionLaw',
    'RewritingInteraction',
    'RewritingSolver',
    'SubstitutionLaw',
    'WordElement',
]
