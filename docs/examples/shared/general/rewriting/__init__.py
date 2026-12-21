"""Define the rewriting of words and tilings that several fields share.

A word grows by productions, as an L-system, and a patch of tiles grows by substitutions, as a fractal tiling. The
package brings the compiler, the solver, and the drawing of these systems.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.general.rewriting._errors import RewritingError
from shared.general.rewriting._geometry_visual import GeometryVisual
from shared.general.rewriting._patch import PatchElement
from shared.general.rewriting._production import ProductionLaw
from shared.general.rewriting._rewriting_interaction import RewritingInteraction
from shared.general.rewriting._rewriting_solver import RewritingSolver
from shared.general.rewriting._substitution import SubstitutionLaw
from shared.general.rewriting._word import WordElement

__all__: list[str] = [
    'GeometryVisual',
    'PatchElement',
    'ProductionLaw',
    'RewritingError',
    'RewritingInteraction',
    'RewritingSolver',
    'SubstitutionLaw',
    'WordElement',
]
