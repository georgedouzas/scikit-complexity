"""Define the element that holds tiles that substitutions replace in parallel."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np

from ....core.components.elements import Element, VisualSpec
from ....core.components.spaces import BaseSpace
from ....core.engine.compile import BaseCompiler
from ....core.errors import RewritingError
from . import _rewriting_compiler
from ._geometry_visual import GeometryVisual
from ._substitution import SubstitutionLaw
from .types import Placement, Vertices

PLANE_DIMENSION = 2
SEGMENT_VERTICES = 2


class PatchElement(Element):
    """An element that holds tiles that substitutions replace in parallel.

    A tile is a copy of a prototile, a basic shape, under an affine placement, a map that scales, rotates, and moves it.
    At each step every tile is replaced at once by the tiles that its `SubstitutionLaw` gives. An interaction that binds
    the patch sets these laws, such as a `RewritingInteraction`. The states of the patch are the count of each
    prototile and the number `size` of tiles.

    Unlike `WordElement`, which rewrites a string of symbols, it rewrites shapes in the plane. Choose it when a model
    grows a geometric pattern by substitution, such as a fractal or a tiling that never repeats.

    It appears in mathematics and physics. The Cantor set and the Sierpinski triangle are built by substitution, and
    Penrose tilings, which never repeat, model the atomic order of quasicrystals.

    Args:
        label:
            The name of the patch, such as `'cantor'`.

        tiles:
            Each tile at the start, as a pair of a prototile name and its placement, a dict of the keywords of an
            affine map as in the pieces of `SubstitutionLaw`, or `None` for the first prototile in place.

        prototiles:
            The basic shapes, a dict from the name of every prototile, which names its count state, to its vertices
            in the plane, two for a segment and at least three for a polygon, such as `{'interval': [(0, 0), (1, 0)]}`.

        filled:
            Whether the drawing fills the polygons as an image instead of drawing their outlines.

        max_size:
            The largest number of tiles one step may produce, which guards memory.

        bounds:
            The box `(xmin, ymin, xmax, ymax)` that the drawing shows, or `None` for the box of the initial tiles.

    Examples:
        Each step keeps the outer thirds of every interval, which builds the Cantor set.

        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.rewriting import PatchElement, RewritingInteraction, SubstitutionLaw
        >>> thirds = [{'scale': 1 / 3}, {'scale': 1 / 3, 'translation': (2 / 3, 0)}]
        >>> substitution = SubstitutionLaw('interval', [('interval', third) for third in thirds])
        >>> cantor = PatchElement('cantor', prototiles={'interval': [(0, 0), (1, 0)]})
        >>> removal = RewritingInteraction('removal', target='cantor', laws=[substitution])
        >>> trajectory = System(elements=[cantor], interactions=[removal]).prepare().simulate(until=3)
        >>> trajectory.get_values('cantor.size').tolist()
        [1.0, 2.0, 4.0, 8.0]
    """

    visual = VisualSpec(GeometryVisual)

    def __init__(
        self,
        label: str,
        tiles: Sequence[tuple[str, Placement]] | None = None,
        *,
        prototiles: Mapping[str, Vertices] | None = None,
        filled: bool = False,
        max_size: int = 10_000_000,
        bounds: Sequence[float] | None = None,
    ) -> None:
        super().__init__(label)
        self.tiles = tiles
        self.prototiles = prototiles
        self.filled = filled
        self.max_size = max_size
        self.bounds = bounds

    def _prepare(self, context: BaseSpace | None = None) -> None:
        """Check the prototiles and the tiles of the patch.

        Args:
            context:
                The space the element inherits from its system, which the element does not read.

        Raises:
            RewritingError:
                There are no prototiles, a prototile has fewer than two vertices in the plane, or a tile names an
                unknown prototile or has an invalid placement.
        """
        super()._prepare(context)
        if not isinstance(self.prototiles, Mapping) or not self.prototiles:
            error_msg = (
                f'The prototiles of the patch {self.label!r} are {self.prototiles!r}. Give a dict of at least one '
                'prototile.'
            )
            raise RewritingError(error_msg)
        for name, vertices in self.prototiles.items():
            points = np.asarray(vertices, dtype=float)
            if points.shape[1:] != (PLANE_DIMENSION,) or len(points) < SEGMENT_VERTICES:
                error_msg = (
                    f'The key {name!r} in the prototiles of the patch {self.label!r} needs at least two vertices in '
                    f'the plane, but got {vertices!r}.'
                )
                raise RewritingError(error_msg)
        for name, placement in self.tiles or ():
            if name not in self.prototiles:
                error_msg = f'The patch {self.label} has a tile of the unknown prototile {name!r}.'
                raise RewritingError(error_msg)
            if placement is not None:
                SubstitutionLaw._check_placement(f'the tiles of the patch {self.label!r}', placement)

    def _get_compiler(self) -> BaseCompiler:
        """Return the rewriting compiler, which compiles words and patches."""
        return _rewriting_compiler.RewritingCompiler()
