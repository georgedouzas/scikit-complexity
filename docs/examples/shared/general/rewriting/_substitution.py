"""Define the rule that replaces every tile of a prototile by placed pieces."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.general.rewriting._errors import RewritingError
from shared.general.rewriting._patch_structure import PLACEMENT_DEFAULTS
from shared.general.rewriting.types import Placement

PIECE_SIZE = 2
PLANE_DIMENSION = 2


@dataclass(frozen=True)
class Substitution:
    """A rule that replaces every tile of a prototile by smaller placed pieces.

    A prototile is a shape of tile. At every generation each tile of that shape is replaced by `pieces`, placed relative
    to the tile. An interaction that binds a patch sets its substitutions, and every generation applies all of them at
    once.

    Unlike `Production`, which rewrites symbols of a word, it rewrites tiles of the plane. Choose it when a tiling
    grows by inflation and subdivision.

    It appears in mathematics and materials science. The Penrose tiling grows by substitution, and quasicrystals have
    the order of such tilings.

    Args:
        prototile:
            The name of the prototile replaced.

        pieces:
            Pairs of a prototile name and the affine map from the parent tile's frame. The map is a dict of the
            keywords `scale`, `rotation` in degrees, `translation`, and `reflect` across the x axis, applied as a
            reflection, a rotation, a scale, and a translation, or of `matrix`, a homogeneous 3 by 3 matrix that
            replaces them. A missing keyword takes its default in `PLACEMENT_DEFAULTS`, and the scale, the rotation,
            and the translation can be expressions of the parameters of the element, evaluated at every generation.

    """

    prototile: str
    pieces: Sequence[tuple[str, Placement]]

    def _check(self) -> None:
        """Raise an error for a piece that is no pair of a name and a valid map.

        Raises:
            RewritingError:
                A piece is not a pair of a name and a dict, or its map is invalid.
        """
        owner = f'the pieces of the substitution of {self.prototile!r}'
        for piece in self.pieces:
            if not (isinstance(piece, tuple) and len(piece) == PIECE_SIZE and isinstance(piece[1], Mapping)):
                error_msg = f'A piece in {owner} is a prototile name and a dict of its map, not {piece!r}.'
                raise RewritingError(error_msg)
            self._check_placement(owner, piece[1])

    @staticmethod
    def _check_placement(owner: str, placement: Placement) -> None:
        """Raise an error for an affine map with an unknown key or a bad value.

        A bad value is a translation off the plane or a matrix that is not 3 by 3.

        Args:
            owner:
                The argument that holds the map, named in the error, such as `'the tiles of the patch 'cantor''`.

            placement:
                The keywords of the map.

        Raises:
            RewritingError:
                The map has an unknown key, its translation is not a point of the plane, or its matrix is not 3 by 3.
        """
        for key in placement:
            if key not in PLACEMENT_DEFAULTS:
                error_msg = (
                    f'Unknown key {key!r} in a map of {owner}. A map takes {", ".join(map(repr, PLACEMENT_DEFAULTS))}.'
                )
                raise RewritingError(error_msg)
        translation = placement.get('translation', PLACEMENT_DEFAULTS['translation'])
        if not isinstance(translation, Sequence) or len(translation) != PLANE_DIMENSION:
            error_msg = f'The key \'translation\' of a map of {owner} is a point of the plane, not {translation!r}.'
            raise RewritingError(error_msg)
        matrix = placement.get('matrix')
        if matrix is not None and np.shape(matrix) != (3, 3):
            error_msg = f'The key \'matrix\' of a map of {owner} is 3 by 3, but it has the shape {np.shape(matrix)}.'
            raise RewritingError(error_msg)

    @staticmethod
    def _evaluate(value: object, inputs: object) -> object:
        """Return a value with every symbol substituted by its input, a number when nothing symbolic is left."""
        values = inputs if isinstance(inputs, Mapping) else {}
        if isinstance(value, tuple | list):
            return type(value)(Substitution._evaluate(item, values) for item in value)
        if not isinstance(value, Expression):
            return value
        result = value.subs(**values)
        return float(result) if not result.variables() and result.is_real() else result

    def _get_value(self, inputs: object) -> object:
        """Return the pieces with their maps at given values.

        It gives the scale, the rotation, and the translation of their maps.

        Args:
            inputs:
                A mapping from the name of every symbol the maps read to its value.

        Returns:
            pieces:
                The name of every piece with the scale, the rotation, and the translation of its map.
        """
        values = [{**PLACEMENT_DEFAULTS, **placement} for _, placement in self.pieces]
        return [
            (name, self._evaluate((item['scale'], item['rotation'], tuple(item['translation'])), inputs))
            for (name, _), item in zip(self.pieces, values, strict=True)
        ]

    def rewrite(self, element: object, system: object) -> None:
        """Raise an error, since a rule rewrites the whole patch at once, as `RewritingCompiler` runs it.

        A `DynamicLaw` holds this method as its `update`, such as
        `DynamicLaw(target=s.get_value('word'), update=rule.rewrite)`, and `RewritingCompiler` reads the rule from it.

        Args:
            element:
                The patch the rule rewrites.

            system:
                The namespace of the system.

        Raises:
            RewritingError:
                Always, since only `RewritingCompiler` applies the rule.
        """
        error_msg = (
            f'{self!r} rewrites the whole patch at once, which RewritingCompiler runs, not {element!r} of '
            f'{system!r} one at a time.'
        )
        raise RewritingError(error_msg)
