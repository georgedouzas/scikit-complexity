"""Define the patch structure spec."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ....core.types import AnyArray
from ._base_structure_spec import BaseStructureSpec
from .types import Placement, Vertices

SEGMENT_VERTICES = 2
PLACEMENT_DEFAULTS: dict[str, Any] = {
    'scale': 1.0,
    'rotation': 0.0,
    'translation': (0.0, 0.0),
    'reflect': False,
    'matrix': None,
}


@dataclass(frozen=True)
class PatchStructureSpec(BaseStructureSpec):
    """A spec of a patch of tiles at one generation.

    Each tile is a prototile under a homogeneous affine matrix.

    Args:
        prototiles:
            The pairs of the name and the vertices of every prototile, indexed by code.

        codes:
            The prototile code of every tile.

        matrices:
            The placement of every tile, of shape `(t, 3, 3)`.

        generation:
            The generation.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.general.rewriting._patch_structure_spec import PatchStructureSpec
        >>> interval = ('interval', ((0, 0), (1, 0)))
        >>> patch = PatchStructureSpec((interval,), np.array([0]), np.eye(3)[None], 0)
        >>> patch.get_length()
        1.0
    """

    prototiles: tuple[tuple[str, Vertices], ...]
    codes: npt.NDArray[np.int64]
    matrices: npt.NDArray[np.float64]
    generation: int

    @property
    def parts(self) -> int:
        """Number of tiles."""
        return len(self.codes)

    @property
    def has_geometry(self) -> bool:
        """Whether the patch has a geometry.

        It always has one.
        """
        return True

    def count(self, name: str) -> int:
        """Return the number of tiles of a prototile.

        Args:
            name:
                The name of the prototile.

        Returns:
            count:
                The number of tiles.
        """
        codes = [index for index, (prototile, _) in enumerate(self.prototiles) if prototile == name]
        return int(np.count_nonzero(np.isin(self.codes, codes)))

    def get_vertices(self, code: int) -> AnyArray:
        """Return the vertices of the tiles of one prototile.

        Args:
            code:
                The code of the prototile.

        Returns:
            vertices:
                The array of shape `(t, k, 2)`.
        """
        points = np.asarray(self.prototiles[code][1], dtype=float)
        homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        matrices = self.matrices[self.codes == code]
        return np.einsum('tij,kj->tki', matrices, homogeneous)[..., :2]

    def get_segments(self) -> AnyArray:
        """Return the tiles of segment prototiles as segments.

        Returns:
            segments:
                The array of shape `(k, 2, 2)`.
        """
        parts = [self.get_vertices(code) for code in self._get_segment_codes()]
        return np.concatenate(parts) if parts else np.zeros((0, 2, 2))

    def get_polygons(self) -> AnyArray:
        """Return the tiles of polygon prototiles, one coordinate array per prototile.

        Returns:
            polygons:
                An object array of arrays of shape `(t, k, 2)`.
        """
        segments = self._get_segment_codes()
        parts = [self.get_vertices(code) for code in range(len(self.prototiles)) if code not in segments]
        result = np.empty(len(parts), dtype=object)
        result[:] = parts
        return result

    def _get_segment_codes(self) -> list[int]:
        """Return the codes of the prototiles that are segments, of two vertices."""
        return [code for code, (_, vertices) in enumerate(self.prototiles) if len(vertices) == SEGMENT_VERTICES]

    @staticmethod
    def _get_matrix_at(placement: Placement, values: Mapping[object, float]) -> npt.NDArray[np.float64]:
        """Return the homogeneous matrix of an affine map at values of its parameters.

        The map reflects across the x axis, rotates, scales, and translates, in this order, unless its `matrix` replaces
        these keywords.

        Args:
            placement:
                The keywords of the map, whose missing keys take their defaults in `PLACEMENT_DEFAULTS`.

            values:
                A mapping from parameter symbol to value, for the expressions of the map.

        Returns:
            matrix:
                The 3 by 3 matrix.
        """
        settings = {**PLACEMENT_DEFAULTS, **placement}
        if settings['matrix'] is not None:
            return np.asarray(settings['matrix'], dtype=float)
        scale, rotation, *translation = (
            float(item.subs(values)) if hasattr(item, 'subs') else float(item)
            for item in (settings['scale'], settings['rotation'], *settings['translation'])
        )
        angle = np.deg2rad(rotation)
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        reflection = np.diag([1.0, -1.0]) if settings['reflect'] else np.eye(2)
        matrix = np.eye(3)
        matrix[:2, :2] = scale * turn @ reflection
        matrix[:2, 2] = translation
        return matrix
