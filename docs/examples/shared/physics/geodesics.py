"""Geodesic systems.

Test particles and light rays fall freely around a static or a spinning mass.

`EQUATOR` holds the polar angle of the equatorial plane, where the orbits stay. `GEODESIC_SOLVER` holds the adaptive
solver that keeps the conserved energy, angular momentum, and norm of a geodesic to high accuracy.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import QQ, SR, Expression, matrix, sin
from sage.structure.element import Matrix

from shared.physics.relativity import SpacetimeSpace
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.core.errors import ValidationError

R_INDEX = 1
PHI_INDEX = 3
EQUATOR = math.pi / 2
GEODESIC_SOLVER = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-10)


def _get_equatorial_position(x: npt.NDArray[np.float64], **_: float) -> list[list[float]]:
    """Return the equatorial position `(r cos phi, r sin phi)` of a particle."""
    return [[x[R_INDEX] * np.cos(x[PHI_INDEX]), x[R_INDEX] * np.sin(x[PHI_INDEX])]]


def _get_central_mass(**_: float) -> list[list[float]]:
    """Return the position of the central mass at the origin."""
    return [[0.0, 0.0]]


class GeodesicParticleElement(Element):
    """Test particle at the spacetime position `x = (t, r, theta, phi)` near a mass.

    The mass is central, and the particle has its four-velocity.

    The position is a vector in the Schwarzschild or Boyer-Lindquist coordinates of the space, and its derivative `x'`
    is the four-velocity, the derivative of the position by the proper time of a massive particle or by the affine
    parameter of a light ray. The particle is drawn in the equatorial plane, at `(r cos phi, r sin phi)`.

    Args:
        label:
            The label of the particle.

        x:
            The initial position `(t, r, theta, phi)`.

        values:
            Further values by name, such as the initial four-velocity `x'`, or `None`.
    """

    _visual = (
        'bodies',
        {
            'positions': _get_equatorial_position,
            'trail': None,
            'marks': _get_central_mass,
        },
    )

    def __init__(
        self,
        label: str,
        x: npt.ArrayLike = (0.0, 0.0, 0.0, 0.0),
        *,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.x = x


class SchwarzschildSpace(SpacetimeSpace):
    """Spacetime outside a static, spherical mass `M`, the Schwarzschild metric.

    The metric is in units with `G = c = 1`.

    The line element in the coordinates `(t, r, theta, phi)` is
    `ds² = -(1 - 2M/r) dt² + dr² / (1 - 2M/r) + r² (dθ² + sin²θ dφ²)`, with the horizon at `r = 2M`. The mass enters
    the metric as an exact rational, which keeps the symbolic derivation fast.

    Args:
        mass:
            The mass `M`.

        curvature:
            Whether `prepare` derives the curvature tensors besides the Christoffel symbols.

        label:
            The label of the space in its system.

    Raises:
        ValidationError:
            The mass is not positive.
    """

    def __init__(self, mass: float = 1.0, *, curvature: bool = False, label: str = 'space') -> None:
        super().__init__(curvature=curvature, label=label)
        self.mass = mass

    def _get_coordinates(self) -> tuple[Expression, ...]:
        """Return the coordinates `(t, r, theta, phi)`."""
        return tuple(SR.var(name) for name in ('t', 'r', 'theta', 'phi'))

    def _get_metric(self) -> Matrix:
        """Return the Schwarzschild metric of the mass.

        Returns:
            metric:
                The metric in the coordinates `(t, r, theta, phi)`.

        Raises:
            ValidationError:
                The mass is not positive.
        """
        if not self.mass > 0:
            error_msg = f'The mass of {type(self).__name__} is {self.mass!r}. Give a positive mass.'
            raise ValidationError(error_msg)
        _, r, theta, _ = self._get_coordinates()
        lapse = 1 - 2 * QQ(self.mass) / r
        return matrix(SR, 4, 4, {(0, 0): -lapse, (1, 1): 1 / lapse, (2, 2): r**2, (3, 3): r**2 * sin(theta) ** 2})
