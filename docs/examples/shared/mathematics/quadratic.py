"""Define the types of the fractals.

The types are the affine maps of a chaos game and the windows of a quadratic map.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role

type Window = tuple[float, float, float, float]


MANDELBROT_WINDOW: Window = (-2.2, 0.8, -1.2, 1.2)


class QuadraticMapElement(Element):
    """Points of the complex quadratic map `z' = z^2 + c`, each with a count `n` of its steps.

    A `QuadraticMapInteraction` iterates the points while they stay within the escape radius.

    Args:
        label:
            The label of the element.

        z:
            The initial point.

        n:
            The initial number of steps within the escape radius.

        space:
            The space with one point per site, or `None` for one point.
    """

    _visual = ('image', {'states': ('n',), 'low': 0.0})

    def __init__(
        self,
        label: str,
        *,
        z: object = 0.0,
        n: int = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.z = z
        self.n = n


class QuadraticMapInteraction(Interaction):
    """Iteration of `z' = z^2 + c` with a count of the steps within the escape radius.

    The point stays once `|z|` exceeds the escape radius, and the count `n` stops at its escape time.

    Args:
        label:
            The label of the interaction.

        target:
            The points whose values `z` and `n` the map sets.

        c:
            The constant of the map at every point, or one constant for every point.

        radius:
            The escape radius.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'plane',
        c: Annotated[npt.ArrayLike, PerMember('target'), CC] = 0.0,
        radius: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.c = c
        self.radius = radius

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next point and the next count as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        z, n, c = context.target.z, context.target.n, context.c
        inside = abs(z) <= context.radius
        self.laws_: list[BaseLaw] = [
            UpdateLaw(z, where(inside, z**2 + c, z)),
            UpdateLaw(n, n + where(inside, 1, 0)),
        ]


class MandelbrotSystem(BaseSystem):
    """The Mandelbrot set (Dilão 2023 §5.5).

    The set holds the points `c` whose orbit of `z -> z^2 + c` from 0 stays bounded.

    Every site holds one point `c` of the window and iterates the map, and `n` counts the steps the orbit stays within
    the escape radius. The points of the set never escape, so their count grows with every step, while the count of an
    escaped point stops at its escape time and colors the bands around the set. The system has the field `plane`, its
    orbits `plane.z`, and its escape times `plane.n`.

    Args:
        shape:
            The number of sites along the imaginary and the real axis.

        window:
            The smallest and largest real part, then the smallest and largest imaginary part, of the points.

        radius:
            The escape radius, 2 for the quadratic map.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Dilão 2023
    """

    _topics = ('fractal', 'complex', 'map', 'lattice', 'escape time')

    @staticmethod
    def _get_plane(shape: Sequence[int], window: Window) -> npt.NDArray[np.complex128]:
        """Return the complex points of a lattice over a window.

        The real part runs along columns and the imaginary part up.
        """
        rows, columns = (int(item) for item in shape)
        left, right, bottom, top = window
        real = np.linspace(left, right, columns)
        imaginary = np.linspace(top, bottom, rows)
        return real[np.newaxis, :] + 1j * imaginary[:, np.newaxis]

    @staticmethod
    def _get_escape_system(
        label: str,
        shape: Sequence[int],
        z: npt.NDArray[np.complex128] | complex,
        c: npt.NDArray[np.complex128] | complex,
        radius: float,
    ) -> System:
        """Return the system of the quadratic map over a lattice.

        The system comes from the initial points and the constants, given as arrays of the shape of the lattice or as
        one shared value, and read row by row as one value per site.
        """
        space = LatticeSpace(tuple(int(item) for item in shape))
        z, c = (np.ravel(value) if isinstance(value, np.ndarray) else value for value in (z, c))
        return System(
            label,
            elements=[QuadraticMapElement('plane', z=z, space=space)],
            interactions=[QuadraticMapInteraction('escape', target='plane', c=c, radius=radius)],
        )

    def __init__(
        self,
        *,
        shape: Sequence[int] = (240, 300),
        window: Window = MANDELBROT_WINDOW,
        radius: float = 2.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.window = window
        self.radius = radius

    def _build_system(self) -> System:
        """Return the system of the points of the window and their escape."""
        points = MandelbrotSystem._get_plane(self.shape, self.window)
        return MandelbrotSystem._get_escape_system(
            self.label,
            self.shape,
            np.zeros_like(points),
            points,
            self.radius,
        )


__all__: list[str] = [
    'MANDELBROT_WINDOW',
    'MandelbrotSystem',
    'QuadraticMapElement',
    'QuadraticMapInteraction',
    'Window',
]
