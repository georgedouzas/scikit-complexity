"""Fractals of the complex quadratic map.

The module covers the Mandelbrot set, the filled Julia sets, and their inverse iteration.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC, sqrt

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, where
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from .types import Window

MANDELBROT_WINDOW: Window = (-2.2, 0.8, -1.2, 1.2)
JULIA_WINDOW: Window = (-1.6, 1.6, -1.2, 1.2)


class InverseJuliaPointElement(Element):
    """Points of the inverse iteration of `z -> z² + omega`, each with its point `z`.

    An `InverseJuliaInteraction` moves every point to a square root of `z - omega` drawn at random.

    Args:
        label:
            The label of the points.

        z:
            The initial point, one per member or shared.

        n_members:
            The number of points, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import InverseJuliaPointElement
        >>> InverseJuliaPointElement('point', z=0.5j).z
        0.5j
    """

    def __init__(self, label: str, *, z: object = 0.5, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.z = z


class InverseJuliaInteraction(Interaction):
    """Move of a point to a random square root of `z - omega`.

    The point moves to `+√(z - omega)` with probability `p` and to `-√(z - omega)` otherwise, with the principal square
    root, drawn anew at every step for every member of a bound group.

    Args:
        label:
            The label of the interaction.

        target:
            The points whose value `z` the interaction moves.

        omega:
            The constant of the quadratic map.

        p:
            The probability of the positive square root.

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import InverseJuliaInteraction
        >>> InverseJuliaInteraction('inverse', p=0.3).p
        0.3
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'points',
        omega: complex = 0.0,
        p: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega
        self.p = p

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the move to the square root drawn in the step as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        z = context.target.z
        root = sqrt(z - context.omega)
        self.laws_: list[BaseLaw] = [UpdateLaw(z, (2 * draw('branch', 'bernoulli', p=context.p) - 1) * root)]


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

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import QuadraticMapElement
        >>> QuadraticMapElement('point', z=0.25).z
        0.25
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

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import QuadraticMapInteraction
        >>> QuadraticMapInteraction('escape', c=0.25j, radius=3.0).c
        0.25j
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

    `simulate()` runs to time 100 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import MandelbrotSystem
        >>> system = MandelbrotSystem(shape=(3, 3), window=(-1, 1, -1, 1)).prepare().system_
        >>> system.get_params()['escape__c'][3:6].tolist()
        [(-1+0j), 0j, (1+0j)]
    """

    _horizon = np.arange(101.0)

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


class JuliaSystem(BaseSystem):
    """The filled Julia set of `z -> z^2 + c` (Dilão 2023 §5.5).

    The set holds the starting points whose orbit stays bounded.

    Every site holds one starting point `z` of the window and iterates the map with the same constant `c`, and `n`
    counts the steps the orbit stays within the escape radius. For `c` in the Mandelbrot set the filled Julia set is
    connected, and outside it the set breaks into dust. The system has the field `plane`, its orbits `plane.z`, and its
    escape times `plane.n`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        c:
            The constant of the map.

        shape:
            The number of sites along the imaginary and the real axis.

        window:
            The smallest and largest real part, then the smallest and largest imaginary part, of the starting points.

        radius:
            The escape radius, at least 2 and at least `|c|`, so escaped orbits never return.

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

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import JuliaSystem
        >>> JuliaSystem(c=0.0, shape=(3, 3), window=(-1, 1, -1, 1)).prepare().system_.elements[0].z[:3].tolist()
        [(-1+1j), 1j, (1+1j)]
    """

    _horizon = np.arange(101.0)

    _topics = ('fractal', 'complex', 'map', 'lattice', 'escape time')

    def __init__(
        self,
        *,
        c: complex = -0.8 + 0.156j,
        shape: Sequence[int] = (240, 320),
        window: Window = JULIA_WINDOW,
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
        self.c = c
        self.shape = shape
        self.window = window
        self.radius = radius

    def _build_system(self) -> System:
        """Return the system of the starting points of the window and their escape."""
        points = MandelbrotSystem._get_plane(self.shape, self.window)
        return MandelbrotSystem._get_escape_system(self.label, self.shape, points, complex(self.c), self.radius)


class InverseJuliaSystem(BaseSystem):
    """The random function system `z -> ±√(z - omega)`.

    Its points settle on the Julia set of `z² + omega`.

    At every step each point moves to the positive square root of `z - omega` with probability `p` and to the negative
    one otherwise (Dilão 2023, Exercise 5.8). Both branches invert the quadratic map `z -> z² + omega`, which repels its
    Julia set, so the inverse branches attract the points onto the Julia set, drawn by the chaos game with weights `p`
    and `1 - p`. For `omega = 0` the Julia set is the unit circle, and the default is Douady's rabbit. The system has
    the points `points.z`.

    `simulate()` runs to time 30 in frames 1 apart by default.

    Args:
        omega:
            The constant of the quadratic map.

        p:
            The probability of the positive square root.

        n_points:
            The number of points, started uniformly in the square of side 2 about the origin.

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
        - Barnsley 1988
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import InverseJuliaSystem
        >>> InverseJuliaSystem(omega=0.0, n_points=10, random_state=0).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(31.0)

    _topics = ('fractal', 'complex', 'iterated function system', 'random map', 'julia set')

    def __init__(
        self,
        *,
        omega: complex = -0.123 + 0.745j,
        p: float = 0.5,
        n_points: int = 5000,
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
        self.omega = omega
        self.p = p
        self.n_points = n_points

    def _build_system(self) -> System:
        """Return the system of the points and their random inverse map."""
        rng = check_random_state(self.random_state)
        start = rng.uniform(-1.0, 1.0, self.n_points) + 1j * rng.uniform(-1.0, 1.0, self.n_points)
        inverse = InverseJuliaInteraction('inverse', target='points', omega=complex(self.omega), p=self.p)
        return System(
            self.label,
            elements=[InverseJuliaPointElement('points', z=start, n_members=self.n_points)],
            interactions=[inverse],
        )
