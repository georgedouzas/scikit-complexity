"""Fractal systems of iterated function systems drawn by the chaos game."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, vector
from sage.modules.free_module_element import FreeModuleElement

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, where
from ....core.components.spaces import ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from .types import AffineMap

AFFINE_COEFFICIENTS = 6
SIERPINSKI_MAPS: tuple[AffineMap, ...] = (
    (0.5, 0.0, 0.0, 0.5, 0.0, 0.0),
    (0.5, 0.0, 0.0, 0.5, 0.5, 0.0),
    (0.5, 0.0, 0.0, 0.5, 0.25, 0.5),
)
PRESETS: dict[str, tuple[tuple[AffineMap, ...], tuple[float, ...]]] = {
    'sierpinski': (
        SIERPINSKI_MAPS,
        (1.0, 1.0, 1.0),
    ),
    'barnsley': (
        (
            (0.0, 0.0, 0.0, 0.16, 0.0, 0.0),
            (0.85, 0.04, -0.04, 0.85, 0.0, 1.6),
            (0.2, -0.26, 0.23, 0.22, 0.0, 1.6),
            (-0.15, 0.28, 0.26, 0.24, 0.0, 0.44),
        ),
        (0.01, 0.85, 0.07, 0.07),
    ),
}


class ChaosPointElement(Element):
    """Points of the plane, each with its position `p`.

    Args:
        label:
            The label of the points.

        p:
            The initial position, one row per point or shared.

        n_members:
            The number of points, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import ChaosPointElement
        >>> ChaosPointElement('point', p=(0.5, 0.5)).p
        (0.5, 0.5)
    """

    _visual = ('points', {'position': 'p', 'radius': 0.004, 'states': ()})

    def __init__(self, label: str, *, p: object = (0.0, 0.0), n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.p = p


class RandomAffineMapInteraction(Interaction):
    """Map of a point of the plane by one affine map of an iterated function system.

    The map is drawn anew at every step.

    Map `k` takes `(x, y)` to `(a x + b y + e, c x + d y + f)` for its coefficients `(a, b, c, d, e, f)`, and is drawn
    with a probability proportional to its weight, independently for every member of a bound group.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose position the map sets.

        state:
            The name of the vector state of the target that holds the position.

        maps:
            The coefficients `(a, b, c, d, e, f)` of every affine map.

        weights:
            The weight of every map.

    Raises:
        ValidationError:
            The number of weights differs from the number of maps, or a map does not have six coefficients.

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import RandomAffineMapInteraction
        >>> game = RandomAffineMapInteraction('game', target='points', maps=[(0.5, 0, 0, 0.5, 0, 0)], weights=[1.0])
        >>> game.maps
        [(0.5, 0, 0, 0.5, 0, 0)]
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'points',
        state: str = 'p',
        maps: Sequence[AffineMap] = SIERPINSKI_MAPS,
        weights: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.maps = maps
        self.weights = weights

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The number of weights differs from the number of maps, or a map does not have six coefficients.
        """
        super()._check()
        if len(self.maps) != len(self.weights) or any(len(item) != AFFINE_COEFFICIENTS for item in self.maps):
            error_msg = (
                f'The random affine map {self.label!r} takes one weight per map and six coefficients per map, but got '
                f'{len(self.maps)} maps and {len(self.weights)} weights.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the image of the position by the drawn map as the law.

        The weights must match the maps, and every map must have six coefficients.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        position = getattr(context.target, self.state)
        self.laws_: list[BaseLaw] = [UpdateLaw(position, self._get_image(context))]

    def _get_image(self, namespace: SimpleNamespace) -> FreeModuleElement:
        """Return the image of the position by the map drawn among the maps."""
        chosen = draw('map', 'categorical', weights=list(self.weights))
        position = getattr(namespace.target, self.state)
        x, y = position[0], position[1]
        images: list[tuple[Expression, Expression]] = [
            (a * x + b * y + e, c * x + d * y + f) for a, b, c, d, e, f in self.maps
        ]
        new_x, new_y = SR(images[-1][0]), SR(images[-1][1])
        for index in range(len(images) - 2, -1, -1):
            new_x = where(chosen == index, images[index][0], new_x)
            new_y = where(chosen == index, images[index][1], new_y)
        return vector(SR, [new_x, new_y])


class ChaosGameSystem(BaseSystem):
    """Points that draw the attractor of an iterated function system by the chaos game.

    At every step each point moves by one of the affine maps of the system, drawn with probabilities proportional to the
    weights. The maps contract, so after a few steps the cloud of points covers the attractor, the unique compact set
    that the union of the maps leaves unchanged. The Sierpiński triangle of three maps of ratio 1/2 has the box-counting
    dimension `log 3 / log 2`, and the Barnsley fern is the attractor of four maps. The system has the positions
    `points.p`.

    `simulate()` runs to time 30 in frames 1 apart by default.

    Args:
        preset:
            `'sierpinski'` or `'barnsley'`, used when `maps` is `None`.

        maps:
            The coefficients `(a, b, c, d, e, f)` of every map `(x, y) -> (a x + b y + e, c x + d y + f)`, or `None` for
            the preset.

        weights:
            The weight of every map, or `None` for the weights of the preset, or equal weights for given maps.

        n_points:
            The number of points, started uniformly in the unit square.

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

    Raises:
        ValidationError:
            The preset is unknown.

    References:
        - Barnsley 1988
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import ChaosGameSystem
        >>> len(ChaosGameSystem(preset='barnsley', n_points=10, random_state=0).prepare().system_.interactions[0].maps)
        4
    """

    _horizon = np.arange(31.0)

    _topics = ('fractal', 'iterated function system', 'chaos game', 'discrete map')

    def __init__(
        self,
        *,
        preset: str = 'sierpinski',
        maps: Sequence[AffineMap] | None = None,
        weights: Sequence[float] | None = None,
        n_points: int = 20000,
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
        self.preset = preset
        self.maps = maps
        self.weights = weights
        self.n_points = n_points

    def _build_system(self) -> System:
        """Return the system of the points and the maps that move them.

        Returns:
            system:
                The system of the points and the maps that move them.

        Raises:
            ValidationError:
                The preset is unknown.
        """
        if self.maps is None and self.preset not in PRESETS:
            error_msg = f'Unknown chaos game preset {self.preset!r}. Use one of {", ".join(PRESETS)}, or give the maps.'
            raise ValidationError(error_msg)
        chosen_maps, preset_weights = (
            PRESETS[self.preset] if self.maps is None else (self.maps, (1.0,) * len(self.maps))
        )
        weights = self.weights if self.weights is not None else preset_weights
        starts = check_random_state(self.random_state).random((self.n_points, 2))
        game = RandomAffineMapInteraction(
            'game',
            target='points',
            maps=tuple(map(tuple, chosen_maps)),
            weights=tuple(weights),
        )
        return System(
            self.label,
            elements=[ChaosPointElement('points', p=starts, n_members=self.n_points)],
            interactions=[game],
            space=ContinuousSpace(n_dim=2),
        )
