"""Traffic systems: cars on roads."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import ZZ, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import where
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state


class RoadElement(Element):
    """Cell of the Nagel-Schreckenberg road.

    It holds the velocity of the car on it, or -1 when it is empty. The local rules of the road make cars accelerate by
    one up to the largest velocity, brake to the gap ahead, slow down by one at random, and move forward by their
    velocity, every step.

    Args:
        label:
            The label of the cell or the lattice group.

        velocity:
            The initial velocity, or -1 for an empty cell.

        space:
            The lattice of the cells of the road, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import RoadElement
        >>> RoadElement('cell').velocity
        -1
    """

    def __init__(
        self,
        label: str,
        *,
        velocity: Annotated[object, ZZ] = -1,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.velocity = velocity


class NagelSchreckenbergInteraction(Interaction):
    """Driving rules of the Nagel-Schreckenberg road: accelerate, brake, slow down, and move.

    Every step, a car accelerates by one up to `vmax`, brakes to the gap ahead, slows down by one with the probability
    `slowdown`, and then moves forward by its velocity. Both rules read the ordered cells ahead or behind
    up to `vmax` cells away. The movement records every jam as a `jam` event, the stopped cars connected in space and
    time after the cars move, which a jam follows as it moves back one cell per step.

    Args:
        label:
            The label of the interaction.

        target:
            The cells of the road whose state `velocity` the rules update.

        slowdown:
            The probability of random braking.

        vmax:
            The largest velocity, in cells per step.

    Examples:
        >>> from skcomplex.systems.engineering.traffic import NagelSchreckenbergInteraction
        >>> NagelSchreckenbergInteraction('driving', target='road', vmax=3).vmax
        3
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'road',
        vmax: int = 5,
        slowdown: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.vmax = vmax
        self.slowdown = slowdown

    @staticmethod
    def _accelerate(velocity: Array, *ahead: Array, slowdown: Array | float, random: Array, **kwargs: object) -> Array:
        """Return the velocities after the cars accelerate, brake, and slow down at random.

        The cars brake to the gap ahead.
        """
        vmax = len(ahead)
        gap = np.full(velocity.shape, float(vmax))
        for distance in range(vmax, 0, -1):
            gap = np.where(ahead[distance - 1] >= 0, distance - 1, gap)
        following = np.minimum(np.minimum(velocity + 1, vmax), gap)
        following = np.where(random < slowdown, np.maximum(following - 1, 0), following)
        return np.where(velocity >= 0, following, -1.0)

    @staticmethod
    def _move(*behind: Array, **kwargs: object) -> Array:
        """Return the velocities after every car moves forward by its velocity."""
        following = np.full(behind[0].shape, -1.0)
        for distance, velocity in enumerate(behind):
            following = np.where(velocity == distance, velocity, following)
        return following

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration and the movement of the cars as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        velocity = context.target.velocity
        ahead = Neighborhood('lattice', {'offsets': tuple((distance,) for distance in range(self.vmax + 1))})
        behind = Neighborhood('lattice', {'offsets': tuple((-distance,) for distance in range(self.vmax + 1))})
        self.laws_: list[BaseLaw] = [
            UpdateLaw(velocity, self._accelerate, neighborhood=ahead, label='acceleration', stochastic=True),
            UpdateLaw(velocity, self._move, neighborhood=behind, activity=where(velocity == 0, 1, 0), label='jam'),
        ]


class NagelSchreckenbergSystem(BaseSystem):
    """The Nagel-Schreckenberg traffic system on a ring road.

    Jams emerge above a critical density. Every jam is recorded as a `jam` event, the stopped cars connected in space
    and time, with its size, the number of stopped car steps, its duration, its area, the number of cells it covers, and
    its profile, the stopped cars of every step. A jam still standing when the run ends is left out. The system has the
    velocities `road.velocity`, -1 on empty cells.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        length:
            The number of cells of the road.

        density:
            The fraction of cells with a car.

        slowdown:
            The probability of random braking.

        vmax:
            The largest velocity.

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
        - Nagel and Schreckenberg 1992
        - Charbonneau 2017

    Examples:
        >>> from skcomplex.systems.engineering.traffic import NagelSchreckenbergSystem
        >>> system = NagelSchreckenbergSystem(length=100, density=0.1, random_state=0).prepare().system_
        >>> int((system.elements[0].velocity >= 0).sum())
        10
        >>> trajectory = (
        ...     NagelSchreckenbergSystem(length=200, density=0.3, random_state=0).prepare().simulate(horizon=50)
        ... )
        >>> {event.label for event in trajectory.events}
        {'jam'}
    """

    _horizon = np.arange(201.0)

    _topics = ('lattice', 'traffic', 'jams', 'stochastic')

    def __init__(
        self,
        *,
        length: int = 1000,
        density: float = 0.2,
        slowdown: float = 0.3,
        vmax: int = 5,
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
        self.length = length
        self.density = density
        self.slowdown = slowdown
        self.vmax = vmax

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        velocity = np.full(self.length, -1.0)
        velocity[rng.choice(self.length, size=round(self.density * self.length), replace=False)] = 0.0
        road = RoadElement('road', velocity=velocity, space=LatticeSpace(self.length))
        return System(
            self.label,
            elements=[road],
            interactions=[
                NagelSchreckenbergInteraction('driving', target='road', vmax=self.vmax, slowdown=self.slowdown),
            ],
        )
