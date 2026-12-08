"""Leadership in animal groups.

A few informed individuals steer a Couzin shoal.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ...general.agents import MovementInteraction
from ._zones import ZoneCouplingInteraction

COUZIN_LEADERSHIP_SOLVER = MesaSolver(phases={'turn': {'activation': 'synchronous'}, 'swim': {}})


class ShoalMemberView(AgentViewProtocol, Protocol):
    """View of a member of a shoal, with its states and values as attributes.

    The rules of `ShoalMemberElement` read them with checked types.
    """

    x: float
    y: float
    vx: float
    vy: float
    deviation: float


class ShoalMemberElement(Element):
    """Fish of a Couzin shoal that avoids close neighbours and follows farther ones.

    The turn holds whether it knows a preferred direction.

    Every step `SchoolingInteraction` turns a fish toward its desired direction by at most `max_turn`. When neighbours
    lie within the zone of repulsion `alpha`, it points away from them. Otherwise it points toward the neighbours
    within the zone of interaction `rho` and along their headings and its own. An informed fish adds its preferred
    direction with the weight `omega` of the turn, while a naive fish adds none. It then draws a Gaussian angular noise
    `deviation` of standard deviation `noise`, and `SwimmingInteraction` turns it by the noise and moves it at the
    speed `speed`.

    Args:
        label:
            The label of the fish or the group.

        vx:
            The horizontal component of the unit heading.

        vy:
            The vertical component of the unit heading.

        deviation:
            The angular noise of the last turn.

        values:
            Further values by name, such as the coordinates `x` and `y` of the fish on the torus.

        n_members:
            The number of fish, or `None` for one.

        space:
            The torus the fish swim on, whose axes `x` and `y` place them, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import ShoalMemberElement
        >>> ShoalMemberElement('shoal', values={'x': 5.0, 'y': 5.0}, n_members=10).n_members
        10
    """

    def __init__(
        self,
        label: str,
        *,
        vx: object = 1.0,
        vy: object = 0.0,
        deviation: object = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.vx = vx
        self.vy = vy
        self.deviation = deviation


class SchoolingInteraction(ZoneCouplingInteraction):
    """Couzin's turn of every fish toward a desired direction, by at most `max_turn`.

    Zones around the fish set the desired direction.

    When neighbours lie within the zone of repulsion `alpha`, the desired direction points away from them, and
    repulsion overrides the other zones. Otherwise it points toward the neighbours within the zone of interaction `rho`
    and along their headings and the fish's own, and an informed fish adds its preferred direction with the weight
    `omega`. A fish with no neighbour keeps its heading. Offsets are the shortest ones on the torus of side `side`. It
    is the agent form of coupling over two radii of different priorities, with a clamp of the turn.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of fish.

        alpha:
            The radius of the zone of repulsion.

        rho:
            The radius of the zone of interaction.

        max_turn:
            The largest turning angle per step.

        preferred:
            The angle of the preferred direction of the informed fish.

        omega:
            The weight of the preferred direction for an informed fish.

        side:
            The side of the square torus.

        phase:
            The phase of the step the turn runs in, or `None` for the default phase.

        informed:
            Whether every fish knows the preferred direction, 1 or 0.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import SchoolingInteraction
        >>> [radius[0] for radius in SchoolingInteraction('schooling', target='shoal').radii]
        ['alpha', 'rho', 'rho']
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.open(0, oo)] = 1.0,
        rho: Annotated[float, RealSet.open(0, oo)] = 6.0,
        max_turn: Annotated[float, RealSet.open(0, oo)] = 0.4,
        preferred: float = 0.0,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        side: Annotated[float, RealSet.open(0, oo)] = 100.0,
        phase: str | None = None,
        informed: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(
            label,
            target=target,
            write=('vx', 'vy'),
            combine=self._get_desired,
            radii=(
                ('alpha', self._get_repulsion, 'sum', 1),
                ('rho', self._get_attraction, 'sum', 0),
                ('rho', self._get_alignment, 'sum', 0),
            ),
            max_angle='max_turn',
            phase=phase,
        )
        self.alpha = alpha
        self.rho = rho
        self.max_turn = max_turn
        self.preferred = preferred
        self.omega = omega
        self.side = side
        self.informed = informed

    @staticmethod
    def _get_unit(vector: Array) -> Array:
        """Return a vector scaled to unit length, or the vector itself when it is zero."""
        norm = float(np.hypot(*vector))
        return vector / norm if norm > 0 else vector

    def _get_direction(self, agent: ShoalMemberView, other: ShoalMemberView, system: SystemView) -> Array:
        """Return the unit direction from a fish to another.

        It lies along the shortest offset on the torus.
        """
        side = system.get_parameter('side')
        offset = np.asarray(other.location, dtype=float) - np.asarray(agent.location, dtype=float)
        return self._get_unit((offset + side / 2) % side - side / 2)

    def _get_repulsion(self, agent: ShoalMemberView, other: ShoalMemberView, system: SystemView) -> Array:
        """Return the direction away from a close neighbour."""
        return -self._get_direction(agent, other, system)

    def _get_attraction(self, agent: ShoalMemberView, other: ShoalMemberView, system: SystemView) -> Array:
        """Return the direction toward a neighbour."""
        return self._get_direction(agent, other, system)

    @staticmethod
    def _get_alignment(agent: ShoalMemberView, other: ShoalMemberView, system: SystemView) -> Array:
        """Return the heading of a neighbour."""
        return np.array([other.vx, other.vy])

    def _get_desired(
        self,
        agent: AgentViewProtocol,
        system: SystemViewProtocol,
        reduction: Array | None,
        priority: int | None,
    ) -> Array:
        """Return the desired direction of a fish.

        It comes from repulsion, or from attraction, alignment, and the preferred direction.
        """
        fish = cast(ShoalMemberView, agent)
        heading = np.array([fish.vx, fish.vy])
        if reduction is None:
            return heading
        if priority == 1:
            desired = self._get_unit(reduction)
        else:
            preferred = system.get_parameter('preferred')
            goal = np.array([math.cos(preferred), math.sin(preferred)])
            pull = system.get_parameter('informed', fish) * system.get_parameter('omega')
            desired = self._get_unit(self._get_unit(heading + reduction) + pull * goal)
        return desired if float(np.hypot(*desired)) > 0 else heading


class SwimmingInteraction(MovementInteraction):
    """Swim of every fish by `speed` along its heading.

    The heading is turned first by its angular noise `deviation`.

    The heading `(vx, vy)` stays a unit vector, and the fish moves on the torus of side `side`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of fish.

        speed:
            The distance a fish swims per step.

        side:
            The side of the square torus.

        probability:
            The probability that a fish swims in a step.

        phase:
            The phase of the step the swim runs in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import SwimmingInteraction
        >>> SwimmingInteraction('swimming', target='shoal', phase='swim').phase
        'swim'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        speed: Annotated[float, RealSet.open(0, oo)] = 0.3,
        side: Annotated[float, RealSet.open(0, oo)] = 100.0,
        probability: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(
            label,
            target=target,
            step=self._swim,
            probability=probability,
            schedule='member',
            phase=phase,
        )
        self.speed = speed
        self.side = side

    @staticmethod
    def _swim(agent: AgentViewProtocol, system: SystemViewProtocol) -> tuple[float, ...]:
        """Turn the heading of a fish by its angular noise and return its new position.

        The position is the one after one swim.
        """
        fish = cast(ShoalMemberView, agent)
        angle = math.atan2(fish.vy, fish.vx) + fish.deviation
        fish.vx, fish.vy = math.cos(angle), math.sin(angle)
        step = system.get_parameter('speed') * np.array([fish.vx, fish.vy])
        position = np.asarray(fish.location, dtype=float) + step
        return tuple(float(item) for item in np.mod(position, system.get_parameter('side')))


class CouzinLeadershipSystem(BaseSystem):
    """The Couzin shoal, in which a small informed minority leads a group.

    The group does not know who is informed.

    The fish start in a disk of radius 5 at the center of a torus with random headings, and a fraction `informed` of
    them prefers the direction at the angle `preferred` with the weight `omega`. Repulsion, attraction, and alignment
    keep the shoal together, and the informed fish pull its mean heading toward their direction. The accuracy, the
    closeness of the group's heading to the preferred direction, grows with the size of the minority, and a minority of
    about 10% already steers a group of 50. The system has the group `shoal`, the unit headings `vx` and `vy` of its
    fish, while the turn `schooling` holds whether each is `informed` and the weight `omega`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        n_fish:
            The number of fish.

        informed:
            The fraction of informed fish.

        omega:
            The weight of the preferred direction of the informed fish.

        preferred:
            The angle of the preferred direction.

        side:
            The side of the square torus.

        alpha:
            The radius of the zone of repulsion.

        rho:
            The radius of the zone of interaction.

        max_turn:
            The largest turning angle per step.

        speed:
            The distance a fish swims per step.

        noise:
            The standard deviation of the angular noise.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and headings.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Couzin et al. 2005
        - Mihailović et al. 2023

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import CouzinLeadershipSystem
        >>> system = CouzinLeadershipSystem(n_fish=20, informed=0.2, random_state=0)
        >>> int(sum(system.prepare().system_.get_params()['schooling__informed']))
        4
    """

    _horizon = np.arange(301.0)

    _topics = ('agents', 'schooling', 'leadership', 'collective decision', 'continuous space')

    def __init__(
        self,
        *,
        n_fish: int = 50,
        informed: float = 0.1,
        omega: float = 0.5,
        preferred: float = 0.0,
        side: float = 100.0,
        alpha: Annotated[float, RealSet.open(0, oo)] = 1.0,
        rho: Annotated[float, RealSet.open(0, oo)] = 6.0,
        max_turn: Annotated[float, RealSet.open(0, oo)] = 0.4,
        speed: Annotated[float, RealSet.open(0, oo)] = 0.3,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = COUZIN_LEADERSHIP_SOLVER,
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
        self.n_fish = n_fish
        self.informed = informed
        self.omega = omega
        self.preferred = preferred
        self.side = side
        self.alpha = alpha
        self.rho = rho
        self.max_turn = max_turn
        self.speed = speed
        self.noise = noise

    @staticmethod
    def _draw_deviation(agent: ShoalMemberView, system: SystemView) -> float:
        """Return a Gaussian angular noise of the turn of a fish.

        The noise has the standard deviation `noise` of the deviation.
        """
        return float(system.random_state.normal(0.0, system.get_parameter('noise')))

    def _build_system(self) -> System:
        """Return the system of the Couzin shoal."""
        rng = check_random_state(self.random_state)
        radius = 5.0 * np.sqrt(rng.uniform(0.0, 1.0, self.n_fish))
        place = rng.uniform(0.0, 2 * math.pi, self.n_fish)
        headings = rng.uniform(0.0, 2 * math.pi, self.n_fish)
        informed = np.zeros(self.n_fish)
        informed[: round(self.informed * self.n_fish)] = 1.0
        locations = self.side / 2 + np.column_stack([radius * np.cos(place), radius * np.sin(place)])
        shoal = ShoalMemberElement(
            'shoal',
            vx=np.cos(headings),
            vy=np.sin(headings),
            values={'x': locations[:, 0], 'y': locations[:, 1]},
            n_members=self.n_fish,
            space=ContinuousSpace(extent=(self.side, self.side), boundary='periodic'),
        )
        return System(
            self.label,
            elements=[shoal],
            interactions=[
                SchoolingInteraction(
                    'schooling',
                    target='shoal',
                    alpha=self.alpha,
                    rho=self.rho,
                    max_turn=self.max_turn,
                    preferred=self.preferred,
                    omega=self.omega,
                    side=self.side,
                    phase='turn',
                    informed=informed,
                ),
                Interaction(
                    'deviation',
                    roles={'target': 'shoal'},
                    laws=lambda s: [
                        UpdateLaw(
                            s.target,
                            lambda agent, system: setattr(
                                agent,
                                'deviation',
                                float(self._draw_deviation(agent, system)),
                            ),
                            phase='turn',
                        ),
                    ],
                    params={'noise': self.noise},
                ),
                SwimmingInteraction('swimming', target='shoal', speed=self.speed, side=self.side, phase='swim'),
            ],
        )
