"""
# Couzin leadership

A shoal of fish swims together by avoiding close neighbours and following farther ones. Five of the fifty fish also
know a preferred direction, to the right, and nobody knows who they are. They are enough to turn the shoal: the view
shows the mean horizontal component of the headings, which climbs from about zero for random headings to about 0.8,
as the shoal turns to swim to the right.
"""

# %%
# The example builds `CouzinLeadershipSystem` with 50 fish, of which 10% are informed with the weight `omega = 0.5` of
# the preferred direction at angle 0, on a torus of side 50. The primary view shows the observable `heading_x`, the mean
# of the horizontal headings, over the whole run. The view of the torus beside it draws the fish larger than the
# system's visual does, with the informed fish in a lighter colour.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.biology.collective_behaviour import ZoneCouplingInteraction
from shared.checks import check_system, expect_error
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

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
    """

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


SYSTEM = 'couzin_leadership'
SIDE = 50.0


def mean_heading(trajectory, frame):
    """Return the angle of the mean heading of the shoal at a frame."""
    fish = trajectory.get_agents('shoal', frame)
    return np.arctan2(np.mean(fish.values['vy']), np.mean(fish.values['vx']))


shoal = rrb.Spatial2DView(
    origin='/shoal',
    name='shoal',
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, SIDE), y_range=(-SIDE, 0.0)),
    overrides={'shoal': rr.Points2D.from_fields(radii=0.6).visualizer()},
)
# The view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(rrb.TimeSeriesView(origin='/heading_x', name='mean horizontal heading', axis_x=whole_run), shoal),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
heading_x = Observable('heading_x', group='shoal', variable='vx')
trajectory = (
    CouzinLeadershipSystem(n_fish=50, informed=0.1, side=SIDE, observables=[heading_x], random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(151.0))
)

# %%
# Accuracy and the size of the informed minority
# ----------------------------------------------
# Couzin et al. (2005) found that the accuracy of a group, how closely its heading matches the preferred direction,
# grows with the fraction of informed individuals. The cosine of the shoal's heading
# in the run above should approach 1, and the mean cosine over shoals of 20 fish, without informed fish near 0, should
# rise with the informed fraction.

headings = [mean_heading(trajectory, frame) for frame in range(len(trajectory.times))]
fractions = [0.0, 0.1, 0.2, 0.4]
accuracy = []
for fraction in fractions:
    cosines = []
    for seed in range(3):
        run = (
            CouzinLeadershipSystem(n_fish=20, informed=fraction, random_state=seed)
            .prepare()
            .simulate(horizon=np.arange(121.0))
        )
        cosines.extend(np.cos(mean_heading(run, frame)) for frame in range(80, 121))
    accuracy.append(np.mean(cosines))

fig, (turning, accuracies) = plt.subplots(1, 2, figsize=(10, 4))
turning.plot(trajectory.times, np.cos(headings))
turning.set_ylim(-1.05, 1.05)
turning.set_xlabel('step')
turning.set_ylabel('cosine of heading to the preferred direction')
turning.set_title('Five informed fish turn fifty')
accuracies.plot(fractions, accuracy, 'o-')
accuracies.set_ylim(-1.05, 1.05)
accuracies.set_xlabel('fraction of informed fish')
accuracies.set_ylabel('accuracy, mean cosine of heading')
accuracies.set_title('Accuracy grows with the informed minority')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, an informed minority turns the shoal more accurately when it is
# larger, the swimming and schooling turn the fish as the zones say, and the zone coupling of the shared module adds its
# radii by priority, clamps its turn and norm, and rejects invalid settings.


def _accuracy(informed):
    """Return the mean cosine between the shoal's late heading and the preferred direction, over four shoals."""
    cosines = []
    for seed in range(4):
        built = CouzinLeadershipSystem(n_fish=30, informed=informed, random_state=seed).prepare()
        run = built.simulate(horizon=np.arange(151.0))
        for frame in range(100, 151):
            snapshot = run.get_agents('shoal', frame)
            heading = np.arctan2(np.mean(snapshot.values['vy']), np.mean(snapshot.values['vx']))
            cosines.append(np.cos(heading))
    return float(np.mean(cosines))


def _headings(locations):
    """Return the headings of fish heading east after one simultaneous turn."""
    points = np.asarray(locations)
    fish = ShoalMemberElement(
        'shoal',
        values={'x': points[:, 0], 'y': points[:, 1]},
        n_members=len(locations),
        space=ContinuousSpace(extent=(100.0, 100.0), boundary='periodic'),
    )
    built = System(
        elements=[fish],
        interactions=[SchoolingInteraction('schooling', target='shoal', max_turn=0.4, phase='turn')],
        solver=MesaSolver(phases={'turn': {'activation': 'synchronous'}}),
        random_state=0,
    ).prepare()
    snapshot = built.simulate(horizon=1).get_agents('shoal', 1)
    return np.stack([snapshot.values['vx'], snapshot.values['vy']], axis=1)


def _velocities(locations, velocities, **arguments):
    """Return the velocities of agents after one step of an agent coupling over radii."""
    space = ContinuousSpace(extent=(10.0, 10.0))
    values = {
        'x': np.array([item[0] for item in locations]),
        'y': np.array([item[1] for item in locations]),
        'vx': np.array([item[0] for item in velocities], dtype=float),
        'vy': np.array([item[1] for item in velocities], dtype=float),
    }
    agents = Element('agents', values=values, n_members=len(locations), space=space)
    coupling = ZoneCouplingInteraction('coupling', target='agents', write=('vx', 'vy'), **arguments)
    built = System(elements=[agents], interactions=[coupling], space=space, random_state=0)
    snapshot = built.prepare().simulate(horizon=1).get_agents('agents', 1)
    return np.stack([snapshot.values['vx'], snapshot.values['vy']], axis=1)


def _combine(agent, system, reduction, priority):
    """Return a fixed vector without an agent in the radius, else the priority along the horizontal."""
    return (0.0, -1.0) if reduction is None else (float(priority), 0.0)


check_system(CouzinLeadershipSystem(n_fish=50, informed=0.1, side=SIDE, observables=[heading_x], random_state=0))

naive, few, many = _accuracy(0.0), _accuracy(0.1), _accuracy(0.3)
assert naive < 0.5
assert naive < few < many
assert many > 0.6

fish = ShoalMemberElement(
    'shoal',
    deviation=0.5,
    values={'x': [99.0], 'y': [1.0]},
    n_members=1,
    space=ContinuousSpace(extent=(100.0, 100.0), boundary='periodic'),
)
built = System(
    elements=[fish],
    interactions=[SwimmingInteraction('swimming', target='shoal', speed=2.0)],
    random_state=0,
).prepare()
snapshot = built.simulate(horizon=1).get_agents('shoal', 1)
heading = [math.cos(0.5), math.sin(0.5)]
np.testing.assert_allclose([snapshot.values['vx'][0], snapshot.values['vy'][0]], heading)
np.testing.assert_allclose(snapshot.locations[0], np.mod([99.0 + 2 * heading[0], 1.0 + 2 * heading[1]], 100.0))

found = _headings([(50.0, 50.0), (50.0, 50.5), (50.0, 54.0)])
np.testing.assert_allclose(found[0], [math.cos(-0.4), math.sin(-0.4)])
found = _headings([(50.0, 50.0), (50.0, 54.0)])
np.testing.assert_allclose(found, [[math.cos(0.4), math.sin(0.4)], [math.cos(-0.4), math.sin(-0.4)]])

radii = (
    (1.0, lambda agent, other, system: (1.0, 0.0), 'sum', 1),
    (5.0, lambda agent, other, system: (0.0, 1.0), 'sum', 0),
    (5.0, lambda agent, other, system: (0.0, 2.0), 'mean', 0),
)
found = _velocities([(1.0, 1.0), (1.5, 1.0), (4.0, 1.0)], [(0.0, 0.0)] * 3, radii=radii)
np.testing.assert_allclose(found, [[1.0, 0.0], [1.0, 0.0], [0.0, 4.0]])

radii = [(5.0, lambda agent, other, system: (-1.0, 3.0), 'sum', 0)]
found = _velocities([(1.0, 1.0), (2.0, 1.0)], [(1.0, 0.0)] * 2, radii=radii, max_angle=0.5, max_norm=2.0)
np.testing.assert_allclose(found, [[2 * math.cos(0.5), 2 * math.sin(0.5)]] * 2)

radii = [(1.0, lambda agent, other, system: (1.0, 0.0), 'sum', 2)]
found = _velocities([(1.0, 1.0), (1.5, 1.0), (8.0, 8.0)], [(0.0, 0.0)] * 3, radii=radii, combine=_combine)
np.testing.assert_allclose(found, [[2.0, 0.0], [2.0, 0.0], [0.0, -1.0]])

with expect_error(ValidationError, 'at least one radius'):
    ZoneCouplingInteraction('coupling', target='agents').prepare()

for arguments, message in (
    ({'radii': [(1.0, lambda agent, other, system: (0.0,), 'max', 0)]}, "item 0 of the radii .* reduction 'max'"),
    ({'radii': [(1.0, 'term', 'sum', 0)]}, 'item 0 of the radii .* not callable'),
    ({'radii': [(-1.0, lambda agent, other, system: (0.0,), 'sum', 0)]}, 'item 0 of the radii .* nonnegative'),
    (
        {'radii': [(1.0, lambda agent, other, system: (0.0,))]},
        r'item 0 of the radii .* tuple \(radius, function, reduce, priority\)',
    ),
    ({'max_angle': -0.1}, "max_angle of the zone coupling 'coupling'"),
    ({'min_norm': -1.0}, "min_norm of the zone coupling 'coupling'"),
):
    radii = [(1.0, lambda agent, other, system: (0.0,), 'sum', 0)]
    coupling = ZoneCouplingInteraction('coupling', target='agents', **{'radii': radii, **arguments})
    with expect_error(ValidationError, message):
        coupling.prepare()

space = ContinuousSpace(extent=(10.0, 10.0))
values = {'x': np.array([1.0, 1.5]), 'y': np.array([1.0, 1.0]), "x'": np.zeros(2), "y'": np.zeros(2)}
agents = Element('agents', values=values, n_members=2, space=space)
radii = [(1.0, lambda agent, other, system: (1.0, -1.0), 'sum', 0)]
coupling = ZoneCouplingInteraction('coupling', target='agents', write=("x'", "y'"), radii=radii)
built = System(elements=[agents], interactions=[coupling], space=space, random_state=0)
snapshot = built.prepare().simulate(horizon=1).get_agents('agents', 1)
np.testing.assert_allclose(np.stack([snapshot.values["x'"], snapshot.values["y'"]], axis=1), [[1.0, -1.0]] * 2)
