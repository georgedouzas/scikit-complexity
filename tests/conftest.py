"""Configuration for the pytest test suite."""

import math
import time
from collections.abc import Mapping, Sequence
from functools import partial
from types import ModuleType, SimpleNamespace
from typing import Annotated, ClassVar, TypedDict, Unpack

import networkx as nx
import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import SR, Expression, I, cos, exp, oo, sin, vector
from sage.sets.real_set import RealSet
from scipy import ndimage

from skcomplex.analysis import neighbors as analysis_neighbors
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import draw, laplacian, neighbors, reduction
from skcomplex.components.spaces import (
    BaseNeighborhood,
    BaseSpace,
    ContinuousSpace,
    LatticeSpace,
    Neighborhood,
    NetworkSpace,
)
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver, MetropolisSolver, RungeKuttaSolver, SystemView
from skcomplex.extras import load_extra
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Array, Observable, Period, PerMember, Role, WienerProcess, check_random_state

QUEUE_LENGTH = 2
EMPTY_CELL = -1.0
GRAY_SCOTT_SOLVER = RungeKuttaSolver(dt=1.0)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that runs the timing benchmarks, which need an otherwise idle machine."""
    parser.addoption('--benchmarks', action='store_true', help='Run the timing benchmarks.')
    parser.addoption('--slow', action='store_true', help='Run the slow tests, which take more than 10 seconds.')
    parser.addoption('--network', action='store_true', help='Run the tests that download from the network.')


def pytest_configure(config: pytest.Config) -> None:
    """Register the benchmark marker."""
    config.addinivalue_line('markers', 'benchmark: a timing benchmark, run with --benchmarks on an idle machine')
    config.addinivalue_line('markers', 'slow: a test that takes more than 10 seconds, run with --slow')
    config.addinivalue_line('markers', 'network: a test that downloads from the network, run with --network')


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the timing benchmarks and the slow tests unless they are requested."""
    skips = {
        'benchmark': (config.getoption('--benchmarks'), 'timing benchmark, run with --benchmarks on an idle machine'),
        'slow': (config.getoption('--slow'), 'slow test, run with --slow'),
        'network': (config.getoption('--network'), 'downloads from the network, run with --network'),
    }
    for marker, (requested, reason) in skips.items():
        if requested:
            continue
        for item in items:
            if marker in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture
def gap() -> ModuleType:
    """Return the GAP interface of Sage, which the extra `algebra` installs, for the tests marked with it."""
    return load_extra('sage.all__sagemath_gap', 'algebra', 'The test')


@pytest.fixture
def wall_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Return the wall time of a fake clock as a list of one value, which only sleeping advances.

    A test of pacing then checks how long a run sleeps, whatever the load of the machine.
    """
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(time, 'perf_counter', lambda: now[0])
    monkeypatch.setattr(time, 'sleep', sleep)
    return now


class BodyElement(Element):
    """Body at the vector position `x` with the mass `m`, whose velocity is the value `x'`."""

    _visual = ('points', {'position': 'x'})

    def __init__(
        self,
        label: str,
        x: npt.ArrayLike = 0.0,
        *,
        m: Annotated[float, RealSet.open(0, oo)] = 1.0,
        states: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, states=states, space=space)
        self.n_members = n_members
        self.x = x
        self.m = m


class NodeElement(Element):
    """Node element with the value `x`."""

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.x = x


class HoldingElement(Element):
    """Holding element with the amount `n`."""

    def __init__(
        self,
        label: str,
        *,
        n: object = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.n = n


def _horizon(until: float | None, dt: float | None = None) -> float | npt.NDArray[np.float64] | None:
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`.

    The last frame is `until` itself, even when it is not a whole number of steps, as the frames of a run were.
    """
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _summed(inputs: tuple[Role, ...], weights: float | Sequence[float] = 1.0) -> System:
    """Return the system of a weighted sum of inputs read from three elements and a group of ten nodes."""
    elements = [
        NodeElement('a', x=1.0),
        NodeElement('b', x=2.0),
        NodeElement('c', x=4.0),
        NodeElement('hub', x=8.0),
        NodeElement('target'),
        NodeElement('nodes', x=np.arange(10.0), n_members=10),
    ]
    return System(
        components=[*elements, WeightedSumInteraction('sum', target='target', inputs=inputs, weights=weights)],
    )


def _correlated(covariance: npt.ArrayLike | None) -> System:
    """Return two holdings driven by Wiener processes of a covariance."""
    return System(
        components=[
            HoldingElement('a'),
            HoldingElement('b'),
            DriveInteraction(
                'drive',
                first='a',
                second='b',
                noise=('market', 2, covariance),
            ),
        ],
    )


class CallableGrowthInteraction(Interaction):
    """Growth whose rate is a Python callable."""

    def __init__(self, label: str, *, target: Role, r: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a callable rate law."""
        super()._prepare(context)
        name = f'{self.target}.n'
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.n'),
                rate=lambda t, values: values[f'{self.label}.r'] * values[name],
            ),
        ]


class DriveInteraction(Interaction):
    """Unit noise on two elements from the two processes of Wiener processes."""

    def __init__(self, label: str, *, first: Role, second: Role, noise: WienerProcess) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of both elements."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.first}.n'),
                noise=1.0,
                noise_params={'process': s.get_value('noise').dW[0]},
            ),
            DynamicLaw(
                target=s.get_value(f'{self.second}.n'),
                noise=1.0,
                noise_params={'process': s.get_value('noise').dW[1]},
            ),
        ]


class WeightedSumInteraction(Interaction):
    """Update of a target to the weighted sum of the states of a variable number of inputs."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        inputs: tuple[Role, ...],
        weights: float | Sequence[float] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.inputs = inputs
        self.weights = weights

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the target."""
        super()._prepare(context)
        s = context
        weights = s.get_value('weights')
        weights = weights if isinstance(self.weights, Sequence) else [weights] * len(self.inputs)
        read = [s.get_value(f'{label}.x') for label in self.inputs]
        summed = sum((w * x for w, x in zip(weights, read, strict=True)), 0)
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x'), update=summed)]


class WeightedInputInteraction(Interaction):
    """Rate of every member of a target group, the sum or mean of a source group weighted by a matrix constant."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        source: Role,
        W: npt.ArrayLike = 0.0,
        reduce: str = 'sum',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.W = W
        self.reduce = reduce

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the weighted input of the target."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x'),
                rate=reduction(context.get_value(f'{self.source}.x'), self.reduce, weights=context.get_value('W')),
            ),
        ]


def _weighted(
    weights: npt.ArrayLike,
    inputs: npt.ArrayLike,
    *,
    source: str = 'inputs',
    reduce: str = 'sum',
) -> System:
    """Return a hidden group whose rates read a source group through a matrix constant."""
    matrix, values = np.asarray(weights, dtype=float), np.asarray(inputs, dtype=float)
    return System(
        'net',
        components=[
            NodeElement('hidden', n_members=matrix.shape[0]),
            NodeElement('inputs', x=values, n_members=len(values)),
            NodeElement('single'),
            WeightedInputInteraction('input', target='hidden', source=source, W=matrix, reduce=reduce),
        ],
    )


class GrowthInteraction(Interaction):
    """Growth of the amount `n` of a target at the rate `r`."""

    def __init__(self, label: str, *, target: Role, r: float = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the amount."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.n'),
                rate=context.get_value('r') * context.get_value(f'{self.target}.n'),
            ),
        ]


def _total(s: SimpleNamespace) -> object:
    """Return the sum of the two populations."""
    return s.a.n + s.b.n


def _two_populations() -> System:
    """Return two populations, the first growing at rate 1."""
    return System(
        components=[
            HoldingElement('a', n=2.0),
            HoldingElement('b', n=6.0),
            GrowthInteraction('growth_a', target='a', r=1.0),
            GrowthInteraction('growth_b', target='b'),
        ],
    )


class QueueInteraction(Interaction):
    """Rule of agents with a queue of pending orders that they append to and pop from, each order an id."""

    _reports: ClassVar[tuple[str, ...]] = ('longest',)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the queue."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(self.target), update=self._step)]

    def _step(self, agent: SimpleNamespace, system: SimpleNamespace) -> None:
        """Append the order of the step, and pop the oldest of a full queue."""
        orders = (*agent.orders, int(system.time))
        agent.orders = orders[1:] if len(orders) > QUEUE_LENGTH else orders
        system.report('longest', tuple(sorted(orders)))


def _queue_run(until: int = 3) -> TrajectoryResult:
    """Return the trajectory of two queues."""
    orders = np.empty(2, dtype=object)
    orders[:] = [(), (7,)]
    queues = Element('queues', states={'orders': orders}, constants={'n_members': 2})
    system = System(components=[queues, QueueInteraction('queue', target='queues')], random_state=0)
    return system.prepare().simulate(horizon=until)


class SystemParams(TypedDict, total=False):
    """Settings of a system that a builder of a system passes on to `System`."""

    random_state: int | np.random.Generator | None
    observables: Sequence[Observable]
    invariants: Mapping[str, float] | None
    bindings: Mapping[str, tuple[str, str]] | None
    learning: str | None
    learning_params: Mapping[str, object] | None
    solver: BaseSolver | str
    solver_params: Mapping[str, object] | None
    backend: BaseBackend | str
    backend_params: Mapping[str, object] | None


class DrawingInteraction(Interaction):
    """Interaction written without a class whose laws draw random numbers, such as a random order of agents."""

    _draws = True


class HeadingElement(Element):
    """Particles with the positions `x` and the headings `theta`, an angle of period `2 pi`."""

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.theta = theta


def _logistic_growth_laws(target: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the logistic growth of the population `target` towards its carrying capacity."""
    x = s.get_value(f'{target}.x')
    return [DynamicLaw(target=x, rate=s.get_value('r') * x * (1 - x / s.get_value('K')))]


def _exponential_growth_laws(target: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the growth of the population `target` at a constant per-capita rate."""
    x = s.get_value(f'{target}.x')
    return [DynamicLaw(target=x, rate=s.get_value('r') * x)]


def _predation_laws(predator: str, prey: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the loss of the prey `prey` and the gain of the predators `predator` from their encounters."""
    predators, preys = s.get_value(f'{predator}.x'), s.get_value(f'{prey}.x')
    encounters = predators * preys
    return [
        DynamicLaw(target=preys, rate=-s.get_value('a') * encounters),
        DynamicLaw(target=predators, rate=s.get_value('b') * encounters),
    ]


def _mortality_laws(target: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the death of the population `target` at a constant per-capita rate."""
    x = s.get_value(f'{target}.x')
    return [DynamicLaw(target=x, rate=-s.get_value('d') * x)]


def _logistic_map_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the logistic map `x' = r x (1 - x)`."""
    x = s.get_value('map.x')
    return [DynamicLaw(target=x, update=s.get_value('r') * x * (1 - x))]


def _lorenz_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Lorenz flow."""
    x, y, z = s.get_value('lorenz.x'), s.get_value('lorenz.y'), s.get_value('lorenz.z')
    return [
        DynamicLaw(target=x, rate=s.get_value('sigma') * (y - x)),
        DynamicLaw(target=y, rate=x * (s.get_value('rho') - z) - y),
        DynamicLaw(target=z, rate=x * y - s.get_value('beta') * z),
    ]


def _reaction_laws(propensity: Expression, changes: dict[Expression, int], mode: str) -> list[BaseTerm]:
    """Return the rates of a reaction, or its jump in the mode `'jump'`."""
    if mode == 'jump':
        return [DynamicLaw(jumps={'jump': {'frequency': propensity, 'change': changes}})]
    return [DynamicLaw(target=state, rate=change * propensity) for state, change in changes.items()]


def _infection_laws(mode: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the infection of susceptible people by infected ones, `S + I -> 2 I`."""
    susceptible, infected = s.get_value('S.x'), s.get_value('I.x')
    propensity = SR(s.get_value('beta')) * susceptible * infected
    return _reaction_laws(propensity, {susceptible: -1, infected: 1}, mode)


def _recovery_laws(mode: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the recovery of infected people, `I -> R`."""
    infected = s.get_value('I.x')
    propensity = SR(s.get_value('gamma')) * infected
    return _reaction_laws(propensity, {infected: -1, s.get_value('R.x'): 1}, mode)


def _poisson_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the events that raise every counter by one at the rate `rate`."""
    return [
        DynamicLaw(jumps={'jump': {'frequency': s.get_value('rate'), 'change': {s.get_value('counters.count'): 1}}}),
    ]


def _ising_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the energy of every spin over the temperature, which the sampler lowers."""
    spin = s.get_value('spins.spin')
    energy = -s.get_value('J') * spin * neighbors(s.get_value('spins.other').spin) - s.get_value('h') * spin
    return [StaticLaw(objective=SR(energy) / SR(s.get_value('temperature')), over=spin)]


def _ising_energy(pairs: npt.NDArray[np.intp], J: float, h: float, t: float, values: Mapping[str, object]) -> float:
    """Return the energy of the spins of an Ising system over the pairs of neighbours."""
    del t
    spins = np.asarray(values['spins.spin'], dtype=float)
    return float(-J * (spins[pairs[:, 0]] * spins[pairs[:, 1]]).sum() - h * spins.sum())


def _lattice_pairs(shape: tuple[int, ...]) -> npt.NDArray[np.intp]:
    """Return the pairs of distinct neighbouring sites of a periodic lattice, each pair once."""
    sites = np.arange(math.prod(shape)).reshape(shape)
    found: dict[frozenset[int], tuple[int, int]] = {}
    for axis in range(len(shape)):
        pairs = np.stack([sites.ravel(), np.roll(sites, -1, axis=axis).ravel()], axis=1)
        for first, second in pairs.tolist():
            if first != second:
                found.setdefault(frozenset((first, second)), (first, second))
    return np.array(list(found.values()), dtype=np.intp).reshape(-1, 2)


def _get_offset(agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemViewProtocol) -> Array:
    """Return the offset of a boid to another on the periodic square."""
    size = np.array([system.get_constant('width'), system.get_constant('height')])
    offset = np.asarray(other.location, dtype=float) - np.asarray(agent.location, dtype=float)
    return (offset + size / 2) % size - size / 2


def _get_velocity(boid: AgentViewProtocol) -> Array:
    """Return the velocity of a boid."""
    return np.array([boid.get_value("x'"), boid.get_value("y'")], dtype=float)


def _get_cohesion(agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemViewProtocol) -> Array:
    """Return the pull of a boid towards another."""
    return system.get_constant('cohesion') * _get_offset(agent, other, system)


def _get_separation(agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemViewProtocol) -> Array:
    """Return the push of a boid away from another."""
    return -system.get_constant('separation') * _get_offset(agent, other, system)


def _get_alignment(agent: AgentViewProtocol, other: AgentViewProtocol, system: SystemViewProtocol) -> Array:
    """Return the turn of a boid towards the velocity of another."""
    return system.get_constant('alignment') * (_get_velocity(other) - _get_velocity(agent))


def _flock(agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
    """Steer a boid by the cohesion, separation, and alignment of the boids around it, within its speed limits."""
    if not agent.alive:
        return
    groups = set(system.get_groups('flock'))
    found: dict[float, list[AgentViewProtocol]] = {}
    terms = []
    zones = (('radius', _get_cohesion, 'mean'), ('separation_radius', _get_separation, 'sum'))
    for name, function, reduce in (*zones, ('radius', _get_alignment, 'mean')):
        radius = float(system.get_constant(name))
        if radius not in found:
            found[radius] = [other for other in agent.get_neighbors(radius=radius) if other.group in groups]
        if others := found[radius]:
            values = np.array([np.asarray(function(agent, other, system), dtype=float) for other in others])
            terms.append(values.mean(axis=0) if reduce == 'mean' else values.sum(axis=0))
    current = _get_velocity(agent)
    value = current if not terms else current + np.sum(terms, axis=0)
    norm = float(np.linalg.norm(value))
    if norm:
        low, high = float(system.get_constant('min_speed')), float(system.get_constant('max_speed'))
        value = value * min(max(norm, low), high) / norm
    for name, item in zip(("x'", "y'"), value, strict=True):
        agent.set_value(name, float(item))


def _fly(agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
    """Move a boid by its velocity on the periodic square."""
    if agent.alive:
        size = np.array([system.get_constant('width'), system.get_constant('height')])
        position = np.asarray(agent.location, dtype=float) + _get_velocity(agent)
        agent.move_to(tuple(float(item) for item in np.mod(position, size)))


def _flocking_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the steering of every boid."""
    return [DynamicLaw(target=s.get_value('flock'), update=_flock)]


def _flight_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the flight of every boid."""
    return [DynamicLaw(target=s.get_value('flock'), update=_fly)]


def _relocation_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the relocation of the unhappy residents."""
    return [DynamicLaw(target=s, update=_relocate)]


def _relocate(system: SystemViewProtocol) -> None:
    """Move every unhappy resident, in a random order, to a random empty cell."""
    agents = system.get_agents('residents')
    for index in system.random_state.permutation(len(agents)):
        agent = agents[int(index)]
        if not agent.alive or not isinstance(system, SystemView):
            continue
        around = agent.get_neighbors()
        if not around:
            continue
        kinds = [system.get_constant('kind', neighbor) for neighbor in around]
        similar = kinds.count(system.get_constant('kind', agent)) / len(around)
        if similar < system.get_constant('threshold'):
            agent.move_to(system.get_random_empty_cell())


def _schelling_grid(residents: npt.ArrayLike, *, kinds: npt.NDArray[np.float64], shape: tuple[int, int]) -> Array:
    """Return the grid of the kinds of the residents, empty cells marked."""
    grid = np.full(shape, EMPTY_CELL)
    views = np.asarray(residents, dtype=object).ravel()
    if views.size:
        cells = np.array([resident.location for resident in views], dtype=int).reshape(views.size, -1)
        grid[cells[:, 0], cells[:, 1]] = kinds[[resident.member for resident in views]]
    return grid


def _like_share(residents: npt.ArrayLike, *, kinds: npt.NDArray[np.float64], shape: tuple[int, int]) -> float:
    """Return the mean share of like neighbours among the neighbours of the residents."""
    grid = _schelling_grid(residents, kinds=kinds, shape=shape)
    settings = {'empty': EMPTY_CELL, 'diagonal': True, 'periodic': False}
    share = analysis_neighbors(grid, kind='like-share', kind_params=settings).share
    return 0.0 if share is None else float(share[0])


def _largest_cluster(residents: npt.ArrayLike, *, kinds: npt.NDArray[np.float64], shape: tuple[int, int]) -> float:
    """Return the share of the residents in the largest cluster of one kind."""
    grid = _schelling_grid(residents, kinds=kinds, shape=shape)
    occupied = int(np.sum(grid != EMPTY_CELL))
    if not occupied:
        return 0.0
    largest = 0
    for kind in np.unique(grid[grid != EMPTY_CELL]):
        labels, count = ndimage.label(grid == kind, structure=np.ones((3, 3), dtype=int))
        if count:
            largest = max(largest, int(np.bincount(labels.ravel())[1:].max()))
    return largest / occupied


def _alignment_laws(neighborhood: BaseNeighborhood, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the heading of every particle, the mean heading around it plus a uniform noise."""
    mean = neighbors(s.get_value('flock.other').theta, kind='circular-mean', neighborhood=neighborhood, weights=None)
    eta = s.get_value('eta')
    noise = draw('noise', 'uniform', loc=-eta * math.pi, scale=eta * math.pi - -eta * math.pi)
    return [DynamicLaw(target=s.get_value('flock.theta'), update=mean + noise)]


def _propulsion_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the step of every particle at the speed `speed` along its heading."""
    position, heading = s.get_value('flock.x'), s.get_value('flock.theta')
    return [
        DynamicLaw(
            target=position,
            increment=position + s.get_value('speed') * vector(SR, [cos(heading), sin(heading)]),
        ),
    ]


def _member_heading(member: SimpleNamespace) -> Expression:
    """Return the unit vector `exp(i theta)` of the heading of a member."""
    return exp(I * member.theta)


def _member_axis(member: SimpleNamespace) -> Expression:
    """Return `exp(2 i theta)`, the heading of a member as an axis without direction."""
    return exp(2 * I * member.theta)


def _polarization(s: SimpleNamespace) -> Expression:
    """Return the modulus of the mean heading, the polar order."""
    return abs(s.mean_heading)


def _nematic_order(s: SimpleNamespace) -> Expression:
    """Return the modulus of the mean axis, the nematic order."""
    return abs(s.mean_axis)


def _autocatalysis_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the cubic autocatalysis `u + 2 v -> 3 v`."""
    u, v = s.get_value('cells.u'), s.get_value('cells.v')
    propensity = SR(s.get_value('k')) * u * v**2
    return [DynamicLaw(target=u, rate=-1 * propensity), DynamicLaw(target=v, rate=1 * propensity)]


def _flow_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the feed of `u` and the removal of `v` at the rate `F`."""
    u, v, F = s.get_value('cells.u'), s.get_value('cells.v'), s.get_value('F')
    return [DynamicLaw(target=u, rate=F * (1 - u)), DynamicLaw(target=v, rate=-F * v)]


def _decay_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the decay `v -> 0` at the rate `k`."""
    v = s.get_value('cells.v')
    return [DynamicLaw(target=v, rate=-1 * (SR(s.get_value('k')) * v))]


def _diffusion_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the diffusion of `u` and `v` at the diffusivities `Du` and `Dv`."""
    u, v = s.get_value('cells.u'), s.get_value('cells.v')
    return [
        DynamicLaw(target=s.get_value('cells.u', order=1), rate=s.get_value('Du') * laplacian(u)),
        DynamicLaw(target=s.get_value('cells.v', order=1), rate=s.get_value('Dv') * laplacian(v)),
    ]


def _logistic_growth(
    *,
    n: float = 10.0,
    r: float = 1.0,
    K: float = 100.0,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return a population `population` that grows logistically towards its carrying capacity."""
    return System(
        label,
        components=[
            Element('population', states={'x': n}),
            Interaction(
                'growth',
                constants={'r': r, 'K': K, 'tau': 0.0},
                laws=partial(_logistic_growth_laws, 'population'),
            ),
        ],
        **system_params,
    )


def _lotka_volterra(
    *,
    prey: float = 40.0,
    predators: float = 9.0,
    r: float = 1.1,
    a: float = 0.4,
    b: float = 0.1,
    d: float = 0.4,
    K: float | None = None,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the populations `prey` and `predators`, which oscillate through predation."""
    growth = (
        Interaction('growth', constants={'r': r}, laws=partial(_exponential_growth_laws, 'prey'))
        if K is None
        else Interaction('growth', constants={'r': r, 'K': K, 'tau': 0.0}, laws=partial(_logistic_growth_laws, 'prey'))
    )
    return System(
        label,
        components=[
            Element('prey', states={'x': prey}),
            Element('predators', states={'x': predators}),
            growth,
            Interaction(
                'predation',
                constants={'a': a, 'b': b},
                laws=partial(_predation_laws, 'predators', 'prey'),
            ),
            Interaction('death', constants={'d': d}, laws=partial(_mortality_laws, 'predators')),
        ],
        **system_params,
    )


def _logistic_map(
    *,
    x: npt.ArrayLike = 0.2,
    r: float = 3.7,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the logistic map `map`, one map or a group of maps when `x` is an array."""
    size = None if np.ndim(x) == 0 else len(np.asarray(x))
    logistic = Interaction(
        'logistic',
        constants={'r': PerMember('map', r)},
        laws=_logistic_map_laws,
    )
    return System(
        label,
        components=[Element('map', states={'x': x}, constants={'n_members': size}), logistic],
        **system_params,
    )


def _sir(
    *,
    susceptible: float = 990.0,
    infected: float = 10.0,
    recovered: float = 0.0,
    beta: float = 0.0003,
    gamma: float = 0.1,
    mode: str = 'rate',
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the compartments `S`, `I`, and `R` of an epidemic, as rates or, in the mode `'jump'`, as jumps."""
    species = {'S': susceptible, 'I': infected, 'R': recovered}
    infection = Interaction(
        'infection',
        constants={'beta': beta},
        laws=partial(_infection_laws, mode),
    )
    recovery = Interaction(
        'recovery',
        constants={'gamma': gamma},
        laws=partial(_recovery_laws, mode),
    )
    return System(
        label,
        components=[
            *[Element(name, states={'x': float(amount)}) for name, amount in species.items()],
            infection,
            recovery,
        ],
        **system_params,
    )


def _lorenz(
    *,
    x: float = 1.0,
    y: float = 1.0,
    z: float = 1.0,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8 / 3,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the Lorenz flow of the element `lorenz`."""
    return System(
        label,
        components=[
            Element('lorenz', states={'x': x, 'y': y, 'z': z}),
            Interaction(
                'flow',
                constants={'sigma': sigma, 'rho': rho, 'beta': beta},
                laws=_lorenz_laws,
            ),
        ],
        **system_params,
    )


def _poisson_process(
    *,
    n_processes: int = 20,
    rate: float = 1.0,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the group `counters` of Poisson processes, each counting events at the rate `rate`."""
    return System(
        label,
        components=[
            Element('counters', states={'count': 0}, constants={'n_members': n_processes}),
            Interaction('events', constants={'rate': rate}, laws=_poisson_laws),
        ],
        **system_params,
    )


def _ising(
    *,
    shape: int | Sequence[int] = 64,
    graph: nx.Graph | None = None,
    temperature: float = 2.0,
    J: float = 1.0,
    h: float = 0.0,
    initial: str = 'random',
    sampler: str = 'metropolis',
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the spins `spins` of an Ising system on a periodic square lattice or a graph, with its energy."""
    if graph is None:
        sides = tuple(int(side) for side in shape) if isinstance(shape, Sequence) else (int(shape), int(shape))
        space: BaseSpace = LatticeSpace(sides)
        pairs = _lattice_pairs(sides)
        size = math.prod(sides)
        solver = MetropolisSolver(moves={'spins.spin': 'flip'}, rule=sampler)
    else:
        index = {node: position for position, node in enumerate(graph.nodes)}
        space = NetworkSpace(graph)
        pairs = np.array([(index[first], index[second]) for first, second in graph.edges], dtype=np.intp).reshape(-1, 2)
        size = graph.number_of_nodes()
        solver = MetropolisSolver(
            moves={'spins.spin': 'flip'},
            rule=sampler,
            schedule='colored',
            neighborhood=Neighborhood('adjacency'),
        )
    random_state = system_params.get('random_state')
    spins = np.ones(size) if initial == 'up' else check_random_state(random_state).choice([-1.0, 1.0], size)
    if system_params.get('solver', 'auto') == 'auto':
        system_params['solver'] = solver
    energy = Observable('energy', function=partial(_ising_energy, pairs, J, h))
    system_params['observables'] = system_params.get('observables') or (energy,)
    sampling = Interaction(
        'sampling',
        constants={'J': J, 'h': h, 'temperature': temperature},
        laws=_ising_laws,
    )
    return System(
        label,
        components=[Element('spins', states={'spin': spins}, space=space), sampling],
        **system_params,
    )


def _ideal_gas(
    *,
    n_molecules: int = 500,
    kT: float = 1.0,
    size: float = 1.0,
    n_dim: int = 2,
    mass: float = 1.0,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the molecules `gas` of an ideal gas in a box with reflecting walls, at Maxwell velocities."""
    rng = check_random_state(system_params.get('random_state'))
    velocities = rng.normal(0.0, np.sqrt(kT / mass), size=(n_molecules, n_dim))
    velocities -= velocities.mean(axis=0)
    box = ContinuousSpace(extent=[size] * n_dim, boundary='reflecting')
    positions = rng.uniform(0.0, size, size=(n_molecules, n_dim))
    molecules = Element(
        'gas',
        states={'x': positions, "x'": velocities},
        constants={'n_members': n_molecules},
        space=box,
    )
    inertia = Interaction(
        'inertia',
        constants={'mass': PerMember('gas', mass)},
        laws=lambda s: [],
    )
    return System(label, components=[molecules, inertia], space=box, **system_params)


def _boids(
    *,
    n_boids: int = 40,
    size: float = 30.0,
    radius: float = 5.0,
    cohesion: float = 0.01,
    separation: float = 0.1,
    alignment: float = 0.1,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the flock `flock` of boids on a periodic square, which steer by their neighbours and fly."""
    rng = check_random_state(system_params.get('random_state'))
    space = ContinuousSpace(extent=(float(size),) * 2, boundary='periodic')
    headings = rng.uniform(0.0, 2 * math.pi, n_boids)
    positions = rng.uniform(0.0, size, (n_boids, 2))
    flock = Element(
        'flock',
        states={'x': positions[:, 0], 'y': positions[:, 1], "x'": np.cos(headings), "y'": np.sin(headings)},
        constants={'n_members': n_boids},
        space=space,
    )
    steering = {
        'radius': radius,
        'separation_radius': 1.0,
        'cohesion': cohesion,
        'separation': separation,
        'alignment': alignment,
        'min_speed': 0.5,
        'max_speed': 1.0,
        'width': float(size),
        'height': float(size),
    }
    flocking = DrawingInteraction(
        'flocking',
        constants=steering,
        laws=_flocking_laws,
    )
    flight = DrawingInteraction(
        'flight',
        constants={'width': float(size), 'height': float(size), 'probability': 1.0},
        laws=_flight_laws,
    )
    return System(label, components=[flock, flocking, flight], space=space, **system_params)


def _schelling(
    *,
    shape: Sequence[int] = (20, 20),
    density: float = 0.8,
    minority: float = 0.3,
    threshold: float = 0.5,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the residents `residents` of Schelling's grid, who move when too few neighbours are like them."""
    rng = check_random_state(system_params.get('random_state'))
    width, height = (int(length) for length in shape)
    size = int(width * height * density)
    kinds = (rng.random(size) < minority).astype(float)
    relocation = DrawingInteraction(
        'relocation',
        constants={'probability': 1.0, 'threshold': threshold, 'kind': PerMember('residents', kinds)},
        laws=_relocation_laws,
    )
    settings = {'kinds': kinds, 'shape': (width, height)}
    system_params['observables'] = (
        *system_params.get('observables', ()),
        Observable('like_share', group='residents', kind=partial(_like_share, **settings)),
        Observable('largest_cluster', group='residents', kind=partial(_largest_cluster, **settings)),
    )
    return System(
        label,
        components=[Element('residents', constants={'n_members': size}), relocation],
        space=LatticeSpace((width, height), boundary='fixed', capacity=1),
        **system_params,
    )


def _vicsek(
    *,
    n_particles: int = 400,
    size: float = 10.0,
    v0: float = 0.5,
    eta: float = 0.1,
    neighbors: int | None = None,
    vision: float | None = None,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the flock `flock` of Vicsek particles, which align with their neighbours and move at a constant speed."""
    neighborhood = Neighborhood('radius', {'radius': 1.0, 'center': True})
    if neighbors is not None:
        neighborhood = Neighborhood('nearest', {'k': neighbors, 'center': True})
    if vision is not None:
        settings = {'radius': 1.0, 'angle': vision, 'direction': 'theta', 'center': True}
        neighborhood = Neighborhood('radius', settings)
    rng = check_random_state(system_params.get('random_state'))
    flock = HeadingElement(
        'flock',
        x=rng.uniform(0.0, size, (n_particles, 2)),
        theta=rng.uniform(-math.pi, math.pi, n_particles),
        n_members=n_particles,
        space=ContinuousSpace(extent=(size, size), boundary='periodic'),
    )
    system_params.setdefault(
        'observables',
        (
            Observable('mean_heading', _member_heading, group='flock'),
            Observable('polarization', _polarization),
            Observable('mean_axis', _member_axis, group='flock'),
            Observable('nematic_order', _nematic_order),
        ),
    )
    propulsion = Interaction('propulsion', constants={'speed': v0}, laws=_propulsion_laws)
    alignment = DrawingInteraction(
        'alignment',
        constants={'latency': 0, 'memory': 5, 'eta': PerMember('flock', eta)},
        laws=partial(_alignment_laws, neighborhood),
    )
    return System(label, components=[flock, propulsion, alignment], **system_params)


def _gray_scott(
    *,
    shape: Sequence[int] = (128, 128),
    Du: float = 0.16,
    Dv: float = 0.08,
    F: float = 0.035,
    k: float = 0.065,
    label: str = 'system',
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the cells `cells` of a Gray-Scott medium, a seeded square in its middle, on a periodic lattice."""
    sides = tuple(shape)
    u, v = np.ones(sides), np.zeros(sides)
    middle = tuple(slice(side // 2 - side // 10, side // 2 + side // 10) for side in sides)
    u[middle], v[middle] = 0.5, 0.25
    noise = 0.01 * check_random_state(system_params.get('random_state')).uniform(-1.0, 1.0, size=sides)
    system_params.setdefault('solver', GRAY_SCOTT_SOLVER)
    cells = Element('cells', states={'u': u + noise, 'v': v + np.abs(noise)}, space=LatticeSpace(sides))
    return System(
        label,
        components=[
            cells,
            Interaction('autocatalysis', constants={'k': 1.0}, laws=_autocatalysis_laws),
            Interaction('flow', constants={'F': F}, laws=_flow_laws),
            Interaction('decay', constants={'k': k}, laws=_decay_laws),
            Interaction('equations', constants={'Du': Du, 'Dv': Dv}, laws=_diffusion_laws),
        ],
        **system_params,
    )
