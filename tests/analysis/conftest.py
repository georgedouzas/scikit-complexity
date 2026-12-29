"""Provide the systems shared by the analysis tests and equilibrium samples of the two-dimensional Ising system."""

import math
from functools import partial
from types import SimpleNamespace
from typing import Annotated, Unpack

import networkx as nx
import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import Expression, I, cos, exp, sin, sqrt
from scipy import sparse
from scipy.sparse import csgraph

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, NoiseTerm, RateTerm
from skcomplex.components.laws.utils import divergence, laplacian, neighbors, reduction
from skcomplex.components.spaces import BaseSpace, CellSpace, ContinuousSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.solvers import RungeKuttaSolver, SplitSolver
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, Period, PerMember, Role, check_random_state

from ..conftest import DrawingInteraction, HeadingElement, SystemParams

ISING_SIZES = (16, 32, 64)
ISING_TEMPERATURES = (2.15, 2.20, 2.25, 2.30, 2.35, 2.40, 2.45)
BURN_IN = 200
MEASURED = 800
FLIP = 0.5
SWARM_CUTOFF = 1000000.0
SWARM_SOLVER = RungeKuttaSolver(dt=0.1)
KURAMOTO_SIVASHINSKY_SOLVER = SplitSolver(method='etdrk4', dt=0.25)


class PhaseElement(Element):
    """Oscillators with the phase `theta`, an angle of period `2 pi`."""

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.theta = theta


class IntermittencyInteraction(Interaction):
    """Drift `epsilon x - x^3` of positive variables across their bifurcation, driven by a multiplicative noise."""

    _law_classes = (RateTerm, NoiseTerm)

    def __init__(self, label: str, *, target: Role, epsilon: float = 0.0, D: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift and the noise of the variables."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(target=x, rate=context.get_value('epsilon') * x - x**3),
            DynamicLaw(
                target=x,
                noise=sqrt(2 * context.get_value('D')) * x,
                noise_params={'convention': 'stratonovich'},
            ),
        ]


def _swendsen_wang_sweep(spins: np.ndarray, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Return the spins after one Swendsen-Wang update of a periodic square lattice."""
    side = spins.shape[0]
    probability = 1 - np.exp(-2 * beta)
    index = np.arange(side * side).reshape(side, side)
    rows, columns = [], []
    for axis in (0, 1):
        neighbour = np.roll(spins, -1, axis=axis)
        bonded = (spins == neighbour) & (rng.random(spins.shape) < probability)
        rows.append(index[bonded])
        columns.append(np.roll(index, -1, axis=axis)[bonded])
    first, second = np.concatenate(rows), np.concatenate(columns)
    graph = sparse.csr_array((np.ones(first.size), (first, second)), shape=(side * side, side * side))
    count, labels = csgraph.connected_components(graph, directed=False)
    flips = rng.random(count) < FLIP
    return np.where(flips[labels].reshape(side, side), -spins, spins)


def _magnetizations(side: int, temperature: float, rng: np.random.Generator) -> np.ndarray:
    """Return the magnetization per spin after every measured Swendsen-Wang sweep in equilibrium."""
    spins = rng.choice([-1, 1], (side, side))
    samples = []
    for sweep in range(BURN_IN + MEASURED):
        spins = _swendsen_wang_sweep(spins, 1 / temperature, rng)
        if sweep >= BURN_IN:
            samples.append(spins.mean())
    return np.asarray(samples)


def _kuramoto_laws(kind: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rotation of every phase or its coupling `K mean_j sin(theta_j - theta_i)` to the group."""
    theta = s.get_value('oscillators.theta')
    if kind == 'rotation':
        return [DynamicLaw(target=s.get_value('oscillators.theta', order=1), rate=s.get_value('omega'))]
    summed = reduction(sin(theta)) * cos(theta) - reduction(cos(theta)) * sin(theta)
    rate = s.get_value('K') * summed / reduction(1, kind='count')
    return [DynamicLaw(target=s.get_value('oscillators.theta', order=1), rate=rate)]


def _phase_vector(member: SimpleNamespace) -> Expression:
    """Return the unit vector `exp(i theta)` of the phase of a member."""
    return exp(I * member.theta)


def _modulus(name: str, s: SimpleNamespace) -> Expression:
    """Return the modulus of an observable of a system."""
    return abs(getattr(s, name))


def _kuramoto(
    *,
    n_oscillators: int = 50,
    K: float = 4.0,
    sigma: float = 1.0,
    omega: float = 0.0,
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the Kuramoto oscillators `oscillators`, coupled all to all, with normal natural frequencies."""
    _, states = check_random_state(system_params.get('random_state')).spawn(2)
    phases = states.uniform(0, 2 * math.pi, n_oscillators)
    omegas = states.normal(omega, sigma, n_oscillators)
    rotation = Interaction(
        'rotation',
        constants={'omega': PerMember('oscillators', omegas)},
        laws=partial(_kuramoto_laws, 'rotation'),
    )
    coupling = Interaction(
        'coupling',
        constants={'K': K},
        laws=partial(_kuramoto_laws, 'coupling'),
    )
    system_params.setdefault(
        'observables',
        (
            Observable('order_field', _phase_vector, group='oscillators'),
            Observable('order', partial(_modulus, 'order_field')),
        ),
    )
    return System(
        'system',
        components=[PhaseElement('oscillators', theta=phases, n_members=n_oscillators), rotation, coupling],
        **system_params,
    )


def _adler_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Adler equation `phi' = detuning + epsilon sin(phi)` of a phase difference."""
    phi = s.get_value('difference.phi')
    return [
        DynamicLaw(
            target=phi.diff(s.get_value('time')),
            rate=s.get_value('detuning') + s.get_value('epsilon') * sin(phi),
        ),
    ]


def _adler(*, detuning: float, epsilon: float = 1.0) -> System:
    """Return the phase difference `difference` of two oscillators that lock through the Adler equation."""
    locking = Interaction(
        'locking',
        constants={'detuning': detuning, 'epsilon': epsilon},
        laws=_adler_laws,
    )
    return System('system', components=[Element('difference', states={'phi': 0.0}), locking])


def _van_der_pol_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the forced Van der Pol oscillator `x'' = mu (1 - x^2) x' - x + A cos(omega t)`."""
    x, t = s.get_value('oscillator.x'), s.get_value('time')
    return [
        DynamicLaw(
            target=x.diff(t, 2),
            rate=s.get_value('mu') * (1 - x**2) * x.diff(t) - x + s.get_value('A') * cos(s.get_value('omega') * t),
        ),
    ]


def _van_der_pol(*, mu: float = 1.0, A: float = 0.0, omega: float = 1.0) -> System:
    """Return the Van der Pol oscillator `oscillator`, started at `x = 2` at rest."""
    drive = Interaction(
        'drive',
        constants={'mu': mu, 'A': A, 'omega': omega},
        laws=_van_der_pol_laws,
    )
    return System('system', components=[Element('oscillator', states={'x': 2.0, "x'": 0.0}), drive])


def _spring_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the restoring force `x'' = -k (x - center) / m` of a spring on a mass."""
    x = s.get_value('mass.x')
    return [
        DynamicLaw(
            target=x.diff(s.get_value('time'), 2),
            rate=-s.get_value('k') * (x - s.get_value('center')) / s.get_value('inertia').mass,
        ),
    ]


def _harmonic_oscillator(*, x: float = 1.0, v: float = 0.0, k: float = 1.0, mass: float = 1.0) -> System:
    """Return the particle `mass` on a spring, with its mass held by the interaction `inertia`."""
    inertia = Interaction(
        'inertia',
        constants={'mass': mass},
        laws=lambda s: [],
    )
    spring = Interaction('spring', constants={'k': k, 'center': 0.0}, laws=_spring_laws)
    return System('system', components=[Element('mass', states={'x': x, "x'": v}), inertia, spring])


def _glv_laws(kind: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the growth `b_i x_i` or the coupling `x_i sum_j a_ij x_j` of the species of a community."""
    x = s.get_value('species.x')
    if kind == 'growth':
        return [DynamicLaw(target=x, rate=s.get_value('b') * x)]
    return [DynamicLaw(target=x, rate=x * reduction(x, weights=s.get_value('a')))]


def _generalized_lotka_volterra(*, x: npt.ArrayLike, b: npt.ArrayLike, a: npt.ArrayLike) -> System:
    """Return the community `species` of the generalized Lotka-Volterra equations `x_i (b_i + sum_j a_ij x_j)`."""
    size = len(np.asarray(b))
    species = Element('species', states={'x': [float(value) for value in np.asarray(x)]}, constants={'n_members': size})
    growth = Interaction(
        'growth',
        constants={'b': PerMember('species', [float(value) for value in np.asarray(b)])},
        laws=partial(_glv_laws, 'growth'),
    )
    coupling = Interaction(
        'glv',
        constants={'a': np.asarray(a, dtype=float)},
        laws=partial(_glv_laws, 'glv'),
    )
    return System('system', components=[species, growth, coupling])


def _kuramoto_sivashinsky_laws(kind: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the transport `-(u^2 / 2)_x` or the linear part `-u_xx - u_xxxx` of the Kuramoto Sivashinsky field."""
    u = s.get_value('line.u')
    if kind == 'transport':
        return [DynamicLaw(target=u, rate=-divergence([u**2 / 2]))]
    return [DynamicLaw(target=s.get_value('line.u', order=1), rate=-laplacian(u) - laplacian(laplacian(u)))]


def _kuramoto_sivashinsky(n_modes: int = 128, length: float = 32 * math.pi) -> System:
    """Return the Kuramoto Sivashinsky field `line` on a periodic spectral lattice."""
    spacing = length / n_modes
    positions = np.arange(1, n_modes + 1) * spacing
    space = LatticeSpace(n_modes, spacing=spacing, discretization='spectral')
    line = Element('line', states={'u': np.cos(positions / 16) * (1 + np.sin(positions / 16))}, space=space)
    transport = Interaction('transport', laws=partial(_kuramoto_sivashinsky_laws, 'transport'))
    linear = Interaction('linear', laws=partial(_kuramoto_sivashinsky_laws, 'linear'))
    return System(components=[line, transport, linear], solver=KURAMOTO_SIVASHINSKY_SOLVER)


def _replicator_laws(weights: npt.NDArray[np.float64], s: SimpleNamespace) -> list[BaseTerm]:
    """Return the growth of every strategy with its payoff above the mean payoff."""
    x = s.get_value('population.x')
    fitness = reduction(x, weights=weights)
    return [DynamicLaw(target=x, rate=x * (fitness - reduction(x * reduction(x, weights=weights))))]


def _replicator(*, V: float = 2.0, C: float = 3.0) -> System:
    """Return the replicator dynamics of the hawks and doves of the group `population`, hawks first."""
    weights = np.array([[(V - C) / 2, V], [0.0, V / 2]])
    replication = Interaction('replication', laws=partial(_replicator_laws, weights))
    return System(components=[Element('population', states={'x': [0.5, 0.5]}, constants={'n_members': 2}), replication])


def _exchange_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the exchange along an edge, which moves the values of its two ends toward each other."""
    return [
        DynamicLaw(
            target=s.get_value('nodes.x', at='target'),
            rate=s.get_value('nodes.x', at='source') - s.get_value('nodes.x', at='target'),
        ),
        DynamicLaw(
            target=s.get_value('nodes.x', at='source'),
            rate=s.get_value('nodes.x', at='target') - s.get_value('nodes.x', at='source'),
        ),
    ]


def _network_diffusion() -> System:
    """Return the nodes `nodes` of the karate club graph, whose values diffuse along its edges."""
    graph = nx.karate_club_graph()
    nodes = Element('nodes', states={'x': np.linspace(0.0, 1.0, graph.number_of_nodes())}, space=NetworkSpace(graph))
    exchange = Interaction('exchange', space=CellSpace(kind='edges'), laws=_exchange_laws)
    return System(components=[nodes, exchange])


def _swarmalator_laws(n_units: int, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the attraction and repulsion of every unit by the others, weighted by their phases, and its turning."""
    x, theta, other = s.get_value('units.x'), s.get_value('units.theta'), s.get_value('units.other')
    separation = other.x - x
    r = sqrt(separation.dot_product(separation))
    difference = other.theta - theta
    over = Neighborhood('radius', {'radius': SWARM_CUTOFF})
    attraction = (s.get_value('A') + s.get_value('J') * cos(difference)) / r - s.get_value('B') / r**2
    move = neighbors(attraction * separation / n_units, neighborhood=over)
    turn = neighbors(s.get_value('K') * sin(difference) / (n_units * r), neighborhood=over)
    return [
        DynamicLaw(target=s.get_value('units.x', order=1), rate=move),
        DynamicLaw(target=s.get_value('units.theta', order=1), rate=turn),
    ]


def _swarmalators(
    *,
    n_units: int = 100,
    J: float = 1.0,
    K: float = 0.0,
    A: float = 1.0,
    B: float = 1.0,
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the swarmalators `units`, which move and synchronize by their positions and phases."""
    rng = check_random_state(system_params.get('random_state'))
    units = HeadingElement(
        'units',
        x=rng.uniform(-1.0, 1.0, (n_units, 2)),
        theta=rng.uniform(-np.pi, np.pi, n_units),
        n_members=n_units,
        space=ContinuousSpace(n_dim=2),
    )
    coupling = Interaction(
        'coupling',
        constants={'A': A, 'B': B, 'J': J, 'K': K},
        laws=partial(_swarmalator_laws, n_units),
    )
    system_params.setdefault('solver', SWARM_SOLVER)
    return System('system', components=[units, coupling], **system_params)


def _on_off(*, n_realizations: int = 20, random_state: int | None = None) -> System:
    """Return the group `variables` of on-off intermittent variables, driven by a multiplicative noise."""
    drift = IntermittencyInteraction('drift', target='variables')
    variables = Element('variables', states={'x': 1.0}, constants={'n_members': n_realizations})
    return System(components=[variables, drift], random_state=random_state)


def _wander(ant: AgentViewProtocol, system: SystemViewProtocol) -> None:
    """Move an ant to a random neighbouring cell."""
    cells = list(ant.get_neighbor_cells())
    ant.move_to(cells[int(system.random_state.integers(len(cells)))])


def _wandering_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the random step of every ant."""
    return [DynamicLaw(target=s.get_value('colony/ants'), update=_wander)]


def _pheromone_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the diffusion of the pheromone at the rate `D`."""
    return [
        DynamicLaw(
            target=s.get_value('pheromone.level'),
            rate=s.get_value('D') * laplacian(s.get_value('pheromone.level')),
        ),
    ]


def _foraging(*, shape: tuple[int, int] = (20, 10), n_ants: int = 10, random_state: int | None = None) -> System:
    """Return the ants `colony/ants`, which wander on a grid, over the pheromone `ground/pheromone.level`."""
    grid = LatticeSpace(shape, boundary='fixed')
    level = np.zeros(shape)
    level[shape[0] // 2, shape[1] // 2] = 1.0
    pheromone = Element('pheromone', states={'level': level}, space=LatticeSpace(shape, boundary='fixed'))
    diffusion = Interaction('diffusion', constants={'D': 0.05}, laws=_pheromone_laws)
    return System(
        components=[
            DrawingInteraction('search', laws=_wandering_laws),
            System('colony', components=[Element('ants', constants={'n_members': n_ants}, space=grid)], space=grid),
            System('ground', components=[pheromone, diffusion]),
        ],
        random_state=random_state,
    )


@pytest.fixture(scope='session')
def ising_magnetizations() -> dict[int, list[np.ndarray]]:
    """Return equilibrium magnetizations of Ising lattices of every size at every temperature."""
    rng = np.random.default_rng(0)
    return {
        side: [_magnetizations(side, temperature, rng) for temperature in ISING_TEMPERATURES] for side in ISING_SIZES
    }
