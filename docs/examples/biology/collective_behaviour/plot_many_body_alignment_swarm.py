"""
# Many-body alignment swarm

Forty self-propelled agents align with their neighbours through pairs, triples, and quadruples of them. Besides a
Morse force and pairwise alignment, an agent flanked by two neighbours on opposite sides aligns with their mean
velocity, and an agent surrounded by three neighbours aligns with all three, each term of exactly one body order.
"""

# %%
# The example builds `ManyBodyAlignmentSwarmSystem` with forty agents near a lattice in a periodic box, at the preferred
# speed with random headings. Its defaults switch on the 3-body flanking term, `kappa_v = 2`, and the 4-body
# encirclement term, `kappa_4 = 4`. The observer saves every frame with the default blueprint, whose primary view shows
# the agents in the plane.

import itertools
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, exp, oo, sqrt, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.elements import PointElement
from skcomplex.analysis import alignment
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges, neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

NEIGHBOURS = 10


N_DIMS = (2, 3)


class RayleighPropulsionInteraction(Interaction):
    """Rayleigh self-propulsion `x'' = (alpha - beta |x'|^2) x'` of the agents of a swarm.

    It drives every agent to the speed `sqrt(alpha / beta)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents, whose position is `x`.

        alpha:
            The propulsion.

        beta:
            The friction at high speed.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the propulsion of the velocity of every agent.

        Args:
            context:
                The namespace of the agents, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x = s.get_value(f'{self.target}.x')
        velocity = x.diff(t)
        self.laws_ = [
            DynamicLaw(
                target=x.diff(t, 2),
                rate=(s.get_value('alpha') - s.get_value('beta') * velocity.dot_product(velocity)) * velocity,
            ),
        ]


class MorseAlignmentInteraction(Interaction):
    """Morse force and Cucker-Smale alignment between neighbours under a smooth cutoff.

    An agent `i` gains from every neighbour `j` within `R` the acceleration
    `f_c(rho) (U'(rho) r_hat + gamma exp(-rho / l_v) u)`, where `rho` is their distance, `r_hat` the unit vector from
    `i` to `j`, `u` the velocity of `j` relative to `i`, `U(rho) = C_r exp(-rho / l_r) - C_a exp(-rho / l_a)` the Morse
    potential, and `f_c(rho) = (1 - rho^2 / R^2)^2` the smooth cutoff.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents, whose position `x` is a state of order 2.

        R:
            The radius of the neighbourhood and of the cutoff.

        C_r:
            The strength of the repulsion.

        l_r:
            The range of the repulsion.

        C_a:
            The strength of the attraction.

        l_a:
            The range of the attraction.

        gamma:
            The strength of the alignment.

        l_v:
            The range of the alignment.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        R: float = 3.0,
        C_r: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        l_r: Annotated[float, RealSet.open(0, oo)] = 0.5,
        C_a: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        l_a: Annotated[float, RealSet.open(0, oo)] = 2.0,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        l_v: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.R = R
        self.C_r = C_r
        self.l_r = l_r
        self.C_a = C_a
        self.l_a = l_a
        self.gamma = gamma
        self.l_v = l_v

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sum of the Morse forces and the alignments of the neighbours within `R`.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x, other = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.other').x
        offset = other - x
        rho = sqrt(offset.dot_product(offset))
        slope = -s.get_value('C_r') / s.get_value('l_r') * exp(-rho / s.get_value('l_r')) + s.get_value(
            'C_a',
        ) / s.get_value('l_a') * exp(-rho / s.get_value('l_a'))
        cutoff = (1 - rho**2 / self.R**2) ** 2
        term = cutoff * (
            slope * offset / rho + s.get_value('gamma') * exp(-rho / s.get_value('l_v')) * (other.diff(t) - x.diff(t))
        )
        self.laws_ = [
            DynamicLaw(
                target=x.diff(t, 2),
                rate=neighbors(term, neighborhood=Neighborhood('radius', {'radius': self.R})),
            ),
        ]


class FlankingInteraction(Interaction):
    """Three-body alignment of an agent with pairs of neighbours that flank it.

    An agent `i` gains from every pair `j < k` of its neighbours within `R` the acceleration
    `kappa_v g_ij g_ik (1 - r_hat_ij . r_hat_ik) / 2 (u_ij + u_ik) / 2`, where `r_hat_ij` is the unit vector from `i`
    to `j`, `u_ij` the velocity of `j` relative to `i`, and `g(rho) = (1 - rho^2 / R^2)^2 exp(-rho / l_3)` the weight of
    a neighbour at the distance `rho`. Two neighbours on opposite sides weigh most, and two on one side not at all.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents, whose position `x` is a state of order 2.

        R:
            The radius of the neighbourhood and of the cutoff.

        kappa_v:
            The strength of the flanking alignment.

        l_3:
            The range of the weight of a neighbour.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        R: float = 3.0,
        kappa_v: float = 2.0,
        l_3: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.R = R
        self.kappa_v = kappa_v
        self.l_3 = l_3

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sum of the flanking alignments over the pairs of neighbours within `R`.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t, member = context, context.get_value('time'), context.get_value(self.target)
        weight, relative = SR(1), vector(SR, [0] * len(member.x))
        directions = []
        for other in member.others[:2]:
            offset = other.x - member.x
            rho = sqrt(offset.dot_product(offset))
            weight *= (1 - rho**2 / self.R**2) ** 2 * exp(-rho / s.get_value('l_3'))
            directions.append(offset / rho)
            relative += other.x.diff(t) - member.x.diff(t)
        cosine = directions[0].dot_product(directions[1])
        term = s.get_value('kappa_v') * weight * (1 - cosine) / 2 * relative / 2
        self.laws_ = [
            DynamicLaw(
                target=member.x.diff(t, 2),
                rate=hyperedges(term, size=3, neighborhood=Neighborhood('radius', {'radius': self.R})),
            ),
        ]


class EncirclementInteraction(Interaction):
    """Four-body alignment of an agent with triples of neighbours that surround it.

    An agent `i` gains from every triple `j < k < l` of its neighbours within `R` the acceleration
    `kappa_4 g_ij g_ik g_il (1 - |r_hat_ij + r_hat_ik + r_hat_il|^2 / 9) (u_ij + u_ik + u_il) / 3`, where `r_hat_ij`
    is the unit vector from `i` to `j`, `u_ij` the velocity of `j` relative to `i`, and
    `g(rho) = (1 - rho^2 / R^2)^2 exp(-rho / l_3)` the weight of a neighbour at the distance `rho`. Three neighbours
    spread evenly around the agent weigh most.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents, whose position `x` is a state of order 2.

        R:
            The radius of the neighbourhood and of the cutoff.

        kappa_4:
            The strength of the encirclement alignment.

        l_3:
            The range of the weight of a neighbour.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        R: float = 3.0,
        kappa_4: float = 4.0,
        l_3: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.R = R
        self.kappa_4 = kappa_4
        self.l_3 = l_3

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sum of the encirclement alignments over the triples of neighbours within `R`.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t, member = context, context.get_value('time'), context.get_value(self.target)
        zero = vector(SR, [0] * len(member.x))
        weight, directions, relative = SR(1), zero, zero
        for other in member.others[:3]:
            offset = other.x - member.x
            rho = sqrt(offset.dot_product(offset))
            weight *= (1 - rho**2 / self.R**2) ** 2 * exp(-rho / s.get_value('l_3'))
            directions += offset / rho
            relative += other.x.diff(t) - member.x.diff(t)
        term = s.get_value('kappa_4') * weight * (1 - directions.dot_product(directions) / 9) * relative / 3
        self.laws_ = [
            DynamicLaw(
                target=member.x.diff(t, 2),
                rate=hyperedges(term, size=4, neighborhood=Neighborhood('radius', {'radius': self.R})),
            ),
        ]


class ManyBodyAlignmentSwarmSystem(BaseSystem):
    """A swarm of self-propelled agents that align through pairs, triples, and quadruples of neighbours.

    The acceleration of an agent is the sum of terms of one body order each (Gutleb 2026, Eq. 2): the self-propulsion
    `(alpha - beta |v|^2) v`, a Morse force and Cucker-Smale alignment with every neighbour, a 3-body flanking
    alignment with every pair of neighbours weighted by `kappa_v`, and a 4-body encirclement alignment with every
    triple of neighbours weighted by `kappa_4`. The neighbours are the agents within `R`, found again at every
    evaluation, and the smooth cutoff `(1 - rho^2 / R^2)^2` weighs every neighbour at the distance `rho`. With
    `kappa_v = kappa_4 = 0` the swarm is the classical pairwise collective. The agents move in a periodic box that holds
    about ten neighbours around each. The system has the positions `agents.x` and the velocities `agents.x'`.

    Args:
        n_agents:
            The number of agents.

        n_dim:
            The number of dimensions of the space, 2 or 3.

        alpha:
            The propulsion.

        beta:
            The friction at high speed.

        C_r:
            The strength of the repulsion.

        l_r:
            The range of the repulsion.

        C_a:
            The strength of the attraction.

        l_a:
            The range of the attraction.

        gamma:
            The strength of the pairwise alignment.

        l_v:
            The range of the pairwise alignment.

        l_3:
            The range of the weight of a neighbour in the 3-body and 4-body terms.

        kappa_v:
            The strength of the 3-body flanking alignment.

        kappa_4:
            The strength of the 4-body encirclement alignment.

        R:
            The radius of the neighbourhood and of the cutoff.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and headings.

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
        - Gutleb 2026
        - D'Orsogna et al. 2006
        - Cucker and Smale 2007
    """

    _topics = ('swarms', 'many-body interactions', 'alignment', 'self-propulsion')

    def __init__(
        self,
        *,
        n_agents: int = 40,
        n_dim: int = 2,
        alpha: float = 20.0,
        beta: float = 20.0,
        C_r: float = 2.0,
        l_r: float = 0.5,
        C_a: float = 1.0,
        l_a: float = 2.0,
        gamma: float = 1.0,
        l_v: float = 1.0,
        l_3: float = 1.0,
        kappa_v: float = 2.0,
        kappa_4: float = 4.0,
        R: float = 3.0,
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
        self.n_agents = n_agents
        self.n_dim = n_dim
        self.alpha = alpha
        self.beta = beta
        self.C_r = C_r
        self.l_r = l_r
        self.C_a = C_a
        self.l_a = l_a
        self.gamma = gamma
        self.l_v = l_v
        self.l_3 = l_3
        self.kappa_v = kappa_v
        self.kappa_4 = kappa_4
        self.R = R

    def _check(self) -> None:
        """Raise an error for a number of dimensions other than 2 or 3.

        Raises:
            ValidationError:
                The number of dimensions is not 2 or 3.
        """
        super()._check()
        if self.n_dim not in N_DIMS:
            error_msg = f'ManyBodyAlignmentSwarmSystem {self.label!r}: n_dim must be 2 or 3, not {self.n_dim!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the agents and their interactions of every body order."""
        rng = check_random_state(self.random_state)
        spacing = (np.pi * self.R**2 / NEIGHBOURS) ** (1 / self.n_dim)
        sides = int(np.ceil(self.n_agents ** (1 / self.n_dim)))
        sites = np.stack(np.meshgrid(*[np.arange(sides)] * self.n_dim, indexing='ij'), axis=-1)
        sites = sites.reshape(-1, self.n_dim)[: self.n_agents]
        positions = spacing * (sites + rng.uniform(-0.25, 0.25, (self.n_agents, self.n_dim)))
        headings = rng.normal(size=(self.n_agents, self.n_dim))
        speed = np.sqrt(self.alpha / self.beta)
        velocities = speed * headings / np.linalg.norm(headings, axis=1, keepdims=True)
        space = ContinuousSpace(extent=(spacing * sides,) * self.n_dim, boundary='periodic')
        agents = PointElement('agents', x=positions, states={"x'": velocities}, n_members=self.n_agents, space=space)
        propulsion = RayleighPropulsionInteraction('propulsion', target='agents', alpha=self.alpha, beta=self.beta)
        pairs = MorseAlignmentInteraction(
            'pairs',
            target='agents',
            R=self.R,
            C_r=self.C_r,
            l_r=self.l_r,
            C_a=self.C_a,
            l_a=self.l_a,
            gamma=self.gamma,
            l_v=self.l_v,
        )
        flanking = FlankingInteraction('flanking', target='agents', R=self.R, kappa_v=self.kappa_v, l_3=self.l_3)
        encirclement = EncirclementInteraction(
            'encirclement',
            target='agents',
            R=self.R,
            kappa_4=self.kappa_4,
            l_3=self.l_3,
        )
        return System(
            self.label,
            components=[agents, propulsion, pairs, flanking, encirclement],
            space=space,
        )


SYSTEM = 'many_body_alignment_swarm'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    ManyBodyAlignmentSwarmSystem(n_agents=40, random_state=0, backend=NumbaBackend())
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(101) * 0.5)
)

# %%
# Body order by body order
# ------------------------
# The same agents run as the pairwise collective, `kappa_v = kappa_4 = 0`, and as the 3-body collective,
# `kappa_4 = 0`. The polar order, the length of the mean heading, measures how far each collective aligns. All three
# should align into one flock. The many-body terms act only on agents with two or three neighbours around them, so they
# change the path to the flock rather than its end.

pairwise = ManyBodyAlignmentSwarmSystem(n_agents=40, kappa_v=0.0, kappa_4=0.0, random_state=0)
flanking = ManyBodyAlignmentSwarmSystem(n_agents=40, kappa_4=0.0, random_state=0)
collectives = {
    'pairwise': pairwise.set_params(backend=NumbaBackend()).prepare().simulate(horizon=np.arange(101) * 0.5),
    '3-body': flanking.set_params(backend=NumbaBackend()).prepare().simulate(horizon=np.arange(101) * 0.5),
    '2+3+4-body': trajectory,
}
fig, (order, path) = plt.subplots(1, 2, figsize=(11, 4))
for name, run in collectives.items():
    order.plot(run.times, alignment(run, kind='mean-vector').order, label=name)
order.set_ylim(0, 1.05)
order.set_xlabel('time')
order.set_ylabel('polar order')
order.set_title('Alignment of the three collectives')
order.legend()
positions, velocities = trajectory.get_values('agents.x')[-1], trajectory.get_values('agents.x_d1')[-1]
path.quiver(positions[:, 0], positions[:, 1], velocities[:, 0], velocities[:, 1])
path.set_aspect('equal')
path.set_xlabel('x')
path.set_ylabel('y')
path.set_title('Headings of the 2+3+4-body swarm at the end')
fig.tight_layout()
plt.show()

# %%
# Speed
# -----
# The self-propulsion holds every agent near the speed `sqrt(alpha / beta) = 1` in every collective.

speeds = {name: np.linalg.norm(run.get_values('agents.x_d1'), axis=2) for name, run in collectives.items()}
{name: (round(float(value.min()), 2), round(float(value.max()), 2)) for name, value in speeds.items()}

# %%
# Checks
# ------
# The system works as every system of the library must, every body-order term of the drift equals a direct evaluation of
# Eq. 2 with either backend, and the swarm stays finite near its preferred speed for 200 time units.


def _state_and_drift(backend, **arguments):
    """Return the positions, the velocities, and the accelerations of a swarm at its initial state."""
    built = ManyBodyAlignmentSwarmSystem(**arguments).prepare().system_
    problem = PassCompiler(backend=backend).prepare(built).apply().problem_
    state = problem.initial_state
    drift = problem.drift(0.0, state, problem.initial_constants)
    positions, velocities = problem.states.read(state, 'agents.x'), problem.states.read(state, 'agents.x_d1')
    return positions, velocities, problem.states.read(drift, 'agents.x_d1')


def _terms(positions, velocities, swarm):
    """Return the 1-body, 2-body, 3-body, and 4-body terms of Eq. 2 of every agent, evaluated directly.

    The offsets between agents are the minimum images in the periodic box of the swarm.
    """
    size = len(positions)
    side = np.asarray(swarm.prepare().system_.space.prepare().extent_)
    terms = np.zeros((4, *positions.shape))
    for i in range(size):
        v = velocities[i]
        terms[0, i] = (swarm.alpha - swarm.beta * v @ v) * v
        offsets = {j: positions[j] - positions[i] for j in range(size) if j != i}
        offsets = {j: offset - side * np.rint(offset / side) for j, offset in offsets.items()}
        around = [j for j, offset in offsets.items() if np.linalg.norm(offset) <= swarm.R]
        unit = {j: offsets[j] / np.linalg.norm(offsets[j]) for j in around}
        relative = {j: velocities[j] - v for j in around}
        cutoff = {j: (1 - np.linalg.norm(offsets[j]) ** 2 / swarm.R**2) ** 2 for j in around}
        weight = {j: cutoff[j] * np.exp(-np.linalg.norm(offsets[j]) / swarm.l_3) for j in around}
        for j in around:
            rho = np.linalg.norm(offsets[j])
            slope = -swarm.C_r / swarm.l_r * np.exp(-rho / swarm.l_r) + swarm.C_a / swarm.l_a * np.exp(-rho / swarm.l_a)
            terms[1, i] += cutoff[j] * (slope * unit[j] + swarm.gamma * np.exp(-rho / swarm.l_v) * relative[j])
        for j, k in itertools.combinations(around, 2):
            flank = (1 - unit[j] @ unit[k]) / 2 * (relative[j] + relative[k]) / 2
            terms[2, i] += swarm.kappa_v * weight[j] * weight[k] * flank
        for j, k, m in itertools.combinations(around, 3):
            spread = 1 - np.sum((unit[j] + unit[k] + unit[m]) ** 2) / 9
            mean = (relative[j] + relative[k] + relative[m]) / 3
            terms[3, i] += swarm.kappa_4 * weight[j] * weight[k] * weight[m] * spread * mean
    return terms


check_system(ManyBodyAlignmentSwarmSystem(n_agents=40, random_state=0, backend=NumbaBackend()))

for backend in (NumpyBackend(), NumbaBackend()):
    arguments = {'n_agents': 10, 'kappa_v': 0.0, 'kappa_4': 0.0, 'random_state': 3}
    positions, velocities, drift = _state_and_drift(backend, **arguments)
    terms = _terms(positions, velocities, ManyBodyAlignmentSwarmSystem(**arguments))
    assert np.abs(terms[1]).sum() > 0
    np.testing.assert_allclose(drift, terms[0] + terms[1], rtol=0.0, atol=1e-12)

    arguments = {'n_agents': 10, 'random_state': 3}
    positions, velocities, full = _state_and_drift(backend, kappa_v=2.0, kappa_4=4.0, **arguments)
    *_, pairwise_drift = _state_and_drift(backend, kappa_v=0.0, kappa_4=0.0, **arguments)
    *_, flanking_drift = _state_and_drift(backend, kappa_v=2.0, kappa_4=0.0, **arguments)
    *_, encircling_drift = _state_and_drift(backend, kappa_v=0.0, kappa_4=4.0, **arguments)
    terms = _terms(positions, velocities, ManyBodyAlignmentSwarmSystem(kappa_v=2.0, kappa_4=4.0, **arguments))
    assert np.abs(terms[2]).sum() > 0
    assert np.abs(terms[3]).sum() > 0
    np.testing.assert_allclose(pairwise_drift, terms[0] + terms[1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(flanking_drift - pairwise_drift, terms[2], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(encircling_drift - pairwise_drift, terms[3], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(full, terms.sum(axis=0), rtol=0.0, atol=1e-12)

swarm = ManyBodyAlignmentSwarmSystem(n_agents=40, random_state=0)
run = swarm.set_params(backend=NumbaBackend()).prepare().simulate(horizon=np.arange(201.0))
positions, velocities = run.get_values('agents.x'), run.get_values('agents.x_d1')
relative_speeds = np.linalg.norm(velocities, axis=-1) / np.sqrt(swarm.alpha / swarm.beta)
assert np.isfinite(positions).all()
assert np.isfinite(velocities).all()
assert np.abs(relative_speeds - 1).max() < 0.2
