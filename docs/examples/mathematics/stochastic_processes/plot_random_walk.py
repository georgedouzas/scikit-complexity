"""
# Random walk

Six walkers on the integers step left or right with equal probability at exponentially distributed times. Their
paths spread without a preferred direction, and their typical distance from the origin grows only as the square root
of time: diffusion. Walkers on a network visit its nodes in proportion to their degrees.
"""

# %%
# The walkers step at rate 1 without bias for 100 time units. The default blueprint shows their positions as time
# series.

import math
import time
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN, ZZ
from scipy import stats

from shared.checks import check_system, expect_error
from shared.mathematics.networks import NodeRankElement, PagerankInteraction
from skcomplex.analysis import passage
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import both, draw, where
from skcomplex.components.spaces import BaseSpace, ContinuousSpace, NetworkSpace
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state

TIMES = ('continuous', 'discrete')


WALKS = ('line', 'network', 'master')


class RandomWalkerElement(Element):
    """Walkers on the integers, each with its position `x`.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The line the walkers live on, whose axis `x` makes `x` their position, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, ZZ] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x


class RandomStepInteraction(Interaction):
    """Steps of a walker on the integers at the rate `rate`, each up with the probability `bias`.

    The walker steps up at the rate `rate * bias` and down at the rate `rate * (1 - bias)`.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions `x` the steps change.

        rate:
            The rate of steps.

        bias:
            The probability that a step goes up.
    """

    def __init__(self, label: str, *, target: Role = 'walkers', rate: float = 1.0, bias: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.rate = rate
        self.bias = bias

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the steps up and down as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                jumps={'jump': {'frequency': context.get_value('rate') * context.get_value('bias'), 'change': {x: 1}}},
            ),
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('rate') * (1 - context.get_value('bias')),
                        'change': {x: -1},
                    },
                },
            ),
        ]


class DiscreteStepInteraction(Interaction):
    """Steps of a walker on the integers once per step, each up with the probability `bias`.

    Every step moves the walker by `+1` with probability `bias` and by `-1` otherwise. With a floor `f`, the walker
    moves to `max(f, x + step)`, so it reflects at the floor. With absorbing ends `(a, b)`, a walker at `a` or `b`
    stays there.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions `x` the steps change.

        bias:
            The probability that a step goes up.

        absorbing:
            The ends `(a, b)` where a walker stops, or `None` for none.

        floor:
            The lowest position, where a walker reflects, or `None` for none.
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'walkers',
        bias: float = 0.5,
        absorbing: tuple[float, float] | None = None,
        floor: float | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.bias = bias
        self.absorbing = absorbing
        self.floor = floor

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next position of every walker as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        moved = x + 2 * draw('up', 'bernoulli', p=self.bias) - 1
        if self.floor is not None:
            moved = where(moved < self.floor, self.floor, moved)
        if self.absorbing is not None:
            low, high = self.absorbing
            moved = where(both(x > low, x < high), moved, x)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=x, update=moved)]


class NetworkWalkerView(AgentViewProtocol, Protocol):
    """View of a walker on a network, with its values as attributes."""

    steps: float


class NetworkWalkerElement(Element):
    """Walkers on the nodes of a network, each with its number `steps` of steps taken.

    Args:
        label:
            The label of the walkers.

        steps:
            The initial number of steps taken, one per walker or shared.

        states:
            Further values by name, such as the node `node` of every walker, or `None` for none.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The network the walkers live on, which their values `node` place them in, or `None` for the space of the
            system.
    """

    _visual = ('agents', {'color_by': 'steps'})

    def __init__(
        self,
        label: str,
        *,
        steps: Annotated[object, NN] = 0.0,
        states: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, states=states, space=space)
        self.n_members = n_members
        self.steps = steps


class NetworkStepInteraction(Interaction):
    """Step of a walker on a network to a neighbouring node drawn uniformly, counted in `steps`.

    Every walker runs the rule once per step.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers that step.
    """

    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of every walker as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=context.get_value(self.target), update=self._step)]

    def _step(self, agent: NetworkWalkerView, system: SystemView) -> None:
        """Move a walker to a random neighbouring node and count the step."""
        nodes = agent.get_neighbor_cells()
        if nodes:
            agent.move_to(nodes[int(system.random_state.integers(len(nodes)))])
            agent.steps += 1


class RandomWalkSystem(BaseSystem):
    """Independent walkers on the integers or on the nodes of a network.

    On the integers, `walk='line'`, the walk runs in continuous time by default: every walker steps up at rate
    `rate * bias` and down at rate `rate * (1 - bias)`, so its mean moves with velocity `rate (2 bias - 1)` and its
    variance grows as `4 rate bias (1 - bias) t`. In discrete time every walker steps by `+1` with probability `bias` or
    `-1` otherwise once per unit of time, and it may stop at absorbing ends, as in the gambler's ruin, or reflect at a
    floor. The system has the positions `walkers.x`.

    On a network, `walk='network'`, every walker steps once per unit of time to a neighbouring node drawn uniformly, so
    the walkers visit every node of a connected graph in proportion to its degree. The system has the group `walkers`,
    whose node is the state `walkers.node`, so the start data `prepare({'walkers.node': nodes})` also chooses where they
    start. With `walk='master'` the system evolves instead the probability `p_i` of a walker at every node by the master
    equation `p(t + 1) = p(t) P` with `P = D^-1 A`, the PageRank iteration without jumps, and the probability is the
    state `nodes.rank` of the group `nodes`. It tends to `k_i / 2 L` on a connected graph that is not bipartite. The
    master equation needs an undirected graph without isolated nodes, so that `P` is stochastic, and it reads no
    `n_walkers`.

    Args:
        n_walkers:
            The number of walkers.

        walk:
            `'line'` for walkers on the integers, `'network'` for walkers on the nodes of a graph, or `'master'` for
            the probability of a walker at every node of a graph.

        graph:
            The undirected NetworkX graph of the walks on a network, or `None` for Zachary's karate club.

        rate:
            The rate of steps of a walker on the line in continuous time.

        bias:
            The probability that a step on the line goes up.

        time:
            The time of the steps on the line, `'continuous'` for steps at the times of a Poisson process of rate
            `rate` or `'discrete'` for one step per unit of time.

        start:
            The initial position of every walker on the line, or `None` for 0. On a network, the node every walker
            starts at, a sequence of one node per walker, or `None` for nodes drawn uniformly. In the master equation a
            node gives the probability 1 at that node, a sequence the share of its entries at every node, and `None`
            the uniform law.

        absorbing:
            The ends `(a, b)` where a walker on the line stops for good, or `None` for none. It needs
            `time='discrete'`.

        floor:
            The lowest position on the line, so a walker moves to `max(floor, x + step)`, or `None` for none. It needs
            `time='discrete'`.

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
            The walk or the time is unknown, a setting does not apply to the walk, the absorbing ends or the floor come
            in continuous time, a sequence of start nodes has not one node per walker, or the master equation runs on a
            directed graph or one with an isolated node.

    References:
        - Pearson 1905
        - Argun et al. 2021
        - Charbonneau 2017
        - Thurner et al. 2018
        - Jensen 2023
    """

    _topics = ('random walk', 'jump process', 'diffusion', 'network', 'agents', 'master equation')

    def __init__(
        self,
        *,
        n_walkers: int = 100,
        walk: str = 'line',
        graph: nx.Graph | None = None,
        rate: float = 1.0,
        bias: float = 0.5,
        time: str = 'continuous',
        start: object = None,
        absorbing: tuple[float, float] | None = None,
        floor: float | None = None,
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
        self.n_walkers = n_walkers
        self.walk = walk
        self.graph = graph
        self.rate = rate
        self.bias = bias
        self.time = time
        self.start = start
        self.absorbing = absorbing
        self.floor = floor

    def _check(self) -> None:
        """Raise an error for an unknown walk or time, or a setting the walk does not take.

        Raises:
            ValidationError:
                The walk or the time is unknown, the bias lies outside `[0, 1]`, a graph comes with the line, the
                time, the absorbing ends or the floor come with a network, or the absorbing ends or the floor come in
                continuous time.
        """
        super()._check()
        name = type(self).__name__
        for option, value, allowed in (('walk', self.walk, WALKS), ('time', self.time, TIMES)):
            if value not in allowed:
                error_msg = f'Unknown {option} {value!r} of {name}. Use one of {", ".join(allowed)}.'
                raise ValidationError(error_msg)
        if not 0 <= self.bias <= 1:
            error_msg = f'The bias of {name} must lie in [0, 1], not {self.bias!r}.'
            raise ValidationError(error_msg)
        if self.walk == 'line' and self.graph is not None:
            error_msg = f"The graph of {name} needs a walk on a network. Give walk='network' or walk='master'."
            raise ValidationError(error_msg)
        line_settings = self.time != TIMES[0] or self.absorbing is not None or self.floor is not None
        if self.walk != 'line' and line_settings:
            error_msg = f"The time, the absorbing ends and the floor of {name} need walk='line'."
            raise ValidationError(error_msg)
        if self.time == 'continuous' and (self.absorbing is not None or self.floor is not None):
            error_msg = (
                f"The absorbing ends and the floor of {name} need steps once per unit of time. Give time='discrete'."
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the walkers and their steps, or of the master equation."""
        if self.walk == 'line':
            walkers = RandomWalkerElement(
                'walkers',
                x=0.0 if self.start is None else float(cast(float, self.start)),
                n_members=self.n_walkers,
                space=ContinuousSpace(n_dim=1),
            )
            return System(self.label, components=[walkers, self._get_steps()])
        graph = nx.karate_club_graph() if self.graph is None else self.graph
        if self.walk == 'master':
            return self._get_master_system(graph)
        space = NetworkSpace(graph)
        walkers = NetworkWalkerElement(
            'walkers',
            states={'node': self._get_start_nodes(graph)},
            n_members=self.n_walkers,
            space=space,
        )
        return System(
            self.label,
            components=[walkers, NetworkStepInteraction('walk', target='walkers')],
            space=space,
        )

    def _get_steps(self) -> Interaction:
        """Return the steps of the walkers on the line in the chosen time."""
        if self.time == 'discrete':
            return DiscreteStepInteraction(
                'steps',
                target='walkers',
                bias=self.bias,
                absorbing=self.absorbing,
                floor=self.floor,
            )
        return RandomStepInteraction('steps', target='walkers', rate=self.rate, bias=self.bias)

    def _get_start_nodes(self, graph: nx.Graph) -> list[object]:
        """Return the node every walker on a network starts at.

        Args:
            graph:
                The NetworkX graph the walkers walk on.

        Returns:
            nodes:
                The start node of every walker.

        Raises:
            ValidationError:
                A sequence of start nodes has not one node per walker.
        """
        nodes = list(graph.nodes)
        if self.start is None:
            drawn = check_random_state(self.random_state).integers(len(nodes), size=self.n_walkers)
            return [nodes[int(index)] for index in drawn]
        if self.start in graph:
            return [self.start] * self.n_walkers
        given = list(cast(Sequence[object], self.start))
        if len(given) != self.n_walkers:
            error_msg = (
                f'The walkers of {type(self).__name__} start at {len(given)} nodes, but there are {self.n_walkers} '
                'walkers. Give one start node per walker, or one node for all of them.'
            )
            raise ValidationError(error_msg)
        return given

    def _get_master_start(self, graph: nx.Graph) -> Array:
        """Return the probability of a walker at every node at the start of the master equation.

        It is 1 at a start node, the share of the entries of a sequence of start nodes, or uniform without a start.
        """
        nodes = list(graph.nodes)
        if self.start is None:
            return np.full(len(nodes), 1 / len(nodes))
        given = [self.start] if self.start in graph else list(cast(Sequence[object], self.start))
        counts = np.array([given.count(node) for node in nodes], dtype=float)
        return counts / counts.sum()

    def _get_master_system(self, graph: nx.Graph) -> System:
        """Return the master equation `p(t + 1) = p(t) P` of the probability of a walker at every node.

        Args:
            graph:
                The NetworkX graph the walkers walk on.

        Returns:
            system:
                The system of the probability of a walker at every node.

        Raises:
            ValidationError:
                The graph is directed or has an isolated node, so `P` is not stochastic.
        """
        degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
        if graph.is_directed() or not degrees.all():
            error_msg = (
                f'The master equation of {type(self).__name__} needs an undirected graph without isolated nodes, so '
                "that every row of the transition matrix sums to 1. Give such a graph, or use walk='network'."
            )
            raise ValidationError(error_msg)
        size = graph.number_of_nodes()
        nodes = NodeRankElement('nodes', rank=self._get_master_start(graph), degree=degrees, space=NetworkSpace(graph))
        return System(
            self.label,
            components=[nodes, PagerankInteraction('links', target='nodes', damping=1.0, n_nodes=size)],
        )


SYSTEM = 'random_walk'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    RandomWalkSystem(n_walkers=6, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# Diffusive spreading
# -------------------
# Each step moves a walker by ±1 and steps come at rate 1, so over 2000 walkers the mean position should stay at 0 and
# the variance should grow as `t`, with or without bias, since steps come as a Poisson stream of unit jumps. The
# positions at `t = 100` should follow the Gaussian of variance 100, and with a bias of 0.7 to the right the mean
# should drift at `2 * 0.7 - 1 = 0.4` per unit time.

fig, (spread, distribution) = plt.subplots(1, 2, figsize=(11, 4))
for bias in (0.5, 0.7):
    run = RandomWalkSystem(n_walkers=2000, bias=bias, random_state=1).prepare().simulate(horizon=np.arange(101))
    positions = run.get_values('walkers.x')
    spread.plot(run.times, positions.var(axis=1), label=f'variance, bias {bias}')
    spread.plot(run.times, positions.mean(axis=1), '--', label=f'mean, bias {bias}')
    if bias == 0.5:
        final = positions[-1]
spread.plot([0, 100], [0, 100], 'k:', label='t')
spread.plot([0, 100], [0, 40], 'k-.', label='0.4 t')
spread.set_xlabel('time')
spread.set_ylabel('position statistics')
spread.set_title('Variance grows as t')
spread.legend(fontsize=8)
grid = np.arange(-40, 41)
distribution.hist(final, bins=np.arange(-40.5, 41.5, 2), density=True, label='simulated, unbiased, t = 100')
distribution.plot(grid, stats.norm.pdf(grid, 0, 10), 'k', label='Gaussian, variance 100')
distribution.set_xlabel('position')
distribution.set_ylabel('probability')
distribution.set_title('Positions are Gaussian')
distribution.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Walks on a network
# ------------------
# With `walk='network'` every walker steps once per unit of time to a neighbouring node drawn uniformly. Two hundred
# walkers start at random nodes of Zachary's karate club and take 200 steps.

graph = nx.karate_club_graph()
trajectory = (
    RandomWalkSystem(walk='network', graph=graph, n_walkers=200, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201.0))
)

# %%
# Occupation proportional to degree
# ---------------------------------
# The stationary distribution of a random walk on an undirected graph is `π_i = k_i / 2m`, for the degree `k_i` and
# `m` links. The share of walker-steps on each node, counted after 20 steps of transient, should match it, so the
# hubs 0 and 33 should hold about 5 and 6 times the share of a node of degree 3.

nodes = np.concatenate(
    [
        np.asarray(trajectory.get_agents('walkers', frame).locations).ravel()
        for frame in range(20, len(trajectory.times))
    ],
)
share = np.bincount(nodes.astype(int), minlength=graph.number_of_nodes()) / nodes.size
degree = np.array([graph.degree(node) for node in graph.nodes])
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(degree / (2 * graph.number_of_edges()), share, 'o', label='nodes')
line = np.array([0, degree.max() / (2 * graph.number_of_edges())])
ax.plot(line, line, 'k--', label=r'$\pi_i = k_i / 2m$')
ax.set_xlabel(r'degree share $k_i / 2m$')
ax.set_ylabel('share of walker-steps')
ax.set_title('Walkers visit nodes in proportion to their degree')
ax.legend()
plt.show()

# %%
# Master equation and return times
# --------------------------------
# With `walk='master'` the system evolves the probability `p_i` of one walker at every node by `p(t + 1) = p(t) P`
# with `P = D^-1 A`, here started at node 0 with `start=0`. It should forget its start and tend to `k_i / 2m`, the law
# the walkers sampled above. The mean time between two visits of a node is then `2m / k_i`, which `passage` gives
# exactly from the graph, and walkers started together at node 0 should come back to it after that time on average.

master = (
    RandomWalkSystem(walk='master', graph=graph, start=0, random_state=0).prepare().simulate(horizon=np.arange(61.0))
)
ranks = master.get_values('nodes.rank')
stationary = degree / (2 * graph.number_of_edges())
returns = passage(graph, kind='mean-return-times').mean_return_times
walk = (
    RandomWalkSystem(walk='network', graph=graph, n_walkers=500, start=0, random_state=1)
    .prepare()
    .simulate(horizon=np.arange(401.0))
)
visits = np.asarray(walk.get_values('walkers.node'))[1:] == 0
first = np.where(visits.any(axis=0), visits.argmax(axis=0) + 1, np.nan)
fig, (law, back) = plt.subplots(1, 2, figsize=(11, 4))
law.semilogy(master.times, np.abs(ranks - stationary).sum(axis=1))
law.set_xlabel('step t')
law.set_ylabel(r'$\sum_i |p_i(t) - k_i / 2m|$')
law.set_title('The master equation forgets its start')
back.bar(degree, returns, width=0.6, color='tab:blue', label=r'$2m / k_i$ of passage')
back.axhline(np.nanmean(first), color='k', linestyle='--', label=f'walkers back at node 0: {np.nanmean(first):.1f}')
back.set_xlabel('degree k_i')
back.set_ylabel('mean return time')
back.set_title('Mean return times of the karate club')
back.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the random walks on lines and graphs spread, stop, and
# settle as their walk and time say.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(RandomWalkSystem(n_walkers=6, random_state=0))

# Check that the variance of unbiased walkers grows as `rate t` and biased walkers drift as `rate (2 bias - 1)`.
positions = _run(RandomWalkSystem(n_walkers=500, random_state=0), 50).get_values('walkers.x')[-1]
assert abs(positions.mean()) < 1.0
np.testing.assert_allclose(positions.var(), 50, rtol=0.15, atol=0.0)
np.testing.assert_allclose(
    _run(RandomWalkSystem(n_walkers=500, bias=0.75, random_state=0), 50).get_values('walkers.x')[-1].mean(),
    25,
    rtol=0.1,
    atol=0.0,
)

# Check that discrete walkers move by one at every step and spread with variance `t`.
positions = _run(RandomWalkSystem(n_walkers=2000, time='discrete', start=5, random_state=0), 100).get_values(
    'walkers.x',
)
assert (np.abs(np.diff(positions, axis=0)) == 1).all()
np.testing.assert_allclose(positions[-1].mean(), 5, rtol=0.0, atol=1)
np.testing.assert_allclose(positions[-1].var(), 100, rtol=0.1, atol=0.0)

# Check that fair walkers from 3 absorbed at 0 or 10 reach 10 with probability 0.3 and then stay.
walk = RandomWalkSystem(n_walkers=4000, time='discrete', start=3, absorbing=(0, 10), random_state=0)
positions = _run(walk, 500).get_values('walkers.x')
assert set(positions[-1].tolist()) == {0.0, 10.0}
np.testing.assert_allclose((positions[-1] == 10).mean(), 0.3, rtol=0.0, atol=0.03)
assert ((positions[-2] == 10) <= (positions[-1] == 10)).all()

# Check that walkers floored at 0 stay nonnegative and sit at 0 with the stationary share `1 - p / q`.
positions = _run(
    RandomWalkSystem(n_walkers=4000, time='discrete', bias=0.4, floor=0, random_state=0),
    300,
).get_values('walkers.x')
assert positions.min() == 0
np.testing.assert_allclose((positions[-1] == 0).mean(), 1 - 0.4 / 0.6, rtol=0.0, atol=0.03)

# Check that a thousand walkers over ten thousand steps run in seconds.
start = time.perf_counter()
positions = _run(RandomWalkSystem(n_walkers=1000, time='discrete', random_state=0), 10**4).get_values('walkers.x')
assert positions.shape == (10**4 + 1, 1000)
assert time.perf_counter() - start < 20

# Check that absorbing ends or a floor in continuous time raise a validation error naming the discrete time.
for boundary in [{'absorbing': (0, 10)}, {'floor': 0}]:
    with expect_error(ValidationError, "time='discrete'"):
        RandomWalkSystem(**boundary).prepare()

# Check that random walkers occupy the nodes of a connected graph in proportion to their degrees.
graph = nx.karate_club_graph()
trajectory = _run(RandomWalkSystem(walk='network', graph=graph, n_walkers=200, random_state=0), 100)
nodes = np.concatenate([trajectory.get_agents('walkers', frame).locations for frame in range(20, 101)])
visits = np.bincount(np.ravel(nodes).astype(int), minlength=graph.number_of_nodes())
degrees = np.array([degree for _, degree in graph.degree()])
assert np.corrcoef(visits, degrees)[0, 1] > 0.95

# Check that walkers started at node 3 of a cycle sit there in the first frame and at 2 or 4 in the second.
trajectory = (
    RandomWalkSystem(walk='network', graph=nx.cycle_graph(10), n_walkers=5, start=3, random_state=0)
    .prepare()
    .simulate(horizon=1)
)
nodes = trajectory.get_values('walkers.node')
assert nodes[0].tolist() == [3] * 5
assert set(nodes[1].tolist()) <= {2, 4}

# Check that a sequence of start nodes places one walker each, and that drawn nodes follow the seed.
graph = nx.cycle_graph(10)
given = (
    RandomWalkSystem(walk='network', graph=graph, n_walkers=3, start=[1, 5, 7], random_state=0)
    .prepare()
    .simulate(horizon=0)
)
first = RandomWalkSystem(walk='network', graph=graph, n_walkers=20, random_state=1).prepare().simulate(horizon=0)
again = RandomWalkSystem(walk='network', graph=graph, n_walkers=20, random_state=1).prepare().simulate(horizon=0)
assert given.get_values('walkers.node')[0].tolist() == [1, 5, 7]
assert first.get_values('walkers.node')[0].tolist() == again.get_values('walkers.node')[0].tolist()
assert len(set(first.get_values('walkers.node')[0].tolist())) > 1

# Check that `initial_state` places the walkers at the nodes it names.
system = RandomWalkSystem(walk='network', graph=nx.cycle_graph(10), n_walkers=5, random_state=0).prepare()
trajectory = system.prepare({'walkers.node': [0, 0, 1, 1, 2]}).simulate(horizon=1)
assert trajectory.get_agents('walkers', 0).locations.tolist() == [0, 0, 1, 1, 2]

# Check that a sequence of start nodes needs one node per walker.
with expect_error(ValidationError, '2 nodes, but there are 5 walkers'):
    RandomWalkSystem(walk='network', graph=nx.cycle_graph(10), n_walkers=5, start=[0, 1], random_state=0).prepare()

# Check that `p(t + 1) = p(t) P` from node 0 stays normalized and ends within `1e-6` of `k_i / 2 L`.
graph = nx.karate_club_graph()
system = RandomWalkSystem(walk='master', graph=graph, start=0, random_state=0).prepare()
ranks = system.simulate(horizon=500).get_values('nodes.rank')
degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
assert ranks[0].tolist() == [1.0] + [0.0] * 33
np.testing.assert_allclose(ranks.sum(axis=1), 1.0, atol=1e-12)
np.testing.assert_allclose(ranks[-1], degrees / degrees.sum(), atol=1e-6)

# Check that a directed graph or a graph with an isolated node raises an error in the master equation.
for graph in [nx.DiGraph([(0, 1), (1, 0)]), nx.empty_graph(3)]:
    with expect_error(ValidationError, 'undirected graph without isolated nodes'):
        RandomWalkSystem(walk='master', graph=graph, random_state=0).prepare()

# Check that an unknown walk raises an error that names the system and lists the walks.
with expect_error(ValidationError, r"walk 'fokker-planck' of RandomWalkSystem.*line, network, master"):
    RandomWalkSystem(walk='fokker-planck', random_state=0).prepare()

# Check that a setting of another walk or time, or a bias out of range, raises an error that names it.
for settings, message in [
    ({'graph': nx.cycle_graph(3)}, r"graph of RandomWalkSystem needs a walk on a network"),
    ({'walk': 'network', 'time': 'discrete'}, r"floor of RandomWalkSystem need walk='line'"),
    ({'absorbing': (0, 10)}, r"floor of RandomWalkSystem need steps once per unit of time"),
    ({'bias': 1.5}, r'bias of RandomWalkSystem must lie in \[0, 1\]'),
]:
    with expect_error(ValidationError, message):
        RandomWalkSystem(**settings).prepare()
