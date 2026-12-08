"""Stochastic process systems of walks.

The module covers random walks on the integers and on networks, persistent and autoregressive walks, and diffusions.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN, ZZ, sqrt

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, JumpLaw, NoiseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import both, draw, where
from ....core.components.spaces import BaseSpace, ContinuousSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ...general.dynamics import RelaxationInteraction
from ..common.networks import NodeRankElement, PagerankInteraction

TIMES = ('continuous', 'discrete')
WALKS = ('line', 'network', 'master')


class MemoryWalkerElement(Element):
    """Walkers on the real line, each with its position `x` and its velocity `v`.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        v:
            The initial velocity, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The line the walkers live on, whose axis `x` makes `x` their position, or `None`.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import MemoryWalkerElement
        >>> MemoryWalkerElement('walker', v=0.3).v
        0.3
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        v: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.v = v


class MemoryStepInteraction(Interaction):
    """Step of a walk whose velocity is an autoregressive process, `x <- x + v` and `v <- alpha v + xi`.

    The noise `xi` is normal with mean 0 and deviation `sigma`, drawn anew at every step for every walker.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions `x` and velocities `v` the step sets.

        alpha:
            The memory of the velocity.

        sigma:
            The deviation of the noise of the velocity.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import MemoryStepInteraction
        >>> MemoryStepInteraction('step', alpha=0.3).alpha
        0.3
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', alpha: float = 0.5, sigma: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next position and the next velocity as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, v = context.target.x, context.target.v
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, x + v),
            UpdateLaw(v, context.alpha * v + draw('xi', 'norm', loc=0, scale=context.sigma)),
        ]


class PersistentWalkerElement(Element):
    """Walkers on the integers, each with its direction `d = ±1` and its position `x`.

    Args:
        label:
            The label of the walkers.

        d:
            The initial direction, 1 or -1, one per walker or shared.

        x:
            The initial position, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The line the walkers live on, whose axis `x` makes `x` their position, or `None`.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import PersistentWalkerElement
        >>> PersistentWalkerElement('walker', d=-1.0).d
        -1.0
    """

    def __init__(
        self,
        label: str,
        *,
        d: Annotated[object, ZZ] = 1.0,
        x: Annotated[object, ZZ] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.d = d
        self.x = x


class PersistentStepInteraction(Interaction):
    """Step of a persistent walk, `x <- x + d`, whose direction `d` reverses with the probability `1 - persistence`.

    The reversal is drawn anew at every step for every walker.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose directions `d` and positions `x` the step sets.

        persistence:
            The probability of keeping the direction at a step.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import PersistentStepInteraction
        >>> PersistentStepInteraction('step', persistence=0.9).persistence
        0.9
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', persistence: float = 0.8) -> None:
        super().__init__(label)
        self.target = target
        self.persistence = persistence

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next direction and the next position as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        d, x = context.target.d, context.target.x
        self.laws_: list[BaseLaw] = [
            UpdateLaw(d, d * (1 - 2 * draw('turn', 'bernoulli', p=1 - context.persistence))),
            UpdateLaw(x, x + d),
        ]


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

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import RandomWalkerElement
        >>> RandomWalkerElement('walker', x=2.0).x
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, ZZ] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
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

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import RandomStepInteraction
        >>> RandomStepInteraction('steps', bias=0.7).bias
        0.7
    """

    _law_classes = (JumpLaw,)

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
        x = context.target.x
        self.laws_: list[BaseLaw] = [
            JumpLaw(context.rate * context.bias, {x: 1}),
            JumpLaw(context.rate * (1 - context.bias), {x: -1}),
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

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import DiscreteStepInteraction
        >>> DiscreteStepInteraction('steps', absorbing=(0, 10)).absorbing
        (0, 10)
    """

    _law_classes = (UpdateLaw,)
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
        x = context.target.x
        moved = x + 2 * draw('up', 'bernoulli', p=self.bias) - 1
        if self.floor is not None:
            moved = where(moved < self.floor, self.floor, moved)
        if self.absorbing is not None:
            low, high = self.absorbing
            moved = where(both(x > low, x < high), moved, x)
        self.laws_: list[BaseLaw] = [UpdateLaw(x, moved)]


class WeakeningParticleElement(Element):
    """Particles on the real line, each with its position `x`.

    Args:
        label:
            The label of the particles.

        x:
            The initial position, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

        space:
            The line the particles live on, whose axis `x` makes `x` their position, or `None`.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import WeakeningParticleElement
        >>> WeakeningParticleElement('particle', x=0.5).x
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class WeakeningForceInteraction(Interaction):
    """Brownian motion in a restoring force that weakens with distance, `dx = -k x / (1 + x²/ℓ²) dt + √(2D) dW`.

    Args:
        label:
            The label of the interaction.

        target:
            The particles whose positions `x` the force and the noise move.

        k:
            The stiffness of the force near the origin.

        ell:
            The distance where the force starts to weaken.

        D:
            The diffusion coefficient.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import WeakeningForceInteraction
        >>> WeakeningForceInteraction('force', D=0.5).D
        0.5
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'particles',
        k: float = 1.0,
        ell: float = 1.0,
        D: float = 0.25,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.ell = ell
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the restoring force and the noise as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        self.laws_: list[BaseLaw] = [
            RateLaw(x, -context.k * x / (1 + (x / context.ell) ** 2)),
            NoiseLaw(x, sqrt(2 * context.D)),
        ]


class AgeingWalkerView(AgentViewProtocol, Protocol):
    """View of an ageing walker, with its values as attributes."""

    x: float
    ups: float


class AgeingWalkerElement(Element):
    """Walkers on the integers, each with its position `x` and its number `ups` of up steps.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        ups:
            The initial number of up steps, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import AgeingWalkerElement
        >>> AgeingWalkerElement('walkers', ups=3.0, n_members=10).ups
        3.0
    """

    _visual = ('agents', {'color_by': 'x'})

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, ZZ] = 0.0,
        ups: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.ups = ups


class AgeingStepInteraction(Interaction):
    """Step of an ageing walker, up with the probability `p / (1 + k)^nu` after `k` up steps and down otherwise.

    Every walker runs the rule once per step. The rule decays the up probability, and is not the ageing walk of Thurner
    et al. (2018), which `PersistentAgeingStepInteraction` steps.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions `x` and numbers `ups` of up steps the rule sets.

        p:
            The probability of the first up step.

        nu:
            The exponent of the decay of the up probability with the number of up steps.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import AgeingStepInteraction
        >>> AgeingStepInteraction('step', nu=0.5).nu
        0.5
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', p: float = 0.5, nu: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.p = p
        self.nu = nu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of every walker as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._step)]

    def _step(self, agent: AgeingWalkerView, system: SystemView) -> None:
        """Step one walker up or down, counting its up steps."""
        up = float(system.random_state.random() < self.p / (1 + agent.ups) ** self.nu)
        agent.ups += up
        agent.x += 2 * up - 1


class PersistentAgeingWalkerView(AgentViewProtocol, Protocol):
    """View of a persistent ageing walker, with its values as attributes."""

    x: float
    d: float
    hold: float
    steps: float
    decisions: float


class PersistentAgeingWalkerElement(Element):
    """Walkers on the integers that keep a direction for longer and longer.

    Each walker has its position `x`, its direction `d`, the steps `hold` left before its next decision, the steps
    `steps` it has taken, and the decisions `decisions` it has made.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        d:
            The initial direction, 1 or -1, one per walker or shared.

        hold:
            The initial number of steps left before the next decision, one per walker or shared.

        steps:
            The initial number of steps taken, one per walker or shared.

        decisions:
            The initial number of decisions, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import PersistentAgeingWalkerElement
        >>> PersistentAgeingWalkerElement('walkers', n_members=10).decisions
        0.0
    """

    _visual = ('agents', {'color_by': 'x'})

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, ZZ] = 0.0,
        d: Annotated[object, ZZ] = 1.0,
        hold: Annotated[object, NN] = 0.0,
        steps: Annotated[object, NN] = 0.0,
        decisions: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.d = d
        self.hold = hold
        self.steps = steps
        self.decisions = decisions


class PersistentAgeingStepInteraction(Interaction):
    """Step of the ageing walk of Thurner et al., which keeps a direction drawn at step `t` for `ceil(t^beta)` steps.

    At step `t`, counted from 1, a walker with no steps left draws the direction `d = ±1` with equal probability,
    counts one decision, and holds the direction for `ceil(t^beta)` steps. Every walker then moves by `d`.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose positions, directions, holds, steps, and decisions the rule sets.

        beta:
            The exponent of the growth of the time a direction is held, from 0 for a simple random walk to below 1.

    References:
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import PersistentAgeingStepInteraction
        >>> PersistentAgeingStepInteraction('step', beta=0.3).beta
        0.3
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'walkers', beta: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of every walker as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._step)]

    def _step(self, agent: PersistentAgeingWalkerView, system: SystemView) -> None:
        """Move one walker by its direction, drawing a new one when it holds no more steps."""
        step = agent.steps + 1
        if agent.hold <= 0:
            agent.d = float(system.random_state.choice([-1.0, 1.0]))
            agent.decisions += 1
            agent.hold = float(math.ceil(step**self.beta))
        agent.x += agent.d
        agent.hold -= 1
        agent.steps = step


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

        values:
            Further values by name, such as the node `node` of every walker, or `None` for none.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The network the walkers live on, which their values `node` place them in, or `None` for the space of the
            system.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import NetworkWalkerElement
        >>> NetworkWalkerElement('walkers', n_members=5).n_members
        5
    """

    _visual = ('agents', {'color_by': 'steps'})

    def __init__(
        self,
        label: str,
        *,
        steps: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.steps = steps


class NetworkStepInteraction(Interaction):
    """Step of a walker on a network to a neighbouring node drawn uniformly, counted in `steps`.

    Every walker runs the rule once per step.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers that step.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import NetworkStepInteraction
        >>> NetworkStepInteraction('walk').target
        'walkers'
    """

    _law_classes = (UpdateLaw,)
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
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._step)]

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

    `simulate()` runs to time 100 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import RandomWalkSystem
        >>> RandomWalkSystem(n_walkers=20).prepare().system_.elements[0].n_members
        20
        >>> walk = RandomWalkSystem(
        ...     n_walkers=4, time='discrete', start=3, absorbing=(0, 10), random_state=0).prepare()
        >>> walk.simulate(horizon=1).get_values('walkers.x')[-1].tolist()
        [2.0, 4.0, 2.0, 4.0]
        >>> import networkx as nx
        >>> walk = RandomWalkSystem(
        ...     n_walkers=2, walk='network', graph=nx.cycle_graph(6), start=0, random_state=0)
        >>> walk.prepare().simulate(horizon=1).get_values('walkers.node')[0].tolist()
        [0, 0]
    """

    _horizon = np.arange(101.0)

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
            return System(self.label, elements=[walkers], interactions=[self._get_steps()])
        graph = nx.karate_club_graph() if self.graph is None else self.graph
        if self.walk == 'master':
            return self._get_master_system(graph)
        space = NetworkSpace(graph)
        walkers = NetworkWalkerElement(
            'walkers',
            values={'node': self._get_start_nodes(graph)},
            n_members=self.n_walkers,
            space=space,
        )
        return System(
            self.label,
            elements=[walkers],
            interactions=[NetworkStepInteraction('walk', target='walkers')],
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
            elements=[nodes],
            interactions=[PagerankInteraction('links', target='nodes', damping=1.0, n_nodes=size)],
        )


class WeakeningOrnsteinUhlenbeckSystem(BaseSystem):
    """Brownian particles held by a restoring force that weakens with distance.

    The particles follow `dx = -k x / (1 + x²/ℓ²) dt + √(2D) dW`. Near the origin the force is that of an
    Ornstein-Uhlenbeck process, and far from it the force decays as `1 / x`, so the stationary density `(1 + x²/ℓ²)^(-k
    ℓ² / 2D)` has power-law tails. The system has the positions `particles.x`.

    `simulate()` runs to time 50 in frames 0.05 apart by default.

    Args:
        n_particles:
            The number of independent particles, all started at the origin.

        k:
            The stiffness of the force near the origin.

        ell:
            The distance where the force starts to weaken.

        D:
            The diffusion coefficient.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import WeakeningOrnsteinUhlenbeckSystem
        >>> WeakeningOrnsteinUhlenbeckSystem(n_particles=10).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(1001) * 0.05

    _topics = ('random walk', 'sde', 'heavy tails', 'power law')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        k: float = 1.0,
        ell: float = 1.0,
        D: float = 0.25,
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
        self.n_particles = n_particles
        self.k = k
        self.ell = ell
        self.D = D

    def _build_system(self) -> System:
        """Return the system of the particles on a line and the force that holds them."""
        particles = WeakeningParticleElement('particles', n_members=self.n_particles, space=ContinuousSpace(n_dim=1))
        restoring = WeakeningForceInteraction('restoring', target='particles', k=self.k, ell=self.ell, D=self.D)
        return System(self.label, elements=[particles], interactions=[restoring])


class OrnsteinUhlenbeckSystem(BaseSystem):
    """Brownian particles pulled back to a mean, sampled exactly at the time between frames.

    The particles follow the Ornstein-Uhlenbeck process `dx = -k (x - mu) dt + √(2D) dW`, each on its own, from `mu`.
    Over a time `h` the process moves exactly to a Gaussian of mean `mu + a (x - mu)` and variance `D (1 - a²) / k`,
    with `a = e^(-k h)`, so the default solver, `ExactLinearSDESolver`, draws every frame from this law and the time
    between frames is the sampling step and nothing else. The variance settles at `D / k`, and the autocorrelation of
    a particle decays as `e^(-k |t|)`. The system has the positions `particles.x`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        n_particles:
            The number of independent particles, all started at `mu`.

        k:
            The rate at which a particle returns to the mean.

        mu:
            The mean the particles return to.

        D:
            The diffusion coefficient.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'exact_linear_sde'`, the default, for exact samples, `'auto'` for the one the
            system chooses, the name of another solver, such as `'sde'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Uhlenbeck and Ornstein 1930
        - Gillespie 1996

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.mathematics.stochastic_processes import OrnsteinUhlenbeckSystem
        >>> system = OrnsteinUhlenbeckSystem(n_particles=2000, random_state=2).prepare()
        >>> round(float(system.simulate(horizon=np.arange(11) * 5.0).get_values('particles.x')[-1].var()), 2)
        0.25
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('random walk', 'sde', 'mean reversion')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        k: float = 1.0,
        mu: float = 0.0,
        D: float = 0.25,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'exact_linear_sde',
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
        self.n_particles = n_particles
        self.k = k
        self.mu = mu
        self.D = D

    def _build_system(self) -> System:
        """Return the system of the particles and the relaxation that pulls them to the mean with noise."""
        particles = Element('particles', values={'x': self.mu}, n_members=self.n_particles)
        relaxation = RelaxationInteraction(
            'relaxation',
            target='particles',
            goal=self.mu,
            time=1 / self.k,
            noise=float(np.sqrt(2 * self.D)),
        )
        return System(self.label, elements=[particles], interactions=[relaxation])


class AgeingRandomWalkSystem(BaseSystem):
    """Ageing random walks.

    The up steps become rarer the more of them a walker has taken.

    After `k` up steps a walker steps up with probability `p / (1 + k)^nu`, so the walk is history dependent and, for
    `nu > 0`, its number of up steps grows as `n^(1 / (1 + nu))` after `n` steps. This decaying up probability is not
    the ageing walk of Thurner et al. (2018, section 6.4.3.1), which keeps a direction for `ceil(t^beta)` steps and is
    `PersistentAgeingWalkSystem`. The system has the group `walkers`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_walkers:
            The number of independent walkers, all started at 0.

        p:
            The probability of the first up step.

        nu:
            The exponent of the decay of the up probability.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import AgeingRandomWalkSystem
        >>> AgeingRandomWalkSystem(n_walkers=5).prepare().system_.elements[0].n_members
        5
    """

    _horizon = 100

    _topics = ('random walk', 'agents', 'history dependence', 'ageing')

    def __init__(
        self,
        *,
        n_walkers: int = 50,
        p: float = 0.5,
        nu: float = 1.0,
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
        self.p = p
        self.nu = nu

    def _build_system(self) -> System:
        """Return the system of the walkers and the rule of their steps."""
        step = AgeingStepInteraction('step', target='walkers', p=self.p, nu=self.nu)
        walkers = AgeingWalkerElement('walkers', n_members=self.n_walkers)
        return System(self.label, elements=[walkers], interactions=[step])


class PersistentAgeingWalkSystem(BaseSystem):
    """Ageing random walks of Thurner et al., which keep a direction for longer the older they are.

    At step `t` a walker with no steps left draws a direction `±1` and keeps it for `ceil(t^beta)` steps. All walkers
    share their decision times, so after `t` steps each has made `k(t) ~ t^(1 - beta) / (1 - beta)` decisions, has
    `W(t) = 2^k(t)` possible paths, and belongs to the entropy class `(1, 1 / (1 - beta))`. With `beta = 0` the walk is
    a simple random walk. The system has the group `walkers` with the positions `x`, the directions `d`, the steps
    `hold` left before the next decision, the steps `steps` taken, and the decisions `decisions`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_walkers:
            The number of independent walkers, all started at 0.

        beta:
            The exponent of the growth of the time a direction is held, from 0 to below 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import PersistentAgeingWalkSystem
        >>> walk = PersistentAgeingWalkSystem(n_walkers=3, beta=0.5, random_state=0).prepare()
        >>> walk.simulate(horizon=[0.0, 100.0]).get_agents('walkers', 1).values['decisions'].tolist()
        [19.0, 19.0, 19.0]
    """

    _horizon = 100

    _topics = ('random walk', 'agents', 'history dependence', 'ageing', 'generalised entropy')

    def __init__(
        self,
        *,
        n_walkers: int = 50,
        beta: float = 0.5,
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
        self.beta = beta

    def _build_system(self) -> System:
        """Return the system of the walkers and the rule of their persistent ageing steps."""
        step = PersistentAgeingStepInteraction('step', target='walkers', beta=self.beta)
        walkers = PersistentAgeingWalkerElement('walkers', n_members=self.n_walkers)
        return System(self.label, elements=[walkers], interactions=[step])


class PersistentRandomWalkSystem(BaseSystem):
    """Walkers on the integers that keep the direction of their last step.

    A walker keeps the direction with a probability.

    At every step a walker moves by its direction `d = ±1`, and keeps the direction with probability `q` and reverses it
    otherwise. Successive steps are correlated with `rho = 2 q - 1`, so the walk diffuses faster than a simple random
    walk for `q > 1/2`, with a mean squared displacement that grows as `t (1 + rho) / (1 - rho)` at long times. The
    system has the directions `walkers.d` and the positions `walkers.x`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_walkers:
            The number of independent walkers, all started at 0.

        persistence:
            The probability `q` of keeping the direction.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import PersistentRandomWalkSystem
        >>> PersistentRandomWalkSystem(n_walkers=10, random_state=0).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(201.0)

    _topics = ('random walk', 'discrete map', 'persistence', 'diffusion')

    def __init__(
        self,
        *,
        n_walkers: int = 2000,
        persistence: float = 0.8,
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
        self.persistence = persistence

    def _build_system(self) -> System:
        """Return the system of the walkers on a line and their persistent steps."""
        directions = check_random_state(self.random_state).choice([-1.0, 1.0], size=self.n_walkers)
        walkers = PersistentWalkerElement(
            'walkers',
            d=directions,
            n_members=self.n_walkers,
            space=ContinuousSpace(n_dim=1),
        )
        step = PersistentStepInteraction('step', target='walkers', persistence=self.persistence)
        return System(self.label, elements=[walkers], interactions=[step])


class RandomWalkWithMemorySystem(BaseSystem):
    """Random walks whose velocity is an autoregressive process.

    The walks follow `x ← x + v` and `v ← alpha v + xi`.

    The noise `xi` is normal with mean 0 and deviation `sigma`, and the walks start from `x = v = 0`. The pair `(x, v)`
    is Markovian while the displacements are correlated, so the mean squared displacement grows as `sigma² t / (1 -
    alpha)²` at long times instead of `sigma² t / (1 - alpha²)` for uncorrelated steps of the same variance. The system
    has the positions `walkers.x` and the velocities `walkers.v`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_walkers:
            The number of independent walkers.

        alpha:
            The memory `alpha` of the velocity, between 0 and 1.

        sigma:
            The deviation `sigma` of the noise.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import RandomWalkWithMemorySystem
        >>> RandomWalkWithMemorySystem(n_walkers=10).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(201.0)

    _topics = ('random walk', 'discrete map', 'memory', 'autoregressive')

    def __init__(
        self,
        *,
        n_walkers: int = 2000,
        alpha: float = 0.5,
        sigma: float = 1.0,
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
        self.alpha = alpha
        self.sigma = sigma

    def _build_system(self) -> System:
        """Return the system of the walkers on a line and their steps."""
        walkers = MemoryWalkerElement('walkers', n_members=self.n_walkers, space=ContinuousSpace(n_dim=1))
        step = MemoryStepInteraction('step', target='walkers', alpha=self.alpha, sigma=self.sigma)
        return System(self.label, elements=[walkers], interactions=[step])
