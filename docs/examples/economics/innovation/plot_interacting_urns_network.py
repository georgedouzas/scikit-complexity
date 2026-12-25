"""
# Interacting urns on a network

Iacopini, Di Bona, Ubaldi, Loreto, and Latora's discovery processes on a social network: every member of Zachary's
karate club explores with an urn with triggering, drawing from its own urn and from the colours of the urns of its
friends. A draw of a colour new to the member adds new colours to its urn, the adjacent possible, and its friends can
draw them too. Members in central places of the network discover faster than members at its edge.
"""

# %%
# Every urn starts with four balls of its own colours and draws with the reinforcement `rho = 6` and the triggering
# `nu = 3`, the parameters of Iacopini et al. (2020). The urns are agents on the nodes, and the balls of every urn are
# agents of a variable group on its node, one agent per colour with its multiplicity. The default blueprint colours the
# urns by their novelties and the balls by whether their node has drawn their colour.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

DRAW = 'draw'
GROW = 'grow'
BALLS = 'balls'


@runtime_checkable
class BallView(AgentViewProtocol, Protocol):
    """Balls of one colour as the urn sees them.

    They hold their `color`, their `count`, and whether the node `drawn` it.
    """

    color: float
    count: float
    drawn: float


class BallElement(Element):
    """Balls of one colour in the urn of a node.

    The element holds how many there are and whether the node has drawn the colour.

    A ball agent stands for every ball of its colour in the urn of the node it sits on, so the set of ball agents on a
    node is the set of colours of its urn, and their multiplicities make the urn a multiset.

    Args:
        label:
            The label of the agent or group.

        color:
            The colour, a number shared by the balls of that colour in every urn.

        count:
            The number of balls of the colour in the urn.

        drawn:
            1 when the node has drawn the colour, and 0 when it has not.

        values:
            Further values by name, such as the node `node` of each member on the network.

        n_members:
            The number of balls, or `None` for one.

        space:
            The network the balls live on, whose axis `node` places them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        color: Annotated[object, NN] = 0,
        count: Annotated[object, NN] = 1,
        drawn: Annotated[object, NN] = 0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.color = color
        self.count = count
        self.drawn = drawn


class UrnView(AgentViewProtocol, Protocol):
    """Urn as its rules see it.

    It holds its `novelties`, the `color` of its last draw, and whether that draw was `novel`.
    """

    novelties: float
    color: float
    novel: float


class UrnElement(Element):
    """Urn with triggering on a node of a network.

    It draws from its own balls and those of its neighbours by `TriggeringInteraction`, which holds the reinforcement
    and the triggering. The urn of the interacting discovery processes of Iacopini et al. (2020). The urn of a node is
    the set of ball agents on its node.

    Args:
        label:
            The label of the agent or group.

        novelties:
            The number of distinct colours the node has drawn, `D_i(t)`.

        color:
            The colour of the last draw.

        novel:
            1 when the last draw was a novelty, and 0 when it was not.

        values:
            Further values by name, such as the node `node` of each member on the network.

        n_members:
            The number of urns, or `None` for one.

        space:
            The network the urns live on, whose axis `node` places them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        novelties: Annotated[object, NN] = 0,
        color: object = -1,
        novel: Annotated[object, NN] = 0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.novelties = novelties
        self.color = color
        self.novel = novel


class TriggeringInteraction(Interaction):
    """Draws of urns with triggering from their social urns, and the growth of their own urns.

    Every step every node draws one ball from its social urn, its own balls with their multiplicities and one ball of
    every colour in the urns of its neighbours, in the phase `'draw'`. In the phase `'grow'` it adds `rho` balls of the
    drawn colour to its own urn, and when it draws the colour for the first time, a novelty, it adds one ball of each
    of `nu + 1` colours that no urn held before, the adjacent possible.

    Args:
        label:
            The label of the interaction.

        target:
            The urns that draw.

        balls:
            The balls of every urn.

        rho:
            The reinforcement, the balls of the drawn colour added after every draw.

        nu:
            The triggering, one less than the colours added after a novelty.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'urns',
        balls: Role = BALLS,
        rho: Annotated[int, NN] = 4,
        nu: Annotated[int, NN] = 1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.balls = balls
        self.rho = rho
        self.nu = nu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw and the growth of every urn, each in its phase.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context.target, update=self._draw, label=DRAW),
            DynamicLaw(target=context.target, update=self._grow, label=GROW),
        ]

    @staticmethod
    def _draw(agent: UrnView, system: SystemView) -> None:
        """Draw a ball from the social urn of the node.

        It records its colour and whether it is a novelty.

        Args:
            agent:
                The view of the urn.

            system:
                The view of the system.
        """
        own = [ball for ball in agent.get_agents_here(BALLS) if isinstance(ball, BallView)]
        social = [ball for ball in agent.get_neighbors(group=BALLS) if isinstance(ball, BallView)]
        colors = [ball.color for ball in own] + [ball.color for ball in social]
        weights = np.asarray([ball.count for ball in own] + [1.0] * len(social), dtype=float)
        if not colors:
            return
        chosen = colors[int(system.random_state.choice(len(colors), p=weights / weights.sum()))]
        agent.color = chosen
        agent.novel = float(not any(ball.color == chosen and ball.drawn for ball in own))

    @staticmethod
    def _grow(agent: UrnView, system: SystemView) -> None:
        """Reinforce the drawn colour in the own urn.

        After a novelty, it adds the colours of the adjacent possible.

        Args:
            agent:
                The view of the urn.

            system:
                The view of the system.
        """
        if agent.color < 0:
            return
        rho, nu = int(system.get_parameter('rho')), int(system.get_parameter('nu'))
        own = [ball for ball in agent.get_agents_here(BALLS) if isinstance(ball, BallView)]
        ball = next((ball for ball in own if ball.color == agent.color), None)
        if ball is None:
            agent.create(BALLS, color=agent.color, count=rho, drawn=1)
        else:
            ball.count += rho
            ball.drawn = 1
        if not agent.novel:
            return
        agent.novelties += 1
        stored = system.storage.get('colors')
        first = (
            stored
            if isinstance(stored, int)
            else int(max(item.color for item in cast(list[BallView], system.get_agents(BALLS)))) + 1
        )
        for color in range(first, first + nu + 1):
            agent.create(BALLS, color=color, count=1, drawn=0)
        system.storage['colors'] = first + nu + 1


class InteractingUrnsNetworkSystem(BaseSystem):
    """One urn with triggering per node of a network.

    Every node draws from its own urn and those of its neighbours. The discovery process of Iacopini et al. (2020, Eqs.
    1 and 2). Every node holds an urn of `m0` balls of colours that no other urn holds. Every step every node draws one
    ball from its social urn, its own urn and one ball of every colour of the urns of its neighbours, all from the urns
    at the start of the step. It then adds `rho` balls of the drawn colour to its own urn, and when it draws a colour
    for the first time, a novelty, `nu + 1` balls of colours that no urn held before. The number of novelties of a node
    grows as Heaps' law `D_i(t) ~ t^beta_i`, with `beta = nu / rho` for an isolated urn and higher exponents for nodes
    whose neighbours enlarge their social urns.

    The urn of a node is the set of ball agents of the variable group `balls` on its node, one agent per colour with its
    multiplicity, which the node reads with `agents_here` and its neighbours with `neighbors(group='balls')`. The system
    has the urns `urns` and their novelties `urns.novelties`, and the balls `balls`.

    Args:
        graph:
            The NetworkX graph of the explorers, or `None` for Zachary's karate club.

        rho:
            The reinforcement, the balls of the drawn colour added after every draw.

        nu:
            The triggering, one less than the colours added after a novelty.

        m0:
            The initial number of balls of every urn, or `None` for `nu + 1`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Iacopini et al. 2020
    """

    _topics = ('innovation', 'adjacent possible', 'urn', 'network', 'agents', 'heaps law')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        rho: int = 4,
        nu: int = 1,
        m0: int | None = None,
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
        self.graph = graph
        self.rho = rho
        self.nu = nu
        self.m0 = m0

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        graph = self.graph
        graph = nx.karate_club_graph() if graph is None else graph
        nodes = list(graph.nodes)
        initial = self.nu + 1 if self.m0 is None else self.m0
        places = [node for node in nodes for _ in range(initial)]
        colors = list(range(len(places)))
        space = NetworkSpace(graph)
        return System(
            self.label,
            elements=[
                UrnElement(
                    'urns',
                    values={'node': nodes},
                    n_members=len(nodes),
                    space=space,
                ),
                BallElement(BALLS, color=colors, values={'node': places}, n_members=len(places), space=space),
            ],
            interactions=[TriggeringInteraction('triggering', rho=self.rho, nu=self.nu)],
            space=space,
            solver=MesaSolver(phases={DRAW: {'laws': [DRAW], 'activation': 'synchronous'}, GROW: {'laws': [GROW]}}),
        )


SYSTEM = 'interacting_urns_network'
STEPS = 150

graph = nx.karate_club_graph()
visuals = {
    'urns': ('agents', {'color_by': 'novelties'}),
    'balls': ('agents', {'color_by': 'drawn', 'color_range': (0.0, 1.0)}),
}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', visuals=visuals)
trajectory = (
    InteractingUrnsNetworkSystem(graph=graph, rho=6, nu=3, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=STEPS)
)

# %%
# Heaps' law and Eq. (4)
# ----------------------
# The novelties `D_i(t)` of every member grow as Heaps' law. Eq. (4) of the article, the expected growth of the
# novelties from the sizes of the social urns, should rank the members as the simulation does, with the instructor,
# node 0, and the administrator, node 33, ahead of the members with few friends.


def heaps(adjacency, rho, nu, steps):
    """Return the novelties of every member at every step by Eq. (4) of Iacopini et al. (2020)."""
    identity = np.eye(len(adjacency))
    novelties = [np.zeros(len(adjacency))]
    for step in range(steps):
        current = novelties[-1]
        numerator = (nu + 1) * (adjacency + identity).sum(axis=1) + (nu * identity + (nu + 1) * adjacency) @ current
        balls = ((adjacency + identity) * (nu + 1 + (nu + 1) * current)[None, :]).sum(axis=1)
        novelties.append(current + numerator / (rho * step + balls))
    return np.asarray(novelties)


frames = range(len(trajectory.times))
novelties = np.asarray(
    [
        trajectory.get_agents('urns', frame).values['novelties'][
            np.argsort(trajectory.get_agents('urns', frame).locations)
        ]
        for frame in frames
    ],
)
expected = heaps(nx.to_numpy_array(graph), 6, 3, STEPS)
degrees = np.asarray([degree for _, degree in graph.degree()])
fig, (growth, ranking) = plt.subplots(1, 2, figsize=(10, 4))
for node, color in ((0, 'C0'), (33, 'C1'), (int(np.argmin(degrees)), 'C2')):
    growth.loglog(trajectory.times[1:], novelties[1:, node], 'o', ms=2, color=color, label=f'node {node}')
    growth.loglog(np.arange(1, STEPS + 1), expected[1:, node], '-', color=color)
growth.set_xlabel('step t')
growth.set_ylabel('novelties D_i(t)')
growth.set_title('Simulation (dots) and Eq. (4) (lines)')
growth.legend()
ranking.scatter(expected[-1], novelties[-1], c=degrees, cmap='viridis')
ranking.set_xlabel('D_i by Eq. (4)')
ranking.set_ylabel('simulated D_i')
ranking.set_title(f'Novelties after {STEPS} steps, colored by degree')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. Isolated urns follow Heaps' law of the urn with triggering, every urn keeps
# its balls, the centre of a star discovers faster than its leaves as Eq. (4) predicts, and the triggering holds `rho`
# and `nu`.

check_system(InteractingUrnsNetworkSystem(graph=graph, rho=6, nu=3, random_state=0))


def _heaps(adjacency, rho, nu, steps):
    """Return the novelties of every node after a number of steps of Eq. (4) of Iacopini et al. (2020)."""
    identity = np.eye(len(adjacency))
    initial = nu + 1
    novelties = np.zeros(len(adjacency))
    for step in range(steps):
        numerator = initial * (adjacency + identity).sum(axis=1) + (nu * identity + (nu + 1) * adjacency) @ novelties
        balls = ((adjacency + identity) * (initial + (nu + 1) * novelties)[None, :]).sum(axis=1)
        novelties = novelties + numerator / (rho * step + balls)
    return novelties


def _urns(graph, steps, seed=0, **arguments):
    """Return the trajectory of the urns of a graph."""
    system = InteractingUrnsNetworkSystem(graph=graph, **arguments).prepare().system_
    return system.set_params(random_state=seed).prepare().simulate(horizon=steps)


isolated = _urns(nx.empty_graph(30), 200, rho=4, nu=2)
expected = _heaps(np.zeros((30, 30)), 4, 2, 200)
assert math.isclose(isolated.get_agents('urns', 200).values['novelties'].mean(), expected.mean(), rel_tol=0.05)

path = _urns(nx.path_graph(5), 40, rho=3, nu=1)
balls = path.get_agents('balls', 40)
urns = path.get_agents('urns', 40)
totals = np.bincount(balls.locations.astype(int), weights=balls.values['count'], minlength=5)
novelties = urns.values['novelties'][np.argsort(urns.locations.astype(int))]
np.testing.assert_allclose(totals, 2 + 3 * 40 + 2 * novelties)

star = nx.star_graph(6)
urns = _urns(star, 150, rho=6, nu=3).get_agents('urns', 150)
novelties = urns.values['novelties'][np.argsort(urns.locations.astype(int))]
expected = _heaps(nx.to_numpy_array(star), 6, 3, 150)
assert novelties[0] > novelties[1:].max()
assert expected[0] > expected[1:].max()
assert math.isclose(novelties[0], expected[0], rel_tol=0.25)

lone = InteractingUrnsNetworkSystem(graph=nx.empty_graph(1), rho=2, nu=1).prepare().system_
assert (lone.get_params()['triggering__rho'], lone.get_params()['triggering__nu']) == (2, 1)
drawn = lone.set_params(triggering__rho=5, random_state=0).prepare().simulate(horizon=3)
novelty = drawn.get_agents('urns', 3).values['novelties'][0]
assert drawn.get_agents('balls', 3).values['count'].sum() == 2 + 3 * 5 + 2 * novelty
