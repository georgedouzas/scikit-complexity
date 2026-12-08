"""Innovation systems: discovery processes of explorers whose urns grow.

The urns share their adjacent possible.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role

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

    Examples:
        >>> from skcomplex.systems.economics.innovation import BallElement
        >>> BallElement('balls', color=3, count=2).count
        2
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

    Examples:
        >>> from skcomplex.systems.economics.innovation import UrnElement
        >>> UrnElement('urns', novelties=2).novelties
        2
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

    Examples:
        >>> from skcomplex.systems.economics.innovation import TriggeringInteraction
        >>> TriggeringInteraction('triggering', nu=2).nu
        2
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
        self.laws_: list[BaseLaw] = [
            UpdateLaw(context.target, self._draw, phase=DRAW),
            UpdateLaw(context.target, self._grow, phase=GROW),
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

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.economics.innovation import InteractingUrnsNetworkSystem
        >>> system = InteractingUrnsNetworkSystem(graph=nx.path_graph(3), rho=2, nu=1).prepare().system_
        >>> [element.n_members for element in system.elements]
        [3, 6]
    """

    _horizon = 100.0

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
            solver=MesaSolver(phases={DRAW: {'activation': 'synchronous'}, GROW: {}}),
        )
