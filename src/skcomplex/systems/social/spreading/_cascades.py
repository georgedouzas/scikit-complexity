"""Cascade systems: adoption that spreads when enough neighbours have adopted."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state

UPDATES = ('random-sequential', 'synchronous')


class ThresholdNodeView(AgentViewProtocol, Protocol):
    """View of a node of the Watts cascade system, with whether it is `active`."""

    active: float


class ThresholdActivationInteraction(Interaction):
    """Activation of the Watts cascade system.

    A node becomes active for good once the share of active nodes among its neighbouring nodes reaches its threshold.
    Under the update `'random-sequential'` the nodes update one after the other in a new random order every step, each
    reading the activations the nodes before it set, so a cascade can cross several nodes in one step. Under
    `'synchronous'` every node reads the activations at the start of the step, so a cascade moves one neighbour per
    step.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of nodes.

        update:
            `'random-sequential'` for one node after the other, or `'synchronous'` for every node at once.

        threshold:
            The share of active neighbours at which every node becomes active.

    Raises:
        ValidationError:
            The update is unknown.

    Examples:
        >>> from skcomplex.systems.social.spreading import ThresholdActivationInteraction
        >>> ThresholdActivationInteraction('activation', target='nodes', update='synchronous').update
        'synchronous'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        update: str = 'random-sequential',
        threshold: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.18,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.update = update
        self.threshold = threshold

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the activation of the nodes, by the update, as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.

        Raises:
            ValidationError:
                The update is unknown.
        """
        super()._prepare(context)
        if self.update not in UPDATES:
            error_msg = f'Unknown update {self.update!r}. Use one of {", ".join(UPDATES)}.'
            raise ValidationError(error_msg)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._activate)]

    def _activate(self, system: SystemView) -> None:
        """Activate the nodes all at once or one after the other in a new random order."""
        self._update_agents(system, self.update, self._get_active, self._set_active)

    @staticmethod
    def _get_active(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return 1 for a node that is or becomes active at its threshold.

        It returns 0 for one that stays inactive.
        """
        node = cast(ThresholdNodeView, agent)
        neighbors = cast(list[ThresholdNodeView], [item for item in node.get_neighbors() if item.group == node.group])
        if node.active or not neighbors:
            return float(node.active)
        return float(
            sum(neighbor.active for neighbor in neighbors) / len(neighbors) >= system.get_parameter('threshold', node),
        )

    @staticmethod
    def _set_active(agent: AgentViewProtocol, active: float) -> None:
        """Set whether a node is active."""
        cast(ThresholdNodeView, agent).active = active


class ThresholdNodeElement(Element):
    """Node of the Watts cascade system.

    The activation turns it active once the share of its active neighbours reaches the threshold the activation holds.

    Args:
        label:
            The label of the agent or group.

        active:
            Whether the node starts active, one per node or shared.

        n_members:
            The number of nodes, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.spreading import ThresholdNodeElement
        >>> group = ThresholdNodeElement('nodes', active=1.0, n_members=10)
        >>> group.label, group.active, group.n_members
        ('nodes', 1.0, 10)
    """

    _visual = ('agents', {'color_by': 'active', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.active = active


class WattsCascadesSystem(BaseSystem):
    """The Watts threshold system of global cascades started by a few random seeds.

    A node becomes active for good once the share of its active neighbours reaches the threshold, and a frame holds the
    activations at the end of a step. Under the default update `'random-sequential'` the nodes update one after the
    other in a new random order every step, each reading the activations the nodes before it set, so a cascade can
    cross several nodes in one step. Under `'synchronous'` every node reads the activations at the start of the step,
    so on a cycle with the threshold 0.5 one active node gives the active counts 1, 3, 5 and 7 in the first frames,
    where the sequential update grows faster by a random number of nodes per step, such as 1, 5, 9 and 14. The system
    has the group `nodes` and the states `nodes.active`.

    `simulate()` runs to time 30 by default, in frames at the default spacing of its form.

    Args:
        graph:
            The NetworkX graph, or `None` for a random graph of 200 nodes with mean degree 4.

        threshold:
            The share of active neighbours at which a node becomes active, one for every node or one per node.

        seeds:
            The number of nodes active at the start.

        update:
            `'random-sequential'` for one node after the other, or `'synchronous'` for every node at once.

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
        - Watts 2002
        - Pastor-Satorras et al. 2015

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.social.spreading import WattsCascadesSystem
        >>> WattsCascadesSystem(graph=nx.cycle_graph(10), random_state=0).prepare().system_.elements[0].n_members
        10
    """

    _horizon = 30

    _topics = ('cascades', 'agents', 'network', 'threshold')

    def __init__(
        self,
        *,
        graph: object = None,
        threshold: npt.ArrayLike = 0.18,
        seeds: int = 1,
        update: str = 'random-sequential',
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
        self.threshold = threshold
        self.seeds = seeds
        self.update = update

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        graph = self.graph
        rng = check_random_state(self.random_state)
        graph = nx.gnp_random_graph(200, 4 / 199, seed=int(rng.integers(2**31))) if graph is None else graph
        size = nx.number_of_nodes(graph)
        active = np.zeros(size)
        active[rng.choice(size, self.seeds, replace=False)] = 1.0
        nodes = ThresholdNodeElement('nodes', active=active, n_members=size)
        activation = ThresholdActivationInteraction(
            'activation',
            target='nodes',
            update=self.update,
            threshold=self.threshold,
        )
        return System(
            self.label,
            elements=[nodes],
            interactions=[activation],
            space=NetworkSpace(graph),
        )
