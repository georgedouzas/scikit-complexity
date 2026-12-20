"""
# Watts threshold cascades

Every node adopts once the share of its adopting neighbours exceeds its threshold. A single seed either fizzles out
at once or sets off a global cascade that sweeps almost the whole network, and which one happens depends on chance.
"""

# %%
# The example builds `WattsCascadesSystem` with the default random network, the threshold 0.18 for every node,
# and one random seed, and runs for 30 steps. The default blueprint draws the network, where the adopters are yellow.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state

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
    """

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


SYSTEM = 'watts_cascades'

system = WattsCascadesSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=30, observers=[observer])

# %%
# The cascade window
# ------------------
# Cascades are all or nothing: the final share of adopters should be either near zero or near one. As the threshold
# grows, fewer nodes are vulnerable enough to pass the cascade on from a single neighbour, so the probability of a
# global cascade should fall to zero beyond a critical threshold.

thresholds = np.linspace(0.1, 0.34, 13)
probabilities, shares = [], []
for threshold in thresholds:
    finals = []
    for seed in range(30):
        run = WattsCascadesSystem(threshold=float(threshold), random_state=seed).prepare().simulate(horizon=30)
        finals.append(run.get_agents('nodes', len(run.times) - 1).values['active'].mean())
    shares.extend(finals)
    probabilities.append(np.mean(np.array(finals) > 0.5))
fig, (window, outcomes) = plt.subplots(1, 2, figsize=(10, 4))
window.plot(thresholds, probabilities, 'o-')
window.set_xlabel('threshold')
window.set_ylabel('probability of a global cascade')
window.set_title('Global cascades stop beyond a critical threshold')
outcomes.hist(shares, bins=20)
outcomes.set_xlabel('final share of adopters')
outcomes.set_ylabel('runs')
outcomes.set_title('Cascades are all or nothing')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must. On a ring one seed activates every node at the threshold 0.5
# and only itself at 0.6, a synchronous cascade grows by two nodes a step while a sequential one grows faster, the
# activation holds the threshold, a threshold per node stops the cascade, and an unknown update raises.


def _configured(system: BaseSystem, **settings: object) -> BaseSystem:
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted and value is not None and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _horizon(until: float, dt: float | None = None) -> float | npt.NDArray[np.float64]:
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system: BaseSystem, until: float, *, dt: float | None = None) -> TrajectoryResult:
    """Return the trajectory of a system prepared and run with a fixed random state."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory: TrajectoryResult, group: str, name: str, frame: int = -1) -> npt.NDArray[np.float64]:
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(WattsCascadesSystem(random_state=0))
spread = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=0.5, random_state=0), 30)
assert _values(spread, 'nodes', 'active').sum() == 20
stuck = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=0.6, random_state=0), 30)
assert _values(stuck, 'nodes', 'active').sum() == 1

synchronous = WattsCascadesSystem(graph=nx.cycle_graph(30), threshold=0.5, update='synchronous', random_state=0)
steps = synchronous.prepare().simulate(horizon=3)
assert [int(steps.get_agents('nodes', frame).values['active'].sum()) for frame in range(4)] == [1, 3, 5, 7]
sequential = WattsCascadesSystem(graph=nx.cycle_graph(30), threshold=0.5, random_state=0).prepare().simulate(horizon=3)
assert int(sequential.get_agents('nodes', 3).values['active'].sum()) > 7

with expect_error(ValidationError, 'random-sequential, synchronous'):
    WattsCascadesSystem(graph=nx.cycle_graph(5), update='parallel', random_state=0).prepare()

built = WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=0.5, random_state=0).prepare().system_
assert built.get_params()['activation__threshold'] == 0.5
assert _values(_run(built.set_params(activation__threshold=0.6), 30), 'nodes', 'active').sum() == 1

start = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), random_state=0), 1)
seed = int(np.argmax(_values(start, 'nodes', 'active', 0)))
node_thresholds = np.full(20, 0.5)
node_thresholds[[(seed - 3) % 20, (seed + 3) % 20]] = 0.6
blocked = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=node_thresholds, random_state=0), 30)
assert _values(blocked, 'nodes', 'active').sum() == 5
