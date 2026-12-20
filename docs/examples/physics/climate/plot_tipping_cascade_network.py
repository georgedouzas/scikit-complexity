"""
# Network of interacting tipping elements

Forty tipping elements, such as ice sheets and forests, sit in their lower states on a small-world network. The first
element's control is pushed past its critical value, so it tips, and its coupling pushes its neighbours over in turn:
the cascade spreads one link after another, although none of the other elements would tip alone. The view shows the
network midway through the cascade, with the tipped elements bright around the first one and the elements still in
their lower states dark at the far end.
"""

# %%
# The example builds `TippingCascadeNetworkSystem` on a Watts-Strogatz ring of 40 elements, each linked to its four
# nearest neighbours, with a few shortcuts. Every control is 0 except the first, at 1.2, past the critical value 1. The
# coupling `d = 0.2` raises the effective control of an element by `2 d / sqrt(4/27) = 1.04` for each tipped neighbour.
# The run stops at time 18, midway through the cascade, and the observer saves every step with the default blueprint,
# whose primary view is the network colored by the states.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import neighbors
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role

FOLD = math.sqrt(4 / 27)


class TippingElementElement(Element):
    """Tipping elements in the normal form of a fold, with their states.

    Alone, an element has a lower and an upper stable state for `|c| < 1` and only the upper one beyond the critical
    value `c = 1`. `TippingCascadeInteraction` gives the fold, with the controls `c`, and the pushes of the neighbours.

    Args:
        label:
            The label of the elements.

        x:
            The initial state, near `-1` for an element in its lower state, one value or one per element.

        space:
            The network of the elements, or `None` for one element.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = -1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


class TippingCascadeInteraction(Interaction):
    """Fold of every tipping element, pushed by its tipped neighbours.

    The state follows `dx_i/dt = -x_i^3 + x_i + sqrt(4/27) c_i + d Σ_j A_ij (x_j + 1)`. A neighbour in its lower state
    `x_j ≈ -1` adds almost nothing, while a tipped neighbour at `x_j ≈ 1` adds about `2 d`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the elements on a network.

        d:
            The coupling strength of every link.

        c:
            The control parameter, critical at 1, one value or one per element.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        c: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.d = d
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fold of every element and the pushes of its neighbours.

        Args:
            context:
                The namespace of the elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, c = context.target.x, context.c
        push = neighbors(context.d * (context.target.other.x + 1))
        self.laws_ = [RateLaw(x.diff(context.t), -(x**3) + x + FOLD * c + push)]


class TippingCascadeNetworkSystem(BaseSystem):
    """A network of tipping elements.

    One element pushed past its tipping point can tip its neighbours.

    Every node is a fold `dx_i/dt = -x_i^3 + x_i + sqrt(4/27) c_i + d Σ_j A_ij (x_j + 1)` that starts in its lower
    state. An element whose control passes the critical value 1 tips to its upper state, and its coupling then raises
    the effective control of each neighbour by `2 d / sqrt(4/27)`, which can tip neighbours that would not tip alone.
    The system has the states `elements.x`, one value per node.

    Args:
        graph:
            The NetworkX graph of the interactions, or `None` for a path of four elements.

        c:
            The control of every element, one value or one per node in node order.

        d:
            The coupling strength of every link.

        x:
            The initial states, one value or one per node in node order.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Wunderling et al. 2021
        - Klose et al. 2020
    """

    _topics = ('tipping points', 'cascades', 'network', 'bistability', 'ode')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        c: float | Sequence[float] = 0.0,
        d: float = 0.2,
        x: float | Sequence[float] = -1.0,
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
        self.c = c
        self.d = d
        self.x = x

    def _build_system(self) -> System:
        """Return the system of the tipping elements on the network and their cascade."""
        graph = nx.path_graph(4) if self.graph is None else self.graph
        size = graph.number_of_nodes()
        elements = TippingElementElement(
            'elements',
            x=np.broadcast_to(np.asarray(self.x, dtype=float), size).copy(),
            space=NetworkSpace(graph),
        )
        controls = np.broadcast_to(np.asarray(self.c, dtype=float), size).copy()
        cascade = TippingCascadeInteraction('coupling', target='elements', d=self.d, c=controls)
        return System(self.label, elements=[elements], interactions=[cascade])


SYSTEM = 'tipping_cascade_network'

graph = nx.connected_watts_strogatz_graph(40, 4, 0.05, seed=3)
controls = np.zeros(40)
controls[0] = 1.2
system = TippingCascadeNetworkSystem(graph=graph, c=controls, d=0.2)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = system.prepare().simulate(observers=[observer], horizon=np.arange(181) * 0.1)

# %%
# Tipping order and the role of the coupling
# ------------------------------------------
# Run to the end, the cascade travels along the links, so the time an element tips should grow with its graph distance
# from the first element. Swept through the control of the first element, the uncoupled network should tip only that
# element once its control passes 1, while the coupled network should tip all forty, already at a control a little
# below 1, since the neighbours that the first element lifts slightly out of their lower states lift it in return.

trajectory = (
    TippingCascadeNetworkSystem(graph=graph, c=controls, d=0.2).prepare().simulate(horizon=np.arange(401) * 0.1)
)
states = trajectory.get_values('elements.x')
tipped_at = trajectory.times[np.argmax(states > 0, axis=0)]
distance = nx.single_source_shortest_path_length(graph, 0)
hops = np.array([distance[node] for node in graph.nodes])

sweep = np.linspace(0.8, 1.2, 9)
counts = {}
for d in (0.0, 0.2):
    counts[d] = []
    for first in sweep:
        controls[0] = first
        final = TippingCascadeNetworkSystem(graph=graph, c=controls, d=d).prepare().simulate(horizon=np.arange(201.0))
        counts[d].append(int((final.get_values('elements.x')[-1] > 0).sum()))

fig, (order, cascade) = plt.subplots(1, 2, figsize=(10, 4))
order.plot(hops, tipped_at, 'o')
order.set_xlabel('graph distance from the first element')
order.set_ylabel('time of tipping')
order.set_title('The cascade tips one link after another')
cascade.plot(sweep, counts[0.0], 's-', label='uncoupled, d = 0')
cascade.plot(sweep, counts[0.2], 'o-', label='coupled, d = 0.2')
cascade.axvline(1.0, color='gray', linewidth=0.8, linestyle='--')
cascade.set_xlabel('control c of the first element')
cascade.set_ylabel('tipped elements')
cascade.set_title('Coupling turns one tipping into a cascade')
cascade.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, an uncoupled element tips only beyond the critical
# control, a tipped element tips coupled neighbours, and the controls are one parameter of the coupling.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(TippingCascadeNetworkSystem(graph=graph, c=controls, d=0.2))
pair = nx.path_graph(2)
below = _run_default(TippingCascadeNetworkSystem(graph=pair, c=[0.95, 0.0], d=0.0), until=100.0, dt=1.0)
above = _run_default(TippingCascadeNetworkSystem(graph=pair, c=[1.05, 0.0], d=0.0), until=100.0, dt=1.0)
assert below.get_values('elements.x')[-1][0] < 0
assert above.get_values('elements.x')[-1][0] > 1
path = nx.path_graph(4)
pushed = [1.1, 0.3, 0.3, 0.3]
alone = _run_default(TippingCascadeNetworkSystem(graph=path, c=pushed, d=0.0), until=60.0, dt=1.0)
coupled = _run_default(TippingCascadeNetworkSystem(graph=path, c=pushed, d=0.2), until=60.0, dt=1.0)
held = _run_default(TippingCascadeNetworkSystem(graph=path, c=[0.9, 0.3, 0.3, 0.3], d=0.2), until=60.0, dt=1.0)
alone, coupled, held = (run.get_values('elements.x')[-1] for run in (alone, coupled, held))
assert alone[0] > 0
assert np.all(alone[1:] < 0)
assert np.all(coupled > 0)
assert np.all(held < 0)
built = TippingCascadeNetworkSystem(graph=nx.empty_graph(2), c=[0.0, 0.0], d=0.0).prepare().system_
assert np.asarray(built.get_params()['coupling__c']).tolist() == [0.0, 0.0]
final = built.set_params(coupling__c=[1.05, 0.0]).prepare().simulate(horizon=np.arange(101.0)).get_values('elements.x')
assert final[-1][0] > 0.5
assert final[-1][1] < -0.5
