"""
# Cascades in interdependent networks

Two networks share their nodes, each node of one depending on its partner in the other. A node cut off from the giant
component of one network fails, and takes its partner down with it, which cuts off more nodes of the other network.
The cascade either stops at a large mutual giant component or wipes both networks out, an abrupt collapse.
"""

# %%
# Two Erdős-Rényi networks of 2000 nodes and mean degree 4 lose a random fifth of their nodes, and the observable
# `functional` logs the share of functional nodes as the cascade alternates between the networks. The view shows it.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system
from shared.mathematics.networks import ACTIVITY_VISUAL
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import components, mod, where
from skcomplex.core.components.spaces import BaseSpace, Neighborhood, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class DependentNodeElement(Element):
    """Nodes of two interdependent networks, each functional or not by its value `active`.

    A node stands for a pair of nodes, one of each network, that depend on each other.

    Args:
        label:
            The label of the nodes.

        active:
            Whether a node is functional, 1 or 0, one per node or shared.

        space:
            The network of two layers with one node per site, or `None` for one node.
    """

    _visual = ACTIVITY_VISUAL

    def __init__(
        self,
        label: str,
        *,
        active: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.active = active


class InterdependenceInteraction(Interaction):
    """Failure of every node that leaves the giant component of the functional nodes of either network.

    The steps alternate between the two networks: even steps keep the nodes of the giant component of the graph of the
    network, and odd steps those of the giant component of the layer `layer`, among the nodes functional so far.

    Args:
        label:
            The label of the interaction.

        target:
            The nodes whose values `active` the cascade sets.

        layer:
            The name of the layer of the second network.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'nodes', layer: str = 'dependent') -> None:
        super().__init__(label)
        self.target = target
        self.layer = layer

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the activity that survives the giant component of the network of the step as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        node = context.target
        both = node.active * node.other.active
        first = components(both, kind='giant')
        second = components(both, kind='giant', neighborhood=Neighborhood('adjacency', {'layer': self.layer}))
        self.laws_: list[BaseLaw] = [
            UpdateLaw(node.active, node.active * where(mod(context.t, 2) < 1, first, second)),
        ]


class InterdependentNetworkCascadeSystem(BaseSystem):
    """The cascade of failures of Buldyrev between two interdependent networks.

    The cascade is that of Buldyrev et al., and the nodes of the networks depend on each other.

    Two Erdős-Rényi networks of the mean degree `mean_degree` share their nodes, every node of one depending on the node
    of the same index in the other, so a node is one pair of dependent nodes. An attack leaves every node functional
    with probability `p`. At even steps the nodes outside the giant component of the functional nodes of the first
    network fail, and at odd steps those outside that of the second network, until the cascade stops at the mutual giant
    component (Buldyrev et al. 2010, as Artime et al. 2025, section 5, Eqs. 9 to 11, review it). Its share `S` solves `S
    = p (1 - exp(-k S))²`, which has a solution above 0 only for `p` above `2.4554 / k`, where the networks collapse at
    once in a discontinuous transition. The system has the functional nodes `nodes.active` over the graph of the first
    network and the layer `dependent` of the second.

    Args:
        n_nodes:
            The number of nodes of every network.

        mean_degree:
            The mean degree `k` of every network.

        p:
            The share of nodes the attack leaves functional.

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
        - Buldyrev et al. 2010
        - Artime et al. 2025
    """

    _topics = ('network', 'interdependent networks', 'cascade', 'percolation', 'multilayer')

    def __init__(
        self,
        *,
        n_nodes: int = 2000,
        mean_degree: float = 4.0,
        p: float = 0.8,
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
        self.n_nodes = n_nodes
        self.mean_degree = mean_degree
        self.p = p

    def _build_system(self) -> System:
        """Return the system of the network and its nodes."""
        rng = check_random_state(self.random_state)
        probability = self.mean_degree / (self.n_nodes - 1)
        first = nx.gnp_random_graph(self.n_nodes, probability, seed=int(rng.integers(2**31)))
        second = nx.gnp_random_graph(self.n_nodes, probability, seed=int(rng.integers(2**31)))
        functional = (rng.uniform(size=self.n_nodes) < self.p).astype(float)
        nodes = DependentNodeElement(
            'nodes',
            active=functional,
            space=NetworkSpace(first, layers={'dependent': second}),
        )
        cascade = InterdependenceInteraction('cascade', target='nodes', layer='dependent')
        return System(self.label, elements=[nodes], interactions=[cascade])


SYSTEM = 'interdependent_network_cascade'

blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/functional', name='functional nodes'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
functional = Observable('functional', group='nodes', variable='active')
system = InterdependentNetworkCascadeSystem(random_state=0, observables=[functional])
trajectory = system.prepare().simulate(horizon=40, observers=[observer])

# %%
# A discontinuous transition
# --------------------------
# The share of nodes left in the mutual giant component should follow `S = p (1 - exp(-k S))²` while it has a nonzero
# solution, and drop to 0 at once below `p_c = 2.4554 / k`, unlike the continuous percolation of a single network.
# Networks of 1000 nodes cascade for 30 steps at every share.

shares = np.linspace(0.45, 0.95, 11)
survivors = [
    InterdependentNetworkCascadeSystem(n_nodes=1000, p=p, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(2) * 30.0)
    .get_values('nodes.active')[-1]
    .mean()
    for p in shares
]
fine = np.linspace(0.4, 1.0, 400)
theory = []
for p in fine:
    share = p
    for _ in range(2000):
        share = p * (1 - np.exp(-4 * share)) ** 2
    theory.append(share)
fig, (cascade, transition) = plt.subplots(1, 2, figsize=(10, 4))
cascade.plot(trajectory.times, trajectory.get_values('nodes.active').mean(axis=1), 'o-')
cascade.set_xlabel('step')
cascade.set_ylabel('share of functional nodes')
cascade.set_title('Failures alternate between the networks, p = 0.8')
transition.plot(shares, survivors, 'o', label='simulation')
transition.plot(fine, theory, color='black', label='S = p (1 - exp(-k S))²')
transition.axvline(2.4554 / 4, color='C3', linestyle=':', label='p_c')
transition.set_xlabel('share p left by the attack')
transition.set_ylabel('mutual giant component')
transition.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the cascade stops at its predicted share above the
# critical fraction and collapses below it.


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


check_system(InterdependentNetworkCascadeSystem(random_state=0, observables=[functional]))

# Check that the cascade stops at `S = p (1 - exp(-k S))²` above `p_c = 2.4554 / k` and collapses below it.
survived = _run(InterdependentNetworkCascadeSystem(n_nodes=2000, p=0.85, random_state=0), 40).get_values(
    'nodes.active',
)
share = 0.85
for _ in range(500):
    share = 0.85 * (1 - np.exp(-4 * share)) ** 2
np.testing.assert_allclose(survived[-1].mean(), share, rtol=0.0, atol=0.04)
collapsed = _run(InterdependentNetworkCascadeSystem(n_nodes=2000, p=0.55, random_state=0), 40).get_values(
    'nodes.active',
)
assert collapsed[-1].sum() == 0
assert collapsed[1].mean() > 0.4
