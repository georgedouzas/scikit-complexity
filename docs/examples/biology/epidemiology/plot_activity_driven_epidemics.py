"""
# Activity-driven epidemics

On an activity-driven network every edge lasts one step: active nodes join a few random others and the edges vanish
at the next step. The infection travels along these short-lived edges and settles at an endemic level when the ratio
of infection and recovery exceeds a threshold set by the activities, not by the network aggregated over time.
"""

# %%
# The example builds `ActivityDrivenEpidemicsSystem` with 500 nodes whose activities follow a power law. The observer
# saves every second step with the default blueprint, whose primary view is the network of the current step, with the
# infected nodes bright.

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

from shared.biology.epidemiology_adaptive import ContactEdgeElement
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, edge, neighbors, where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state


class ActiveHostElement(Element):
    """Node of an activity-driven network, susceptible or infected, in discrete time.

    The node is susceptible at `i = 0` and infected at `i = 1`.

    One interaction recovers an infected node with its probability `mu` in a step, and another infects a susceptible
    node with its probability `lam` by every infected neighbour along the edges of the previous step. A third,
    `ActivityFiringInteraction`, joins the node to other nodes with the probability of its activity.

    Args:
        label:
            The label of the node or of the group of nodes.

        i:
            Whether the node is infected.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    _visual = ('sites', {'states': ['i'], 'low': 0, 'high': 1})

    def __init__(
        self,
        label: str,
        *,
        i: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.i = i


class ActivityFiringInteraction(Interaction):
    """Firing of the nodes of an activity-driven network, each with the probability of its activity.

    A node that fires joins `m` random nodes by edges of the step. The activity `a` differs from node to node, one
    value per node of the group `nodes` binds.

    Args:
        label:
            The label of the interaction.

        nodes:
            The path of the group of nodes.

        a:
            The activity of every node, the probability that it fires at a step, or one value for every node.

        m:
            The number of edges a node that fires creates.
    """

    def __init__(
        self,
        label: str,
        *,
        nodes: Role,
        a: Annotated[npt.ArrayLike, PerMember('nodes'), RealSet.closed(0, 1)] = 0.1,
        m: int = 2,
    ) -> None:
        super().__init__(label)
        self.nodes = nodes
        self.a = a
        self.m = m

    def _get_cells(self) -> CellSpace:
        """Return the cells the laws run over, the pairs of nodes."""
        return CellSpace(kind='pairs')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the new edges of a node that fires at a step with the probability of its activity.

        Args:
            context:
                The namespace of the nodes and the constants.
        """
        super()._prepare(context)
        start, end = context.get_value(self.nodes, at='i'), context.get_value(self.nodes, at='j')
        fire = {'probability': context.get_value('a'), 'change': {edge(start, end): self.m}}
        self.laws_ = [DynamicLaw(jumps={'fire': fire})]


class ActivityDrivenEpidemicsSystem(BaseSystem):
    """SIS spreading on an activity-driven temporal network, whose edges last one step.

    At every step every node fires with probability its activity, drawn from `a^-exponent` above `least`, and joins `m`
    random nodes. The infection travels along the edges of a step, which disappear at the next step, so it spreads only
    when `lam / mu` exceeds a threshold set by the moments of the activity, `2 <a> / (m (<a> + sqrt(<a^2>)))` in the
    limit of small probabilities, and not by the degrees of the network aggregated over time. The system has the states
    `hosts.i` of the group `hosts` on the nodes, the activities `firing.a`, one per node, and the variable group
    `contacts` on the edges of every step.

    Args:
        n_nodes:
            The number of nodes.

        m:
            The number of edges an active node creates.

        exponent:
            The exponent of the power-law distribution of activities.

        least:
            The smallest activity.

        lam:
            The probability of infection along one edge.

        mu:
            The probability of recovery at a step.

        infected:
            The initial share of infected nodes.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the activities and the initial infections.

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
        - Perra et al. 2012
        - Pastor-Satorras et al. 2015
    """

    _topics = ('temporal network', 'activity-driven', 'stochastic map', 'epidemic threshold')

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        *,
        n_nodes: int = 500,
        m: int = 2,
        exponent: float = 2.2,
        least: float = 0.01,
        lam: float = 0.9,
        mu: float = 0.1,
        infected: float = 0.05,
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
        self.m = m
        self.exponent = exponent
        self.least = least
        self.lam = lam
        self.mu = mu
        self.infected = infected

    @staticmethod
    def _get_expiry(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the removal of every edge at the next step."""
        ends = edge(s.get_value('hosts', at='source'), s.get_value('hosts', at='target'))
        return [DynamicLaw(jumps={'expire': {'probability': 1, 'change': {ends: -1}}})]

    @staticmethod
    def _get_infection(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the infection of a node by at least one infected neighbour along its edges."""
        i = s.get_value('hosts.i')
        probability = 1 - (1 - s.get_value('lam')) ** neighbors(s.get_value('hosts.other').i)
        moves = draw('transition_infection', 'uniform') < probability
        return [DynamicLaw(target=i, update=where(i == 0, where(moves, 1, 0), i), update_params={'source': 0})]

    @staticmethod
    def _get_recovery(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the recovery of an infected node with probability `mu` in a step."""
        i = s.get_value('hosts.i')
        moves = draw('transition_recovery', 'uniform') < s.get_value('mu')
        return [DynamicLaw(target=i, update=where(i == 1, where(moves, 0, 1), i), update_params={'source': 1})]

    def _build_system(self) -> System:
        """Return the system of SIS spreading on an activity-driven temporal network."""
        rng = check_random_state(self.random_state)
        activities = np.minimum(self.least * (1 - rng.random(self.n_nodes)) ** (-1 / (self.exponent - 1)), 1.0)
        initial = (rng.random(self.n_nodes) < self.infected).astype(float)
        space = NetworkSpace(nx.empty_graph(self.n_nodes))
        hosts = ActiveHostElement('hosts', i=initial, space=space)
        contacts = ContactEdgeElement('contacts', space=space.get_cells('edges'))
        return System(
            self.label,
            components=[
                hosts,
                contacts,
                ActivityFiringInteraction('firing', nodes='hosts', a=activities, m=self.m),
                Interaction('expiry', space=CellSpace(kind='edges'), laws=self._get_expiry),
                Interaction(
                    'infection',
                    laws=self._get_infection,
                    constants={'lam': self.lam},
                ),
                Interaction('recovery', laws=self._get_recovery, constants={'mu': self.mu}),
            ],
        )


SYSTEM = 'activity_driven_epidemics'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    ActivityDrivenEpidemicsSystem(random_state=1).prepare().simulate(horizon=np.arange(151), observers=[observer])
)

# %%
# Prevalence across the threshold
# -------------------------------
# Sweeping the infection probability at a fixed recovery probability, the late prevalence should stay at zero for
# small probabilities and rise beyond a threshold. The edges of every step number about `2 m <a> n`.

edges = np.mean([trajectory.get_network(frame).sources.size for frame in range(1, len(trajectory.times))])
activity = ActivityDrivenEpidemicsSystem(random_state=1).prepare().system_.get_params()['firing__a']
probabilities = np.linspace(0.05, 0.9, 8)
prevalence = []
for lam in probabilities:
    run = ActivityDrivenEpidemicsSystem(lam=lam, random_state=1).prepare().simulate(horizon=np.arange(16) * 10.0)
    prevalence.append(np.nanmean(run.get_values('hosts.i')[-5:]))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(probabilities / 0.1, prevalence, 'o-')
ax.set_xlabel('lam / mu')
ax.set_ylabel('late prevalence')
ax.set_title(f'{edges:.0f} edges per step, 2 m <a> n = {4 * activity.mean() * activity.size:.0f}')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the edges of a step vanish at the next step, and the infection
# spreads only above its threshold.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, dt):
    """Return the trajectory of a system run with its tuned solver and a fixed seed."""
    params = system.get_params(deep=False)
    if 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=1)
    return system.prepare().simulate(_frames(until, dt))


check_system(ActivityDrivenEpidemicsSystem(random_state=1))
assert '\nReferences:\n' in str(ActivityDrivenEpidemicsSystem.__doc__)
above = _run(ActivityDrivenEpidemicsSystem(lam=0.9, random_state=1), 100, 1.0)
below = _run(ActivityDrivenEpidemicsSystem(lam=0.05, random_state=1), 100, 1.0)
assert np.nanmean(above.get_values('hosts.i')[-20:]) > 0.1
assert np.nanmean(below.get_values('hosts.i')[-1]) == 0.0
first, second = above.get_network(50), above.get_network(51)
assert first.sources.size > 0
assert not set(first.edges.tolist()) & set(second.edges.tolist())
