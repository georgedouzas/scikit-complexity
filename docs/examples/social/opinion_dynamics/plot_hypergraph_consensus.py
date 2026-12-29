"""
# Nonlinear consensus on a temporal hypergraph

On every active triangle of a hypergraph a node moves towards the two other members, with a pull that decays with the
distance between them. Triangles switch on and off on their own schedules. The opinions contract, and the reinforcement
makes the mean opinion drift towards the pairs that agree.
"""

# %%
# Thirty nodes hold opinions drawn between -1 and 1, and every triple of nodes is a triangle with probability 0.05. The
# default blueprint shows the mean opinion and the spread.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp, oo, pi, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role, check_random_state

TRIANGLE = 3


class OpinionElement(Element):
    """Node of a consensus process with a continuous opinion.

    Args:
        label:
            The label of the node or the group.

        x:
            The initial opinion.

        space:
            The space with one member per site, or `None` for one member.
    """

    _visual = ('sites', {'states': ['x'], 'low': -1.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


class ThreeBodyConsensusInteraction(Interaction):
    """Nonlinear three-body consensus of Neuhäuser, Mellor, and Lambiotte.

    It acts on the triangles active at the time. The focal node `i` of an active triangle `ijk` moves towards the two
    others at the rate `s(|x_j - x_k|) (x_j + x_k - 2 x_i)`, with `s(d) = exp(reinforcement * d)`, so a pair that agrees
    pulls harder for a negative reinforcement. A triangle is active when `sin(2 pi t / period + phase) > 0`, with the
    phase of the triangle, one value per member of the group on the hyperedges.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        group:
            The label of the group the laws read at the positions of a cell.

        triangles:
            The path of the group on the hyperedges, one member per triangle.

        reinforcement:
            The exponent of the modulating function `s`.

        period:
            The period of the schedules.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='hyperedges')`.

        phase:
            The phase of the schedule of every triangle, in radians.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        triangles: Role,
        reinforcement: float = 0.0,
        period: Annotated[float, RealSet.open(0, oo)] = 1.0,
        space: CellSpace | None = None,
        phase: Annotated[npt.ArrayLike, PerMember('triangles')] = 0.0,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.triangles = triangles
        self.reinforcement = reinforcement
        self.period = period
        self.phase = phase

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='hyperedges')

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the pull of the two other members of an active triangle.

        Args:
            s:
                The namespace of the elements a binding of the roles names, with the phase of the triangle.
        """
        super()._prepare(s)
        x = s.get_value(f'{self.group}.x', at='member')
        first, second = (other.x for other in s.get_value(self.group, at='others'))
        active = where(
            sin(
                2 * pi * s.get_value('time') / s.get_value('period')
                + s.get_value(f'{self.group}.phase', at='hyperedge'),
            )
            > 0,
            1,
            0,
        )
        pull = exp(s.get_value('reinforcement') * abs(first - second)) * (first + second - 2 * x)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=x, rate=active * pull)]


def _spread(s: SimpleNamespace) -> object:
    """Return the squared distance of an opinion from zero.

    The variance of the opinions averages it.
    """
    return s.x**2


class HypergraphConsensusSystem(BaseSystem):
    """The nonlinear three-body consensus system on a random hypergraph of triangles.

    The triangles switch on and off. Every triple of nodes is a triangle with probability `triangles`, and every
    triangle is active in alternate half periods from a random phase. On an active triangle `ijk`, node `i` follows
    `x_i' = s(|x_j - x_k|) (x_j + x_k - 2 x_i)` with `s(d) = exp(reinforcement * d)`. Without reinforcement the pulls of
    a triangle on its three members sum to zero, so the mean opinion stays fixed whatever the schedules. With
    reinforcement the pull depends on the member it acts on, and the mean opinion drifts towards the pairs that agree,
    for a negative reinforcement, while the opinions still reach a consensus on a connected hypergraph.

    The system has the opinions `nodes.x`, the group `triangles` on the hyperedges, the phase `consensus.phase` of every
    triangle, the mean opinion `mean_opinion`, and the mean squared opinion `spread`.

    Args:
        n_nodes:
            The number of nodes.

        triangles:
            The probability that a triple of nodes is a triangle.

        reinforcement:
            The exponent of the modulating function `s`.

        period:
            The period of the schedules of the triangles.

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
        - Neuhäuser, Mellor, and Lambiotte 2020
        - Majhi et al. 2022
    """

    _topics = ('opinion', 'consensus', 'hypergraph', 'temporal network')
    _observables = (
        Observable('mean_opinion', group='nodes', variable='x'),
        Observable('spread', _spread, group='nodes'),
    )

    def __init__(
        self,
        *,
        n_nodes: int = 30,
        triangles: float = 0.05,
        reinforcement: float = -1.0,
        period: float = 2.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.triangles = triangles
        self.reinforcement = reinforcement
        self.period = period

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        rng = check_random_state(self.random_state)
        triads = [
            triad for triad in itertools.combinations(range(self.n_nodes), TRIANGLE) if rng.random() < self.triangles
        ]
        space = NetworkSpace(nx.complete_graph(self.n_nodes), hyperedges=triads)
        nodes = OpinionElement('nodes', x=rng.uniform(-1.0, 1.0, self.n_nodes), space=space)
        schedules = Element('triangles', space=space.get_cells('hyperedges'))
        consensus = ThreeBodyConsensusInteraction(
            'consensus',
            group='nodes',
            triangles='triangles',
            reinforcement=self.reinforcement,
            period=self.period,
            phase=rng.uniform(0.0, 2 * math.pi, len(triads)),
        )
        return System(self.label, components=[nodes, schedules, consensus])


SYSTEM = 'hypergraph_consensus'

system = HypergraphConsensusSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(101) * 0.1, observers=[observer])

# %%
# The mean opinion
# ----------------
# Without reinforcement the pulls of a triangle on its three members sum to zero, so the mean opinion should stay fixed
# whatever the schedules. A negative reinforcement breaks that symmetry and the mean opinion should move away from its
# initial value, while the opinions still contract.

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for reinforcement in (0.0, -1.0):
    run = (
        HypergraphConsensusSystem(reinforcement=reinforcement, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(101) * 0.1)
    )
    opinions = np.asarray(run.get_values('nodes.x'))
    opinions = opinions.reshape(len(opinions), -1)
    label = f'reinforcement {reinforcement}'
    axes[0].plot(opinions.mean(axis=1), label=label)
    axes[1].plot(opinions.std(axis=1), label=label)
axes[0].set_xlabel('step')
axes[0].set_ylabel('mean opinion')
axes[1].set_xlabel('step')
axes[1].set_ylabel('standard deviation of the opinions')
axes[0].legend()
fig.suptitle('Reinforcement moves the mean, and the opinions contract')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and linear consensus keeps the mean opinion and nonlinear
# consensus moves it.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


check_system(HypergraphConsensusSystem(random_state=0))

# Linear three-body consensus on switching triangles reaches the initial mean opinion.
opinions = _run(HypergraphConsensusSystem(reinforcement=0.0, random_state=0), 10.0, dt=0.1).get_values('nodes.x')
assert np.isclose(opinions[-1].mean(), opinions[0].mean(), atol=1e-9)
assert opinions[-1].std() < 1e-6

# Nonlinear three-body consensus reaches a consensus away from the initial mean opinion.
opinions = _run(HypergraphConsensusSystem(reinforcement=-2.0, random_state=0), 10.0, dt=0.1).get_values('nodes.x')
assert abs(opinions[-1].mean() - opinions[0].mean()) > 0.01
assert opinions[-1].std() < 1e-6

# The opinions do not move in a half period when no triangle is active.
system = HypergraphConsensusSystem(period=4.0, random_state=0).prepare().system_
phase = np.full_like(np.asarray(system.get_params()['consensus__phase'], dtype=float), np.pi)
system = system.set_params(consensus__phase=phase)
opinions = _run(system, 2.0, dt=0.1).get_values('nodes.x')
assert np.allclose(opinions[-1], opinions[0])
