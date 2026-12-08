"""Nonlinear consensus on temporal hypergraphs.

Opinions are pulled by triangles that switch on and off in time.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp, oo, pi, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state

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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import OpinionElement
        >>> OpinionElement('node', x=0.5).x
        0.5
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

        among:
            The path of the group of nodes.

        triangles:
            The path of the group on the hyperedges, one member per triangle.

        reinforcement:
            The exponent of the modulating function `s`.

        period:
            The period of the schedules.

        along:
            The links the laws run on, `'hyperedges'` for the triangles of the network.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

        phase:
            The phase of the schedule of every triangle, in radians.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import ThreeBodyConsensusInteraction
        >>> ThreeBodyConsensusInteraction('consensus', among='nodes', triangles='triangles').along
        'hyperedges'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role,
        triangles: Role,
        reinforcement: float = 0.0,
        period: Annotated[float, RealSet.open(0, oo)] = 1.0,
        along: str | None = 'hyperedges',
        along_params: dict[str, object] | None = None,
        phase: Annotated[npt.ArrayLike, PerMember('triangles')] = 0.0,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.triangles = triangles
        self.reinforcement = reinforcement
        self.period = period
        self.phase = phase

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the pull of the two other members of an active triangle.

        Args:
            s:
                The namespace of the elements a binding of the roles names, with the phase of the triangle.
        """
        super()._prepare(s)
        x = s.member.x
        first, second = (other.x for other in s.others)
        active = where(sin(2 * pi * s.t / s.period + s.hyperedge.phase) > 0, 1, 0)
        pull = exp(s.reinforcement * abs(first - second)) * (first + second - 2 * x)
        self.laws_: list[BaseLaw] = [RateLaw(x, active * pull)]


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

    `simulate()` runs to time 10 in frames 0.1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import HypergraphConsensusSystem
        >>> system = HypergraphConsensusSystem(n_nodes=8, triangles=0.5, random_state=0).prepare().system_
        >>> system.elements[0].x.size
        8
    """

    _horizon = np.arange(101) * 0.1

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
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        triads = [
            triad for triad in itertools.combinations(range(self.n_nodes), TRIANGLE) if rng.random() < self.triangles
        ]
        space = NetworkSpace(nx.complete_graph(self.n_nodes), hyperedges=triads)
        nodes = OpinionElement('nodes', x=rng.uniform(-1.0, 1.0, self.n_nodes), space=space)
        schedules = Element('triangles', space=space, on='hyperedges')
        consensus = ThreeBodyConsensusInteraction(
            'consensus',
            among='nodes',
            triangles='triangles',
            reinforcement=self.reinforcement,
            period=self.period,
            phase=rng.uniform(0.0, 2 * math.pi, len(triads)),
        )
        return System(self.label, elements=[nodes, schedules], interactions=[consensus])
