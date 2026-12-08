"""Excitable networks of cyclic excitable elements.

The elements excite their neighbours with a transmission probability.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN, SR, exp

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, neighbors, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import AnyArray, Observable, check_random_state

EXCITED = 1


class ExcitableElement(Element):
    """Cyclic excitable element of the Kinouchi-Copelli network.

    The element is quiescent at 0, excited at 1, and refractory up to `m - 1`.

    Transitions move its phase every step. A quiescent element is excited by the external stimulus with probability
    `1 - exp(-r)`, where `r` is the stimulus rate per step, or by each excited neighbour with the transmission
    probability `p`, both parameters of the excitation, so it stays quiescent with probability `exp(-r) (1 - p)^n`
    when `n` neighbours are excited. An excited or refractory element moves to the next state, and the last refractory
    state returns to quiescence.

    Args:
        label:
            The label of the element or the site group.

        phase:
            The initial state, 0 for quiescent, 1 for excited, and 2 to `n_states - 1` for refractory.

        space:
            The space whose sites hold one member each, or `None` for one member.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import ExcitableElement
        >>> ExcitableElement('neuron').phase
        0
    """

    def __init__(
        self,
        label: str,
        *,
        phase: Annotated[float, NN] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.phase = phase


def _get_excited_fraction(phases: AnyArray) -> float:
    """Return the fraction of elements that are excited."""
    return float(np.mean(np.asarray(phases) == EXCITED))


class KinouchiCopelliSystem(BaseSystem):
    """The Kinouchi-Copelli network of excitable elements.

    Its dynamic range peaks at the critical point.

    Every element excites each quiescent neighbour with the transmission probability `p = sigma / K`, where `K` is the
    mean degree of the graph, so `sigma` is the branching ratio, the mean number of elements one excitation excites.
    Below `sigma = 1` activity dies out without a stimulus, and above it activity sustains itself. The response, the
    mean firing rate against the stimulus rate, spans the most decades of stimulus at `sigma = 1`. The system has the
    states `neurons.phase`, one value per node. Its standard observable `activity` is the fraction of excited elements,
    the firing rate per step.

    `simulate()` runs to time 1000 in frames 1 apart by default.

    Args:
        graph:
            The NetworkX graph, or `None` for an Erdős-Rényi graph of `n_nodes` nodes with mean degree 10.

        n_nodes:
            The number of nodes of the default graph.

        sigma:
            The branching ratio.

        stimulus:
            The rate `r` of the external stimulus per step, which excites a quiescent element with probability
            `1 - exp(-r)`.

        n_states:
            The number of states of the cycle, one quiescent, one excited, and `n_states - 2` refractory.

        excited:
            The initial fraction of excited elements, with the others quiescent, or `None` for states drawn uniformly
            over the cycle.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the default graph and of the initial states.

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
        - Kinouchi and Copelli 2006
        - Larremore et al. 2011

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.biology.neuroscience import KinouchiCopelliSystem
        >>> system = KinouchiCopelliSystem(graph=nx.random_regular_graph(4, 20, seed=0), sigma=1.0, random_state=0)
        >>> system = system.prepare().system_
        >>> system.get_params()['excitation__p']
        0.25
    """

    _horizon = np.arange(1001.0)

    _topics = ('excitable', 'network', 'criticality', 'dynamic range', 'stochastic')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        n_nodes: int = 1000,
        sigma: float = 1.0,
        stimulus: float = 0.0,
        n_states: int = 5,
        excited: float | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('activity', group='neurons', variable='phase', kind=_get_excited_fraction),
        ),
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
        self.n_nodes = n_nodes
        self.sigma = sigma
        self.stimulus = stimulus
        self.n_states = n_states
        self.excited = excited

    @staticmethod
    def _get_excitation(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the excitation of a quiescent element in a step.

        The stimulus or an excited neighbour excites it.
        """
        phase = s.target.phase
        excited = neighbors(where(s.target.other.phase == EXCITED, 1, 0))
        probability = 1 - exp(-s.stimulus) * (1 - s.p) ** excited
        moves = draw('transition_excitation', 'uniform') < probability
        return [UpdateLaw(phase, where(phase == 0, where(moves, EXCITED, 0), phase), source=0)]

    @staticmethod
    def _get_cycle(n_states: int) -> list[Interaction]:
        """Return the moves of an excited or refractory element to the next state.

        The element moves to the next state of its cycle, and the last state moves to rest.
        """
        return [
            Interaction(
                f'cycle_{phase}',
                roles={'target': 'neurons'},
                laws=partial(KinouchiCopelliSystem._get_move, source=phase, destination=(phase + 1) % n_states),
            )
            for phase in range(EXCITED, n_states)
        ]

    @staticmethod
    def _get_move(s: SimpleNamespace, *, source: int, destination: int) -> list[BaseLaw]:
        """Return the move of an element from one state of its cycle to the next."""
        phase = s.target.phase
        return [UpdateLaw(phase, where(phase == source, where(SR(1), destination, source), phase), source=source)]

    def _build_system(self) -> System:
        """Return the system of the Kinouchi-Copelli network of excitable elements."""
        graph = self.graph
        rng = check_random_state(self.random_state)
        graph = (
            nx.gnp_random_graph(self.n_nodes, 10 / (self.n_nodes - 1), seed=int(rng.integers(2**31)))
            if graph is None
            else graph
        )
        size = graph.number_of_nodes()
        degree = 2 * graph.number_of_edges() / size
        phase = (
            rng.integers(0, self.n_states, size=size).astype(float)
            if self.excited is None
            else (rng.random(size) < self.excited).astype(float)
        )
        neurons = ExcitableElement(
            'neurons',
            phase=phase,
            space=NetworkSpace(graph),
        )
        excitation = Interaction(
            'excitation',
            roles={'target': 'neurons'},
            laws=self._get_excitation,
            params={'p': self.sigma / degree, 'stimulus': self.stimulus},
        )
        return System(
            self.label,
            elements=[neurons],
            interactions=[excitation, *self._get_cycle(self.n_states)],
        )
