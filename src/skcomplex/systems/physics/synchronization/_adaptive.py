"""Adaptive networks of phase oscillators.

Their coupling weights evolve with the phases they couple.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import sin

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.oscillators import PhaseOscillatorElement, PhaseRotationInteraction


class AdaptiveLinkElement(Element):
    """Directed link of an adaptive network with the coupling weight `kappa`.

    The weight is a state that the phases of its ends adapt.

    Args:
        label:
            The label of the link or the group on the links.

        kappa:
            The initial coupling weight, or one weight per link.

        space:
            The network of the links, or `None` for one link.

        on:
            `'edges'` for one link on every edge of the network, or `None`.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import AdaptiveLinkElement
        >>> AdaptiveLinkElement('link', kappa=0.5).kappa
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        kappa: object = 0.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.kappa = kappa


class AdaptiveCouplingInteraction(Interaction):
    """Adaptive Kuramoto-Sakaguchi coupling.

    The weights relax towards a phase-lagged sine of the phase difference.

    On every directed link from `j` to `i`, the phase of `i` turns by `-K kappa_ij sin(theta_i - theta_j + alpha)` and
    the weight relaxes as `kappa_ij' = -epsilon (kappa_ij + sin(theta_i - theta_j + beta))`, so it grows between
    oscillators whose phases differ by about `-beta - pi / 2`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        among:
            The path of the group of phase oscillators on the nodes, whose edges hold the adaptive links.

        along:
            `'edges'` for the edges of the network of the oscillators, of the layer of `along_params`.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

        K:
            The coupling strength, `1 / N` for the mean coupling of `N` oscillators.

        alpha:
            The phase lag of the coupling.

        beta:
            The phase lag of the adaptation.

        epsilon:
            The rate of the adaptation.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import AdaptiveCouplingInteraction
        >>> AdaptiveCouplingInteraction('adaptation', among='nodes').epsilon
        0.01
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role,
        along: str | None = 'edges',
        along_params: dict[str, object] | None = None,
        K: float = 1.0,
        alpha: float = 0.0,
        beta: float = 0.0,
        epsilon: float = 0.01,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the coupling of every link's target and the adaptation of its weight.

        Args:
            context:
                The namespace of the ends `source` and `target`, the link `edge`, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        difference = s.target.theta - s.source.theta
        self.laws_ = [
            RateLaw(s.target.theta.diff(s.t), -s.K * s.edge.kappa * sin(difference + s.alpha)),
            RateLaw(s.edge.kappa.diff(s.t), -s.epsilon * (s.edge.kappa + sin(difference + s.beta))),
        ]


class NodeOscillatorElement(PhaseOscillatorElement):
    """Phase oscillator on a node, drawn with its phase."""

    _visual = ('sites', {'states': ['theta'], 'low': 0.0, 'high': 2 * math.pi})


class AdaptiveKuramotoSystem(BaseSystem):
    """Globally coupled phase oscillators with adaptive coupling weights.

    The weights adapt to the phase differences.

    The oscillators follow the Kuramoto-Sakaguchi model `theta_i' = omega - (1 / N) Σ_j kappa_ij sin(theta_i - theta_j +
    alpha)`, and every weight of the directed link from `j` to `i` adapts as `kappa_ij' = -epsilon (kappa_ij +
    sin(theta_i - theta_j + beta))`, Eqs. 28-29 of Berner et al. The weights are states of a group on the edges of the
    complete directed graph. Even identical oscillators split into frequency clusters: groups whose members share one
    mean frequency, strongly coupled within and weakly coupled across, with the weights inside a cluster near
    `-sin(theta_i - theta_j + beta)`. The phases and the weights start uniformly at random in `[0, 2 pi)` and `[-1, 1]`.
    The system has the phases `nodes.theta` and the weights `links.kappa`, one per directed link.

    `simulate()` runs to time 2000 in frames 1 apart by default.

    Args:
        n_oscillators:
            The number of oscillators.

        alpha:
            The phase lag of the coupling.

        beta:
            The phase lag of the adaptation.

        epsilon:
            The rate of the adaptation, slow for small values.

        omega:
            The natural frequency of every oscillator.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random initial phases and weights.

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
        - Berner et al. 2023
        - Berner et al. 2019
        - Kasatkin et al. 2017

    Examples:
        >>> from skcomplex.systems.physics.synchronization import AdaptiveKuramotoSystem
        >>> AdaptiveKuramotoSystem(n_oscillators=5).prepare().system_.elements[1].space.graph.number_of_edges()
        20
    """

    _horizon = np.arange(2001.0)

    _topics = ('synchronization', 'adaptive network', 'frequency clusters', 'phase', 'ode')

    def __init__(
        self,
        *,
        n_oscillators: int = 50,
        alpha: float = 0.3 * math.pi,
        beta: float = 0.23 * math.pi,
        epsilon: float = 0.01,
        omega: float = 0.0,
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
        self.n_oscillators = n_oscillators
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.omega = omega

    def _build_system(self) -> System:
        """Return the system of globally coupled phase oscillators whose weights adapt to the phase differences."""
        rng = check_random_state(self.random_state)
        graph = nx.complete_graph(self.n_oscillators, create_using=nx.DiGraph)
        space = NetworkSpace(graph)
        nodes = NodeOscillatorElement(
            'nodes',
            theta=rng.uniform(0.0, 2 * math.pi, self.n_oscillators),
            space=space,
        )
        links = AdaptiveLinkElement(
            'links',
            kappa=rng.uniform(-1.0, 1.0, graph.number_of_edges()),
            space=space,
            on='edges',
        )
        interactions = [
            PhaseRotationInteraction('rotation', target='nodes', omega=self.omega),
            AdaptiveCouplingInteraction(
                'adaptation',
                among='nodes',
                K=1 / self.n_oscillators,
                alpha=self.alpha,
                beta=self.beta,
                epsilon=self.epsilon,
            ),
        ]
        return System(self.label, elements=[nodes, links], interactions=interactions)
