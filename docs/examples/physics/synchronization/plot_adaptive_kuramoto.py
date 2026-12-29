"""
# Adaptive Kuramoto-Sakaguchi oscillators with frequency clusters

Identical phase oscillators are coupled through weights that adapt slowly to their phase differences. Instead of one
synchronized group, the population splits into frequency clusters, groups strongly coupled inside and weakly coupled
across, each moving at its own frequency.
"""

# %%
# Fifty oscillators start at random phases with random weights, with the phase lags `alpha = 0.3 π` and
# `beta = 0.23 π` and the adaptation rate `epsilon = 0.01` of Fig. 12 of Berner et al. The default blueprint shows the
# phases on the nodes.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import sin

from shared.checks import check_system
from shared.physics.oscillators import PhaseOscillatorElement, PhaseRotationInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state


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
    """

    def __init__(
        self,
        label: str,
        *,
        kappa: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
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

        group:
            The label of the group the laws read at the positions of a cell.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.

        K:
            The coupling strength, `1 / N` for the mean coupling of `N` oscillators.

        alpha:
            The phase lag of the coupling.

        beta:
            The phase lag of the adaptation.

        epsilon:
            The rate of the adaptation.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        space: CellSpace | None = None,
        K: float = 1.0,
        alpha: float = 0.0,
        beta: float = 0.0,
        epsilon: float = 0.01,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the coupling of every link's target and the adaptation of its weight.

        Args:
            context:
                The namespace of the ends `source` and `target`, the link `edge`, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        difference = s.get_value(f'{self.group}.theta', at='target') - s.get_value(f'{self.group}.theta', at='source')
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.group}.theta', at='target').diff(s.get_value('time')),
                rate=-s.get_value('K')
                * s.get_value(f'{self.group}.kappa', at='edge')
                * sin(difference + s.get_value('alpha')),
            ),
            DynamicLaw(
                target=s.get_value(f'{self.group}.kappa', at='edge').diff(s.get_value('time')),
                rate=-s.get_value('epsilon')
                * (s.get_value(f'{self.group}.kappa', at='edge') + sin(difference + s.get_value('beta'))),
            ),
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
    """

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
            space=space.get_cells('edges'),
        )
        interactions = [
            PhaseRotationInteraction('rotation', target='nodes', omega=self.omega),
            AdaptiveCouplingInteraction(
                'adaptation',
                group='nodes',
                K=1 / self.n_oscillators,
                alpha=self.alpha,
                beta=self.beta,
                epsilon=self.epsilon,
            ),
        ]
        return System(self.label, components=[nodes, links, *interactions])


SYSTEM = 'adaptive_kuramoto'

system = AdaptiveKuramotoSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=20)
trajectory = system.prepare().simulate(horizon=np.arange(2001), observers=[observer])

# %%
# Clusters and their weights
# --------------------------
# Sorting the oscillators by their mean frequency over the last 200 time units should show a few plateaus, the
# clusters, and the matrix of weights in that order should show strong blocks on the diagonal, the clusters, with weak
# weights between them.

theta = np.asarray(trajectory.get_values('nodes.theta'))
frequencies = (theta[-1] - theta[-201]) / 200
order = np.argsort(frequencies)
sources, targets = system.prepare().system_.components[0].space.prepare().edges_[None]
weights = np.zeros((len(order), len(order)))
weights[targets, sources] = np.asarray(trajectory.get_values('links.kappa'))[-1]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(frequencies[order], 'o')
axes[0].set_xlabel('oscillator, by frequency')
axes[0].set_ylabel('mean frequency')
axes[1].imshow(weights[np.ix_(order, order)], cmap='coolwarm', vmin=-1, vmax=1)
axes[1].set_xlabel('oscillator j')
axes[1].set_ylabel('oscillator i')
axes[1].set_title('weights kappa_ij')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, identical adaptive oscillators split into clusters of one
# frequency each, and inside a cluster the weights approach `-sin(theta_i - theta_j + beta)`.

check_system(AdaptiveKuramotoSystem())
run = AdaptiveKuramotoSystem(random_state=0).prepare().simulate(horizon=np.arange(2001))
phases = np.unwrap(np.asarray(run.get_values('nodes.theta')), axis=0)
frequencies = np.sort((phases[-1] - phases[-201]) / 200)
clusters = np.split(frequencies, np.flatnonzero(np.diff(frequencies) > 0.05) + 1)
assert len(clusters) >= 2
assert max(np.ptp(cluster) for cluster in clusters) < 0.01
prepared = AdaptiveKuramotoSystem(n_oscillators=20, random_state=0).prepare()
run = prepared.simulate(horizon=np.arange(2001.0))
phases = np.unwrap(np.asarray(run.get_values('nodes.theta')), axis=0)
kappa = np.asarray(run.get_values('links.kappa'))[-1]
frequencies = (phases[-1] - phases[-201]) / 200
cluster = set(np.flatnonzero(np.abs(frequencies - np.median(frequencies)) < 0.01))
sources, targets = prepared.system_.components[0].space.prepare().edges_[None]
inside = [index for index, (j, i) in enumerate(zip(sources, targets, strict=True)) if i in cluster and j in cluster]
expected = -np.sin(phases[-1, targets[inside]] - phases[-1, sources[inside]] + 0.23 * math.pi)
assert len(inside) > 0
assert np.abs(kappa[inside] - expected).max() < 0.1
