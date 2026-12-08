"""Kuramoto systems.

The module covers phase oscillators coupled all to all, on networks, delayed, in populations, on rings, and as a mean
field.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, cos, oo, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import neighbors, reduction
from ....core.components.spaces import BaseNeighborhood, ContinuousSpace, Neighborhood, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.oscillators import (
    PhaseOscillatorElement,
    PhaseRotationInteraction,
    SitedOscillatorElement,
    StuartLandauInteraction,
    order_parameter,
)

REDUCTIONS = ('sum', 'mean')
GRAPHS = ('watts_strogatz', 'erdos_renyi', 'barabasi_albert')
FREQUENCIES = ('normal', 'lorentzian', 'uniform', 'given')
MIN_OSCILLATORS = 2


class KuramotoCouplingInteraction(Interaction):
    """Kuramoto coupling `theta_i' += K sum_j sin(theta_j - theta_i - alpha)` of the phases of a group.

    The sum, or the mean, runs over every other member of the group, or over the members within a neighbourhood such as
    `Neighborhood('radius', {'radius': r})`. With `include_self` it also runs over `j = i`, whose term `-K sin(alpha)`
    slows every phase. Over the whole group, the coupling reads the group sums of `sin theta` and `cos theta` once, so
    it costs time linear in the size of the group, as for fireflies that all see each other or the generators of one
    grid.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of oscillators.

        K:
            The coupling strength of one pair.

        alpha:
            The phase lag.

        reduce:
            `'sum'` or `'mean'`.

        include_self:
            Whether the sum also runs over the member itself.

        neighborhood:
            The neighbourhood of every member, or `None` for the whole group.

    Raises:
        ValidationError:
            The reduction is neither `'sum'` nor `'mean'`.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.physics.common.oscillators import PhaseOscillatorElement
        >>> from skcomplex.systems.physics.synchronization import KuramotoCouplingInteraction
        >>> phases = PhaseOscillatorElement('phases', theta=[0.0, 1.0, 2.0, 3.0], n_members=4)
        >>> coupling = KuramotoCouplingInteraction('coupling', target='phases', K=2.0, reduce='mean')
        >>> system = System(elements=[phases], interactions=[coupling]).prepare()
        >>> theta = system.simulate(horizon=np.arange(21.0)).get_values('phases.theta')
        >>> round(float(np.ptp(theta[-1])), 6)
        0.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: float = 1.0,
        alpha: float = 0.0,
        reduce: str = 'sum',
        include_self: bool = False,
        neighborhood: BaseNeighborhood | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.K = K
        self.alpha = alpha
        self.reduce = reduce
        self.include_self = include_self
        self.neighborhood = neighborhood

    def _get_group_sum(self, context: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the sum of the sines over the whole group and the number of terms, from the group sums."""
        theta = context.target.theta
        shifted = theta + context.alpha
        sines, cosines = reduction(sin(theta)), reduction(cos(theta))
        summed = sines * cos(shifted) - cosines * sin(shifted)
        if self.include_self:
            return summed, reduction(1, kind='count')
        return summed + sin(context.alpha), reduction(1, kind='count') - 1

    def _get_neighbour_sum(self, context: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the sum of the sines over the neighbourhood and the number of terms."""
        theta, other = context.target.theta, context.target.other.theta
        summed = neighbors(sin(other - theta - context.alpha), neighborhood=self.neighborhood)
        terms = neighbors(SR(1), neighborhood=self.neighborhood)
        if self.include_self:
            return summed - sin(context.alpha), terms + 1
        return summed, terms

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The reduction is neither `'sum'` nor `'mean'`.
        """
        super()._check()
        if self.reduce not in REDUCTIONS:
            error_msg = f'Unknown reduction {self.reduce!r}. Use one of {", ".join(REDUCTIONS)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases from the lagged sines of the other phases.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        get_sum = self._get_group_sum if self.neighborhood is None else self._get_neighbour_sum
        summed, terms = get_sum(context)
        rate = context.K * summed if self.reduce == 'sum' else context.K * summed / terms
        self.laws_ = [RateLaw(context.target.theta.diff(context.t), rate)]


class DelayedCouplingInteraction(Interaction):
    """Delayed sine coupling of one phase oscillator to another.

    The coupling is `theta_t' += K sin(theta_s(t - tau) - theta_t)`.

    The target reads the phase of the source as it was a delay `tau` earlier, as a signal that travels along a nerve
    or a cable.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        source:
            The path of the oscillator whose delayed phase the coupling reads.

        target:
            The path of the oscillator whose phase the coupling turns.

        K:
            The coupling strength.

        tau:
            The delay.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import DelayedCouplingInteraction
        >>> DelayedCouplingInteraction('coupling', source='a', target='b', tau=2.0).tau
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        K: float = 1.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.K = K
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `K sin(theta_s(t - tau) - theta_t)` of the phase of the target.

        Args:
            context:
                The namespace of the source, the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        theta, t = context.target.theta, context.t
        delayed = context.source.theta(t=t - context.tau)
        self.laws_ = [RateLaw(theta.diff(t), context.K * sin(delayed - theta))]


class EdgeCouplingInteraction(Interaction):
    """Kuramoto coupling along the edges of a network.

    The coupling is `theta_i' += K sin(theta_j - theta_i - alpha)` at both ends of every edge.

    The coupling runs once per edge of the network of its oscillators, as the lines of a power grid or the gap
    junctions of neurons.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        among:
            The path of the group of oscillators on the nodes.

        along:
            `'edges'` for the edges of the network of the oscillators, of the layer of `along_params`.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

        K:
            The coupling strength.

        alpha:
            The phase lag.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import EdgeCouplingInteraction
        >>> EdgeCouplingInteraction('coupling', among='nodes', K=0.5).K
        0.5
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
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.K = K
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the turn of the phases at both ends of an edge towards each other.

        Args:
            context:
                The namespace of the ends `source` and `target`, the edge `edge`, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        first, second = s.source.theta, s.target.theta
        weight = s.K
        self.laws_ = [
            RateLaw(second.diff(s.t), weight * sin(first - second - s.alpha)),
            RateLaw(first.diff(s.t), weight * sin(second - first - s.alpha)),
        ]


class NodeOscillatorElement(PhaseOscillatorElement):
    """Phase oscillator on a node, drawn with its phase."""

    _visual = ('sites', {'states': ['theta'], 'low': 0.0, 'high': 2 * math.pi})


class KuramotoSystem(BaseSystem):
    """Kuramoto oscillators coupled all to all or along a network, at once or through delayed signals.

    Oscillator `i` follows `theta_i' = omega_i + (K / N) sum_j sin(theta_j(t - tau) - theta_i)` over every other
    oscillator `j`, or `theta_i' = omega_i + (K / <k>) sum_j A_ij sin(theta_j(t - tau) - theta_i)` over its
    neighbours on a network of mean degree `<k>`. The natural frequencies are drawn around `omega` from a normal,
    a Lorentzian, or a uniform distribution of width `sigma`, or given one per oscillator, and the phases uniformly
    from the circle. Without delay and network, every oscillator reads the group means of `cos theta` and `sin theta`,
    so the coupling costs time linear in the number of oscillators. Above the critical coupling `K_c = 2 / (pi g(0))`
    of the density `g` of the frequencies a synchronized cluster forms, and the order parameter `r`, the modulus of
    the mean of `exp(i theta)`, grows from about `1 / sqrt(N)` towards 1. The critical coupling is
    `2 sigma sqrt(2 / pi)` for normal, `2 sigma` for Lorentzian, and `4 sigma / pi` for uniform frequencies. The
    Lorentzian draws have far tails that make the steps of an adaptive solver small, and evenly spaced quantiles,
    `omega + sigma * np.tan(np.pi * ((np.arange(n) + 0.5) / n - 0.5))`, given as the values of `'given'`, avoid
    them. Small-world
    shortcuts of a network lower the coupling it needs. A delay shifts the frequency of the locked state, which solves
    `Omega = omega - K' sin(Omega tau)` near the in-phase state.

    Without delay the system has the phases `oscillators.theta`, and with a delay the phases `oscillator_<i>.theta`.
    The rotation holds the natural frequencies, `rotation.omega`, or `rotation_<i>.omega` with a delay. It records
    the order parameter `order`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        n_oscillators:
            The number of oscillators.

        K:
            The coupling strength.

        sigma:
            The width of the natural frequencies, the standard deviation of normal frequencies, the half width at half
            maximum of Lorentzian ones, and the half width of the interval of uniform ones.

        omega:
            The centre of the natural frequencies.

        frequencies:
            The distribution of the natural frequencies, `'normal'`, `'lorentzian'`, or `'uniform'`, or `'given'` for
            the values of `frequencies_params`.

        frequencies_params:
            The settings of `frequencies`, `{'values': ...}` with one frequency per oscillator for `'given'`, or `None`
            for the distributions, which read `omega` and `sigma`.

        graph:
            The generator of the network, `'watts_strogatz'`, `'erdos_renyi'`, or `'barabasi_albert'`, or `None` for
            coupling all to all.

        degree:
            The mean degree of the network, even for the Watts-Strogatz ring.

        rewiring:
            The probability of rewiring every edge of the Watts-Strogatz ring.

        tau:
            The delay of the coupling, or 0 for none.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network, the frequencies, and the phases, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the order parameter.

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

    Raises:
        ValidationError:
            The number of oscillators, the frequencies, the graph, the degree, or the delay is invalid, named in the
            message.

    References:
        - Kuramoto 1984
        - Datseris and Parlitz 2022
        - Gros 2015
        - Jensen 2023
        - Arenas et al. 2008
        - Yeung and Strogatz 1999

    Examples:
        >>> from skcomplex.systems.physics.synchronization import KuramotoSystem
        >>> system = KuramotoSystem(n_oscillators=10).prepare().system_
        >>> system.elements[0].n_members, system.space
        (10, None)
        >>> system = KuramotoSystem(n_oscillators=20, graph='watts_strogatz', degree=4).prepare().system_
        >>> system.elements[0].space.graph.number_of_edges()
        40
        >>> len(KuramotoSystem(n_oscillators=3, tau=1.0).prepare().system_.interactions)
        9
        >>> import numpy as np
        >>> n, sigma = 4, 0.5
        >>> quantiles = sigma * np.tan(np.pi * ((np.arange(n) + 0.5) / n - 0.5))
        >>> system = KuramotoSystem(n_oscillators=n, frequencies='given', frequencies_params={'values': quantiles})
        >>> system.prepare().system_.interactions[0].omega.round(3).tolist()
        [-1.207, -0.207, 0.207, 1.207]
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('synchronization', 'oscillators', 'phase', 'mean field', 'network', 'delay')

    def __init__(
        self,
        *,
        n_oscillators: int = 50,
        K: float = 4.0,
        sigma: float = 1.0,
        omega: float = 0.0,
        frequencies: str = 'normal',
        frequencies_params: Mapping[str, object] | None = None,
        graph: str | None = None,
        degree: int = 6,
        rewiring: float = 0.1,
        tau: float = 0.0,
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
        self.K = K
        self.sigma = sigma
        self.omega = omega
        self.frequencies = frequencies
        self.frequencies_params = frequencies_params
        self.graph = graph
        self.degree = degree
        self.rewiring = rewiring
        self.tau = tau

    @staticmethod
    def _get_graph(
        name: str,
        n_nodes: int,
        degree: int,
        rewiring: float,
        random_state: np.random.Generator,
    ) -> nx.Graph:
        """Return a network of a generator with a mean degree near `degree`."""
        if name == 'watts_strogatz':
            return nx.watts_strogatz_graph(n_nodes, degree, rewiring, seed=random_state)
        if name == 'erdos_renyi':
            return nx.gnp_random_graph(n_nodes, degree / (n_nodes - 1), seed=random_state)
        return nx.barabasi_albert_graph(n_nodes, max(degree // 2, 1), seed=random_state)

    @staticmethod
    def _get_delayed_order(labels: Sequence[str], t: float, values: Mapping[str, object]) -> float:
        """Return the order parameter of the phases of separate oscillators."""
        del t
        phases = np.array([float(np.ravel(np.asarray(values[f'{label}.theta'], dtype=float))[0]) for label in labels])
        return float(np.abs(np.exp(1j * phases).mean()))

    def _check_frequencies(self, owner: str) -> None:
        """Raise an error for a distribution of the frequencies that is no option, or settings it does not take."""
        if not isinstance(self.frequencies, str) or self.frequencies not in FREQUENCIES:
            error_msg = (
                f'The frequencies of {owner} is {self.frequencies!r}. Use one of {", ".join(map(repr, FREQUENCIES))}, '
                "and give the values of 'given' in frequencies_params."
            )
            raise ValidationError(error_msg)
        params = self.frequencies_params
        if self.frequencies != 'given':
            if params is not None:
                error_msg = f'The frequencies_params of {owner} is {params!r}. Give None for {self.frequencies!r}.'
                raise ValidationError(error_msg)
            return
        if not isinstance(params, Mapping) or set(params) != {'values'}:
            error_msg = f"The frequencies_params of {owner} is {params!r}. Give {{'values': ...}} for 'given'."
            raise ValidationError(error_msg)
        values = params['values']
        count = len(values) if isinstance(values, Sequence | np.ndarray) else 1
        if count != self.n_oscillators:
            error_msg = (
                f"The frequencies_params of {owner} holds {count} values for 'given'. Give one per oscillator, "
                f'n_oscillators={self.n_oscillators}.'
            )
            raise ValidationError(error_msg)

    def _get_frequencies(self, states: np.random.Generator) -> npt.NDArray[np.float64]:
        """Return the natural frequencies, drawn from their distribution or given."""
        size = self.n_oscillators
        if self.frequencies == 'lorentzian':
            return self.omega + self.sigma * states.standard_cauchy(size)
        if self.frequencies == 'uniform':
            return states.uniform(self.omega - self.sigma, self.omega + self.sigma, size)
        if self.frequencies == 'given' and self.frequencies_params is not None:
            return np.asarray(self.frequencies_params['values'], dtype=float)
        return states.normal(self.omega, self.sigma, size)

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The number of oscillators, the frequencies, the graph, the degree, or the delay is invalid, named in
                the message.
        """
        super()._check()
        owner = self._get_owner()
        if not isinstance(self.n_oscillators, int) or self.n_oscillators < MIN_OSCILLATORS:
            error_msg = f'The n_oscillators of {owner} is {self.n_oscillators!r}. Give at least 2 oscillators.'
            raise ValidationError(error_msg)
        self._check_frequencies(owner)
        if self.graph is not None and self.graph not in GRAPHS:
            error_msg = f'The graph of {owner} is {self.graph!r}. Use None or one of {", ".join(map(repr, GRAPHS))}.'
            raise ValidationError(error_msg)
        if self.graph is not None and (not isinstance(self.degree, int) or not 0 < self.degree < self.n_oscillators):
            error_msg = f'The degree of {owner} is {self.degree!r}. Give a positive degree below n_oscillators.'
            raise ValidationError(error_msg)
        if self.tau < 0:
            error_msg = f'The tau of {owner} is {self.tau!r}. Give a delay of 0 or more.'
            raise ValidationError(error_msg)

    def _get_delayed(
        self,
        phases: npt.NDArray[np.float64],
        omegas: npt.NDArray[np.float64],
        graph: nx.Graph | None,
    ) -> System:
        """Return the system of oscillators that read each other's delayed phases, all to all or along the edges."""
        labels = [f'oscillator_{index}' for index in range(self.n_oscillators)]
        elements = [Element(label, values={'theta': float(phase)}) for label, phase in zip(labels, phases, strict=True)]
        interactions: list[Interaction] = [
            PhaseRotationInteraction(f'rotation_{index}', target=label, omega=float(omega))
            for index, (label, omega) in enumerate(zip(labels, omegas, strict=True))
        ]
        if graph is None:
            pairs = [(source, target) for source in range(self.n_oscillators) for target in range(self.n_oscillators)]
            pairs = [(source, target) for source, target in pairs if source != target]
            strength = self.K / self.n_oscillators
        else:
            pairs = [*graph.edges, *((target, source) for source, target in graph.edges)]
            strength = self.K / (2 * graph.number_of_edges() / self.n_oscillators)
        interactions += [
            DelayedCouplingInteraction(
                f'coupling_{source}_{target}',
                source=labels[source],
                target=labels[target],
                K=strength,
                tau=self.tau,
            )
            for source, target in pairs
        ]
        return System(self.label, elements=elements, interactions=interactions)

    def _build_system(self) -> System:
        """Return the system of Kuramoto oscillators, all to all or on a network, at once or delayed."""
        structure, states = check_random_state(self.random_state).spawn(2)
        graph = (
            None
            if self.graph is None
            else KuramotoSystem._get_graph(self.graph, self.n_oscillators, self.degree, self.rewiring, structure)
        )
        phases = states.uniform(0, 2 * math.pi, self.n_oscillators)
        omegas = self._get_frequencies(states)
        if self.tau > 0:
            system = self._get_delayed(phases, omegas, graph)
            labels = [element.label for element in system.elements]
            order = Observable('order', function=partial(KuramotoSystem._get_delayed_order, labels))
            return system.set_params(observables=() if self.observables else (order,))
        observables = () if self.observables else tuple(order_parameter('order', 'oscillators'))
        rotation = PhaseRotationInteraction('rotation', target='oscillators', omega=omegas)
        if graph is None:
            oscillators = PhaseOscillatorElement('oscillators', theta=phases, n_members=self.n_oscillators)
            coupling = KuramotoCouplingInteraction(
                'coupling',
                target='oscillators',
                K=self.K,
                reduce='mean',
                include_self=True,
            )
            return System(
                self.label,
                elements=[oscillators],
                interactions=[rotation, coupling],
                observables=observables,
            )
        space = NetworkSpace(graph)
        mean_degree = 2 * graph.number_of_edges() / self.n_oscillators
        oscillators = NodeOscillatorElement('oscillators', theta=phases, space=space)
        edges = EdgeCouplingInteraction('coupling', among='oscillators', K=self.K / mean_degree)
        return System(
            self.label,
            elements=[oscillators],
            interactions=[rotation, edges],
            observables=observables,
        )


class PopulationCouplingInteraction(Interaction):
    """Kuramoto-Sakaguchi coupling of a population to the mean of a population of one size.

    Oscillator `i` of the target turns as `theta_i' += (K / N) sum_j sin(theta_j - theta_i - alpha)`, a sum over every
    member `j` of the source, the oscillator itself included when the source is the target. The coupling reads the
    sums of `sin theta` and `cos theta` of the source once, so it costs time linear in the size of the populations, as
    for two groups of fireflies or two hemispheres of a brain.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the population whose phases the coupling turns.

        source:
            The path of the population whose phases the coupling reads, of the size of the target.

        K:
            The coupling strength.

        alpha:
            The phase lag.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import PopulationCouplingInteraction
        >>> PopulationCouplingInteraction('coupling', target='first', source='second', alpha=1.5).alpha
        1.5
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, source: Role, K: float = 1.0, alpha: float = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.K = K
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases of the target from the sums of the source.

        Args:
            context:
                The namespace of the target, the source, the time `t`, and the parameters.
        """
        super()._prepare(context)
        theta, phases = context.target.theta, context.source.theta
        shifted = theta + context.alpha
        sines, cosines = reduction(sin(phases)), reduction(cos(phases))
        rate = context.K * (sines * cos(shifted) - cosines * sin(shifted)) / reduction(1, kind='count')
        self.laws_ = [RateLaw(theta.diff(context.t), rate)]


class KuramotoSakaguchiChimeraSystem(BaseSystem):
    """Two populations of identical phase oscillators with phase lag.

    One population synchronizes and one drifts.

    Oscillator `i` of population `p` follows `theta_i' = sum_q (K_pq / N) sum_j sin(theta_j - theta_i - alpha)`, with
    the stronger coupling `mu = (1 + A) / 2` inside a population, the weaker `nu = (1 - A) / 2` between them, and the
    lag `alpha = pi / 2 - beta`. Every population reads the means of `cos theta` and `sin theta` of both populations.
    The first population starts nearly synchronized and the second spread over the circle. The populations settle in a
    chimera, where one is fully synchronized and the other keeps drifting with a partial order parameter, which breathes
    for `A = 0.2`. Which population ends up coherent depends on the initial phases. The system has the phases
    `first.theta` and `second.theta` and the order parameters `first_order` and `second_order`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        n_oscillators:
            The number of oscillators of every population.

        A:
            The disparity of the couplings inside and between the populations.

        beta:
            The distance of the phase lag from `pi / 2`.

        spread:
            The width of the initial phases of the first population.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial phases.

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
        - Abrams et al. 2008
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.physics.synchronization import KuramotoSakaguchiChimeraSystem
        >>> len(KuramotoSakaguchiChimeraSystem(n_oscillators=4).prepare().system_.interactions)
        4
    """

    _horizon = np.arange(101.0)

    _topics = ('synchronization', 'oscillators', 'phase', 'chimera')

    def __init__(
        self,
        *,
        n_oscillators: int = 32,
        A: float = 0.2,
        beta: float = 0.1,
        spread: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            *order_parameter('first_order', 'first'),
            *order_parameter('second_order', 'second'),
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
        self.n_oscillators = n_oscillators
        self.A = A
        self.beta = beta
        self.spread = spread

    def _build_system(self) -> System:
        """Return the system of two populations of identical phase oscillators with phase lag."""
        rng = check_random_state(self.random_state)
        alpha, mu, nu = math.pi / 2 - self.beta, (1 + self.A) / 2, (1 - self.A) / 2
        first = rng.normal(0.0, self.spread, self.n_oscillators)
        second = rng.uniform(0, 2 * math.pi, self.n_oscillators)
        populations = [
            Element('first', values={'theta': first}, n_members=self.n_oscillators),
            Element('second', values={'theta': second}, n_members=self.n_oscillators),
        ]
        interactions = [
            PopulationCouplingInteraction(
                f'{target}_from_{source}',
                target=target,
                source=source,
                K=mu if target == source else nu,
                alpha=alpha,
            )
            for target in ('first', 'second')
            for source in ('first', 'second')
        ]
        return System(self.label, elements=populations, interactions=interactions)


class RingSitedOscillatorElement(SitedOscillatorElement):
    """Phase oscillator with a place, drawn on the phase ring at its place."""

    _visual = ('phase_ring', {'phase': 'theta', 'position': 'x'})


class NonlocalRingChimeraSystem(BaseSystem):
    """Identical phase oscillators on a ring.

    Each oscillator is coupled to its `R` nearest neighbours on both sides.

    Oscillator `i` follows `phi_i' = omega - (1 / 2R) sum_{j = i - R}^{i + R} sin(phi_i - phi_j + alpha)`, where the sum
    includes the oscillator itself. Near `alpha = pi / 2`, coherent and incoherent domains coexist on the ring as a
    chimera state, which is a long transient on small rings. The system has the phases `ring.theta` and the places of
    the oscillators `ring.x`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        n_oscillators:
            The number of oscillators on the ring.

        R:
            The range of the coupling.

        alpha:
            The phase lag.

        omega:
            The natural frequency.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial phases.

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
        - Kuramoto and Battogtokh 2002
        - Datseris and Parlitz 2022

    Examples:
        >>> from skcomplex.systems.physics.synchronization import NonlocalRingChimeraSystem
        >>> system = NonlocalRingChimeraSystem(n_oscillators=20, R=3).prepare().system_
        >>> system.interactions[1].neighborhood.kind_params['radius']
        3.5
    """

    _horizon = np.arange(101.0)

    _topics = ('synchronization', 'oscillators', 'phase', 'chimera', 'nonlocal coupling')

    def __init__(
        self,
        *,
        n_oscillators: int = 100,
        R: int = 14,
        alpha: float = 1.46,
        omega: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = tuple(order_parameter('order', 'ring')),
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
        self.R = R
        self.alpha = alpha
        self.omega = omega

    def _build_system(self) -> System:
        """Return the system of identical phase oscillators on a ring, each coupled to its `R` nearest neighbours."""
        ring = RingSitedOscillatorElement(
            'ring',
            theta=check_random_state(self.random_state).uniform(0, 2 * math.pi, self.n_oscillators),
            x=np.arange(self.n_oscillators, dtype=float).reshape(-1, 1),
            n_members=self.n_oscillators,
            space=ContinuousSpace((float(self.n_oscillators),), boundary='periodic'),
        )
        interactions = [
            PhaseRotationInteraction('rotation', target='ring', omega=self.omega),
            KuramotoCouplingInteraction(
                'coupling',
                target='ring',
                K=1 / (2 * self.R),
                alpha=self.alpha,
                include_self=True,
                neighborhood=Neighborhood('radius', {'radius': self.R + 0.5}),
            ),
        ]
        return System(self.label, elements=[ring], interactions=interactions)


class OttAntonsenSystem(BaseSystem):
    """The Ott-Antonsen equation for the order parameter of Kuramoto oscillators.

    The oscillators are infinitely many.

    For natural frequencies with a Lorentzian distribution of center `omega` and half width `Delta`, the complex order
    parameter `z = x + i y` follows exactly `z' = (i omega - Delta) z + (K / 2)(1 - |z|²) z`, a Stuart-Landau oscillator
    with the growth rate `K / 2 - Delta` and the saturation `K / 2`. Its modulus settles at `sqrt(1 - 2 Delta / K)`
    above the critical coupling `K_c = 2 Delta`, and at 0 below it. The system has the real part `field.x` and the
    imaginary part `field.y` of the order parameter.

    `simulate()` runs to time 30 in frames 0.1 apart by default.

    Args:
        r:
            The initial modulus of the order parameter.

        K:
            The coupling strength.

        Delta:
            The half width of the distribution of natural frequencies.

        omega:
            The center of the distribution of natural frequencies.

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
        - Ott and Antonsen 2008
        - Bick et al. 2020

    Examples:
        >>> from skcomplex.systems.physics.synchronization import OttAntonsenSystem
        >>> OttAntonsenSystem(K=3.0).prepare().system_.interactions[0].kappa
        1.5
    """

    _horizon = np.arange(301) * 0.1

    _topics = ('synchronization', 'ode', 'mean field', 'dimension reduction')

    def __init__(
        self,
        *,
        r: float = 0.1,
        K: float = 2.0,
        Delta: float = 0.5,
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
        self.r = r
        self.K = K
        self.Delta = Delta
        self.omega = omega

    def _build_system(self) -> System:
        """Return the system of the order parameter, a Stuart-Landau oscillator."""
        values = {'x': self.r, 'y': 0.0}
        flow = StuartLandauInteraction(
            'flow',
            target='field',
            mu=self.K / 2 - self.Delta,
            kappa=self.K / 2,
            omega=self.omega,
        )
        return System(self.label, elements=[Element('field', values=values)], interactions=[flow])
