"""
# Kuramoto

Oscillators with different natural frequencies, each pulled towards the others, fall into step once the coupling is
strong enough: a synchronized cluster forms, and the order parameter `r` jumps from noise level to a steady high value.
On the nodes of a network the oscillators pull only their neighbours, and through delayed signals they lock at a
frequency the delay shifts.
"""

# %%
# Fifty oscillators with normally distributed frequencies of width `sigma = 1` start at random phases, with the coupling
# `K = 4`, well above the critical coupling. The blueprint puts the order parameter first, rising from about
# `1 / sqrt(N)` to near 1, with the phases in a second view.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.physics.kuramoto import KuramotoCouplingInteraction
from shared.physics.oscillators import (
    PhaseOscillatorElement,
    PhaseRotationInteraction,
    SitedOscillatorElement,
    order_parameter,
)
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import CellSpace, ContinuousSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

GRAPHS = ('watts_strogatz', 'erdos_renyi', 'barabasi_albert')


FREQUENCIES = ('normal', 'lorentzian', 'uniform', 'given')


MIN_OSCILLATORS = 2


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
    """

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
                The namespace of the source, the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        theta, t = context.get_value(f'{self.target}.theta'), context.get_value('time')
        delayed = context.get_value(f'{self.source}.theta')(t=t - context.get_value('tau'))
        self.laws_ = [DynamicLaw(target=theta.diff(t), rate=context.get_value('K') * sin(delayed - theta))]


class EdgeCouplingInteraction(Interaction):
    """Kuramoto coupling along the edges of a network.

    The coupling is `theta_i' += K sin(theta_j - theta_i - alpha)` at both ends of every edge.

    The coupling runs once per edge of the network of its oscillators, as the lines of a power grid or the gap
    junctions of neurons.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        group:
            The label of the group the laws read at the positions of a cell.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.

        K:
            The coupling strength.

        alpha:
            The phase lag.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        space: CellSpace | None = None,
        K: float = 1.0,
        alpha: float = 0.0,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.K = K
        self.alpha = alpha

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the turn of the phases at both ends of an edge towards each other.

        Args:
            context:
                The namespace of the ends `source` and `target`, the edge `edge`, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        first, second = s.get_value(f'{self.group}.theta', at='source'), s.get_value(f'{self.group}.theta', at='target')
        weight = s.get_value('K')
        self.laws_ = [
            DynamicLaw(
                target=second.diff(s.get_value('time')),
                rate=weight * sin(first - second - s.get_value('alpha')),
            ),
            DynamicLaw(
                target=first.diff(s.get_value('time')),
                rate=weight * sin(second - first - s.get_value('alpha')),
            ),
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
    """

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
        """Raise an error for a model constant the system cannot take.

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
        elements = [Element(label, states={'theta': float(phase)}) for label, phase in zip(labels, phases, strict=True)]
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
        return System(self.label, components=[*elements, *interactions])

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
            labels = [element.label for element in system.components if isinstance(element, Element)]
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
                components=[oscillators, rotation, coupling],
                observables=observables,
            )
        space = NetworkSpace(graph)
        mean_degree = 2 * graph.number_of_edges() / self.n_oscillators
        oscillators = NodeOscillatorElement('oscillators', theta=phases, space=space)
        edges = EdgeCouplingInteraction('coupling', group='oscillators', K=self.K / mean_degree)
        return System(
            self.label,
            components=[oscillators, rotation, edges],
            observables=observables,
        )


SYSTEM = 'kuramoto'

system = KuramotoSystem(n_oscillators=50, K=4.0, sigma=1.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(151) * 0.2)

# %%
# Onset of synchronization
# ------------------------
# For a normal density `g` of the frequencies, Kuramoto's theory puts the onset at `K_c = 2 / (π g(0))`, about 1.6 for
# `sigma = 1`. The time-averaged order parameter of 400 oscillators should stay at the finite-size level `~1 / sqrt(N)`
# below `K_c` and rise steeply above it.

couplings = np.linspace(0.0, 4.0, 13)
order = []
for coupling in couplings:
    system_system = KuramotoSystem(n_oscillators=400, K=coupling, sigma=1.0, random_state=1)
    run = system_system.prepare().simulate(horizon=np.arange(151) * 0.2)
    order.append(np.mean(np.asarray(run.get_values('order'))[-50:]))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(couplings, order, 'o-')
ax.axvline(2 * np.sqrt(2 * np.pi) / np.pi, linestyle='--', color='black', label='K_c = 2 / (π g(0))')
ax.set_xlabel('coupling K')
ax.set_ylabel('time-averaged order parameter r')
ax.set_title('Synchronization transition of 400 oscillators')
ax.legend()
plt.show()

# %%
# Onset of synchronization on two networks
# ----------------------------------------
# The option `graph` puts 200 oscillators on the nodes of a network of mean degree 6, coupled along its edges with
# frequencies of width `sigma = 0.5`. With the coupling divided by the mean degree, a dense random network acts much
# like all-to-all coupling, whose onset for normal frequencies is `K_c = 2 sigma sqrt(2 / pi)`, about 0.8 here. The
# time-averaged order parameter should stay near `1 / sqrt(N)` below the onset and rise above it, a little later on the
# clustered small-world ring than on the random network.

couplings = np.linspace(0.0, 3.0, 13)
fig, ax = plt.subplots(figsize=(6, 4))
for network in ('erdos_renyi', 'watts_strogatz'):
    order = []
    for coupling in couplings:
        system_system = KuramotoSystem(n_oscillators=200, graph=network, K=coupling, sigma=0.5, random_state=1)
        run = system_system.prepare().simulate(horizon=np.arange(81) * 0.5)
        order.append(np.mean(np.asarray(run.get_values('order'))[-20:]))
    ax.plot(couplings, order, 'o-', label=network.replace('_', '-'))
ax.axvline(2 * 0.5 * np.sqrt(2 / np.pi), linestyle='--', color='black', label='all-to-all K_c')
ax.axhline(1 / np.sqrt(200), linestyle=':', color='grey', label='1 / sqrt(N)')
ax.set_xlabel('coupling K')
ax.set_ylabel('time-averaged order parameter r')
ax.set_title('Synchronization of 200 oscillators on networks')
ax.legend()
plt.show()

# %%
# Collective frequency against the delay
# --------------------------------------
# The option `tau` delays every signal. Five oscillators with frequencies of mean 1 and width 0.06 are coupled all to
# all with `K = 2`. A nearly in-phase locked state turns at a frequency `Ω` that solves `Ω = 1 - K' sin(Ω τ)`, with the
# effective coupling `K' = K (N - 1) / N` since no oscillator hears itself, and it is stable where `cos(Ω τ) > 0` (Yeung
# and Strogatz), drawn in black. Up to `τ ≈ 2` the frequencies measured over a sweep of the delay should lie on the
# lowest branch. Beyond it the runs, started from random phases, settle in locked states that are not in phase, which
# the formula does not describe, so the measured frequencies leave the branches.

effective = 2.0 * 4 / 5
delays = np.linspace(0.1, 3.0, 15)
measured = []
for delay in delays:
    run = (
        KuramotoSystem(n_oscillators=5, K=2.0, omega=1.0, sigma=0.06, tau=delay, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(301) * 0.5)
    )
    times, phase = np.asarray(run.times), np.ravel(run.get_values('oscillator_0.theta'))
    late = times > 100
    measured.append(np.polyfit(times[late], phase[late], 1)[0])
omegas = np.linspace(-1.0, 3.0, 4000)
grid_delays = np.linspace(0.05, 3.0, 600)
fig, ax = plt.subplots(figsize=(6, 4))
for delay in grid_delays:
    residual = omegas - 1 + effective * np.sin(omegas * delay)
    roots = omegas[1:][np.sign(residual[1:]) != np.sign(residual[:-1])]
    stable = roots[np.cos(roots * delay) > 0]
    ax.plot(np.full(stable.size, delay), stable, '.', color='black', markersize=1)
ax.plot(delays, measured, 'o', color='tab:orange', label='simulated')
ax.set_xlabel('delay τ')
ax.set_ylabel('collective frequency Ω')
ax.set_title("Stable solutions of Ω = 1 - K' sin(Ω τ)")
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must: delayed and networked oscillators lock above the
# critical coupling and stay incoherent below it, the drift is the all-to-all sum, the natural frequencies follow
# their distribution, invalid settings are refused, and the group coupling is the lagged sine sum. The checks of
# the shared phase oscillators and their rotation close the cell.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


PHASES = np.array([0.1, 1.3, 2.9, -2.1, -0.8])


def _random_drift(system):
    """Return the problem, the phases at a random state, and the drift of a phase system there."""
    problem = system.prepare().system_._problem
    state = problem.initial_state.copy()
    state[:] = np.random.default_rng(3).uniform(0, 2 * math.pi, state.size)
    return problem, state, problem.drift(0.0, state, problem.initial_constants)


def _rate(element, coupling):
    """Return the rate of the phases of an element at its initial state."""
    problem = System(components=[element, coupling]).prepare()._problem
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    return problem.states.read(drift, f'{element.label}.theta')


def _natural_frequencies(oscillators):
    """Return the natural frequencies of the rotation of a Kuramoto system without delay."""
    return np.asarray(oscillators.prepare().system_.components[1].omega, dtype=float)


def _transition_order(K, size, **settings):
    """Return the mean order parameter over the second half of a run of some oscillators to time 60."""
    oscillators = KuramotoSystem(
        n_oscillators=size,
        K=K,
        solver=ScipyODESolver(method='RK45'),
        random_state=0,
        **settings,
    )
    run = oscillators.prepare().simulate(horizon=60)
    return _series(run, 'order')[0][run.times >= 30].mean()


check_system(KuramotoSystem(n_oscillators=50, K=4.0, sigma=1.0, random_state=0))
delayed = KuramotoSystem(n_oscillators=5, K=2.0, omega=1.0, sigma=0.06, tau=1.0, random_state=0)
assert delayed.prepare().simulate(_horizon(50, 0.1)).get_values('order')[-1] > 0.99
ring = KuramotoSystem(
    n_oscillators=6,
    K=2.0,
    sigma=0.0,
    tau=0.5,
    graph='watts_strogatz',
    degree=2,
    rewiring=0.0,
    random_state=0,
)
assert len(ring.prepare().system_.components[6:24]) == 6 + 12
for K, synchronized in ((0.3, False), (5.0, True)):
    networked = KuramotoSystem(n_oscillators=200, graph='watts_strogatz', K=K, sigma=0.5, random_state=0)
    order = np.asarray(networked.prepare().simulate(_horizon(40.0, 0.5)).get_values('order'))
    assert order[0] < 0.15
    assert bool(order[-10:].mean() > 0.8) is synchronized
for graph in ('watts_strogatz', 'erdos_renyi', 'barabasi_albert'):
    built = KuramotoSystem(n_oscillators=40, graph=graph, degree=4, random_state=0).prepare().system_
    phases = built.simulate(horizon=0).get_values('oscillators.theta')[0]
    assert np.size(phases) == built.components[0].space.graph.number_of_nodes() == 40
for settings, name in (
    ({'graph': 'lattice'}, 'graph'),
    ({'n_oscillators': 1}, 'n_oscillators'),
    ({'tau': -1.0}, 'tau'),
):
    with expect_error(ValidationError, f"The {name} of KuramotoSystem 'system'"):
        KuramotoSystem(**settings).prepare()
for K, synchronized in ((4.0, True), (0.5, False)):
    run = _run(KuramotoSystem(n_oscillators=100, K=K, random_state=0), 40.0, 1.0, solver=ScipyODESolver())
    order = _series(run, 'order')[0]
    assert (order[-10:].mean() > 0.8) == synchronized
    assert (order[-10:].mean() < 0.3) == (not synchronized)
components = KuramotoSystem(n_oscillators=50).prepare().system_
assert components.space is None
assert all(interaction.along is None for interaction in components.components[1:3])
problem, phases, rates = _random_drift(KuramotoSystem(n_oscillators=50))
omega = problem.constants.read(problem.initial_constants, 'rotation.omega')
expected = omega + 4.0 / 50 * np.sin(phases[np.newaxis, :] - phases[:, np.newaxis]).sum(axis=1)
np.testing.assert_allclose(rates, expected, atol=1e-12)
critical = 2 * math.sqrt(2 / math.pi)
for factor, synchronized in ((0.5, False), (2.0, True)):
    order = _transition_order(factor * critical, 500)
    assert (order > 0.6) == synchronized
    assert (order < 0.1) == (not synchronized)
for include_self in (False, True):
    for reduce in ('sum', 'mean'):
        group = PhaseOscillatorElement('phases', theta=PHASES, n_members=5)
        coupling = KuramotoCouplingInteraction(
            'coupling',
            target='phases',
            K=0.7,
            alpha=0.4,
            reduce=reduce,
            include_self=include_self,
        )
        terms = 0.7 * np.sin(PHASES[np.newaxis, :] - PHASES[:, np.newaxis] - 0.4)
        if not include_self:
            np.fill_diagonal(terms, 0.0)
        expected = terms.sum(axis=1) / (1 if reduce == 'sum' else 5 - (0 if include_self else 1))
        np.testing.assert_allclose(_rate(group, coupling), expected, atol=1e-12)
sited = SitedOscillatorElement(
    'ring',
    theta=PHASES,
    x=np.arange(5, dtype=float).reshape(-1, 1),
    n_members=5,
    space=ContinuousSpace((5.0,), boundary='periodic'),
)
coupling = KuramotoCouplingInteraction(
    'coupling',
    target='ring',
    K=0.7,
    alpha=0.4,
    include_self=True,
    neighborhood=Neighborhood('radius', {'radius': 1.5}),
)
expected = 0.7 * sum(np.sin(np.roll(PHASES, shift) - PHASES - 0.4) for shift in (-1, 0, 1))
np.testing.assert_allclose(_rate(sited, coupling), expected, atol=1e-12)
with expect_error(ValidationError, "'max'"):
    group = PhaseOscillatorElement('phases', theta=PHASES, n_members=5)
    coupling = KuramotoCouplingInteraction('coupling', target='phases', reduce='max')
    System(components=[group, coupling]).prepare()
_, states = np.random.default_rng(0).spawn(2)
states.uniform(0, 2 * math.pi, 50)
expected = states.normal(0.0, 1.0, 50)
np.testing.assert_array_equal(_natural_frequencies(KuramotoSystem(n_oscillators=50, random_state=0)), expected)
named = KuramotoSystem(n_oscillators=50, frequencies='normal', random_state=0)
np.testing.assert_array_equal(_natural_frequencies(named), expected)
_, states = np.random.default_rng(1).spawn(2)
states.uniform(0, 2 * math.pi, 20)
expected = 1.0 + 0.5 * states.standard_cauchy(20)
lorentzian = KuramotoSystem(n_oscillators=20, omega=1.0, sigma=0.5, frequencies='lorentzian', random_state=1)
np.testing.assert_array_equal(_natural_frequencies(lorentzian), expected)
uniform = _natural_frequencies(KuramotoSystem(n_oscillators=1000, omega=1.0, sigma=0.5, frequencies='uniform'))
assert np.all((uniform >= 0.5) & (uniform <= 1.5))
given = KuramotoSystem(n_oscillators=3, frequencies='given', frequencies_params={'values': [0.1, 0.2, 0.3]})
assert _natural_frequencies(given).tolist() == [0.1, 0.2, 0.3]
with expect_error(ValidationError, 'n_oscillators=3'):
    given.set_params(frequencies_params={'values': [0.1, 0.2, 0.3, 0.4]}).prepare()
for settings in ({'frequencies': 'cauchy'}, {'frequencies': [0.1, 0.2, 0.3]}):
    with expect_error(ValidationError, "'normal', 'lorentzian', 'uniform', 'given'"):
        KuramotoSystem(n_oscillators=3, **settings).prepare()
with expect_error(ValidationError, 'frequencies_params'):
    KuramotoSystem(n_oscillators=3, frequencies_params={'values': [0.1, 0.2, 0.3]}).prepare()
with expect_error(ValidationError, 'frequencies_params'):
    KuramotoSystem(n_oscillators=3, frequencies='given', frequencies_params={'value': [0.1]}).prepare()
quantiles = 0.5 * np.tan(np.pi * ((np.arange(300) + 0.5) / 300 - 0.5))
for factor, synchronized in ((0.5, False), (2.0, True)):
    order = _transition_order(
        factor * 2 * 0.5,
        300,
        sigma=0.5,
        frequencies='given',
        frequencies_params={'values': quantiles},
    )
    assert (order > 0.6) == synchronized
    assert (order < 0.1) == (not synchronized)
built = KuramotoSystem(n_oscillators=5, tau=0.0).prepare().system_
assert [element.n_members for element in built.components[:1]] == [5]
assert [type(interaction).__name__ for interaction in built.components[1:3]] == [
    'PhaseRotationInteraction',
    'KuramotoCouplingInteraction',
]
assert built.components[2].reduce == 'mean'
with expect_error(ValidationError, 'tau'):
    KuramotoSystem(tau=-1.0).prepare()


def _turn(clock, omega, until):
    """Return the phases of a clock turned at a natural frequency."""
    rotation = PhaseRotationInteraction('turn', target='clock', omega=omega)
    clocks = System(components=[clock, rotation]).prepare()
    return clocks.simulate(horizon=np.arange(0.0, until + 0.5 / 2, 0.5)).get_values('clock.theta')


assert math.isclose(_turn(PhaseOscillatorElement('clock', theta=0.5), -1.5, 1.0)[-1], 0.5 - 1.5, rel_tol=1e-6)
assert math.isclose(_turn(PhaseOscillatorElement('clock'), 1.0, 4.0)[-1], 4.0 - 2 * math.pi, rel_tol=1e-6)
clock = Element('clock', states={'theta': 0.5})
rotating = System(components=[clock, PhaseRotationInteraction('rotation', target='clock', omega=-1.5)])
assert math.isclose(
    rotating.prepare().simulate(horizon=_horizon(2, 0.5)).get_values('clock.theta')[-1],
    -2.5,
    rel_tol=1e-6,
)
clocks = Element('clocks', states={'theta': [0.0, 1.0]}, constants={'n_members': 2})
rotation = PhaseRotationInteraction('rotation', target='clocks', omega=[2.0, -1.0])
final = System(components=[clocks, rotation]).prepare().simulate(horizon=_horizon(1, 0.5))
np.testing.assert_allclose(final.get_values('clocks.theta')[-1], [2.0, 0.0], rtol=1e-6, atol=1e-12)
clocks = Element('clocks', states={'theta': [0.0, 0.0]}, constants={'n_members': 2})
rotating = System(components=[clocks, PhaseRotationInteraction('rotation', target='clocks')])
rotating.set_params(rotation__omega=[0.5, 1.5])
final = rotating.prepare().simulate(horizon=_horizon(1, 0.5)).get_values('clocks.theta')[-1]
np.testing.assert_allclose(final, [0.5, 1.5], rtol=1e-6)
unit = SitedOscillatorElement('unit', x=[1.0, 2.0], space=ContinuousSpace(n_dim=2))
turning = System(components=[unit, PhaseRotationInteraction('turn', target='unit', omega=2.0)]).prepare()
final = turning.simulate(horizon=_horizon(1, 0.5))
np.testing.assert_allclose(np.ravel(final.get_values('unit.theta')[-1]), [2.0], rtol=1e-6)
np.testing.assert_allclose(np.ravel(final.get_values('unit.x')[-1]), [1.0, 2.0])
