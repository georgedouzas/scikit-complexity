"""
# STDP network

Theta neurons on a random directed network change their synapses by the timing of their spikes: a synapse grows when its
presynaptic neuron fires shortly before its postsynaptic neuron and shrinks when it fires shortly after. Neurons that
fire at different rates meet at all delays, so the window's balance of potentiation and depression decides the drift.
"""

# %%
# The example builds `STDPNetworkSystem` with a window dominated by depression. The observer saves every other frame
# with the default blueprint, whose primary view is the network with its synapses.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import cos, oo
from sage.sets.real_set import RealSet

from shared.biology.excitable import ThetaNeuronElement, ThetaNeuronInteraction
from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.components.laws.utils import (
    where,
)
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Period, Role, check_random_state


class SynapseElement(Element):
    """Synapse on an edge of a network, with an efficacy that plasticity changes.

    Args:
        label:
            The label of the synapse or of the group on the edges.

        kappa:
            The initial efficacy.

        space:
            The network whose edges hold one synapse each, or `None` for one synapse.

        on:
            `'edges'` for one synapse per edge of the network, or `None` for one synapse.
    """

    def __init__(
        self,
        label: str,
        *,
        kappa: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.kappa = kappa


class TracedThetaNeuronElement(ThetaNeuronElement):
    """Theta neurons with a presynaptic trace `a` and a postsynaptic trace `b` of their own spikes.

    Args:
        label:
            The label of the neuron or the group.

        theta:
            The initial phase.

        a:
            The initial presynaptic trace.

        b:
            The initial postsynaptic trace.

        space:
            The network whose nodes hold one neuron each, or `None` for one neuron.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[float | Array, Period(2 * math.pi)] = 0.0,
        a: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        b: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, theta=theta, space=space)
        self.a = a
        self.b = b


class SpikeTraceInteraction(Interaction):
    """Traces of the spikes of theta neurons, which spike-timing-dependent plasticity reads.

    A spike is the smooth pulse `P(theta) = (1 - cos theta)^2 * 2 / 3`, of unit mean over the phase, which peaks as the
    phase passes π. The presynaptic trace `a` and the postsynaptic trace `b` rise with every pulse and decay with the
    times `tau_plus` and `tau_minus`, `da/dt = P(theta) - a / tau_plus` and `db/dt = P(theta) - b / tau_minus`, so
    they hold the recent spikes weighted by the exponential windows of the plasticity.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the neurons, whose values are `theta`, `a`, and `b`.

        tau_plus:
            The decay time of the presynaptic trace.

        tau_minus:
            The decay time of the postsynaptic trace.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        tau_plus: Annotated[float, RealSet.open(0, oo)] = 2.0,
        tau_minus: Annotated[float, RealSet.open(0, oo)] = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the traces of the spikes of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        pulse = 2 * (1 - cos(s.theta)) ** 2 / 3
        self.laws_ = [
            DynamicLaw(target=s.a, rate=pulse - s.a / context.tau_plus),
            DynamicLaw(target=s.b, rate=pulse - s.b / context.tau_minus),
        ]


class SpikeTimingPlasticityInteraction(Interaction):
    """Pulse coupling along plastic synapses.

    The efficacy of a synapse follows the timing of the spikes at both ends.

    The presynaptic neuron at the source of an edge drives the postsynaptic neuron at its target with the current
    `(1 + cos theta_post) kappa P(theta_pre) / k`, where `k` is the mean in-degree. The efficacy grows when the
    postsynaptic neuron fires after the presynaptic one and shrinks when it fires before, `dkappa/dt = epsilon (A_plus
    a_pre P(theta_post) - A_minus b_post P(theta_pre))`, the window `W(dt) = A_plus exp(-dt / tau_plus)` for `dt > 0`
    and `-A_minus exp(dt / tau_minus)` for `dt < 0` applied to every pair of spikes through the traces. Soft bounds
    scale potentiation by `kappa_max - kappa` and depression by `kappa`, so the efficacy stays between 0 and
    `kappa_max`.

    Args:
        label:
            The label of the interaction.

        among:
            The path of the group of traced theta neurons on the nodes. The efficacies `kappa` are values of the group
            of synapses on the edges.

        k:
            The mean in-degree that normalizes the coupling.

        epsilon:
            The learning rate.

        A_plus:
            The amplitude of potentiation.

        A_minus:
            The amplitude of depression.

        kappa_max:
            The largest efficacy.

        along:
            The edges the laws run on, `'edges'` for the edges of the network the neurons live on.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        A_plus: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        A_minus: Annotated[float, RealSet.closed_open(0, oo)] = 1.05,
        kappa_max: Annotated[float, RealSet.open(0, oo)] = 1.0,
        along: str | None = 'edges',
        along_params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.k = k
        self.epsilon = epsilon
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.kappa_max = kappa_max

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pulse current into the postsynaptic neuron and the plasticity of the efficacy.

        Args:
            context:
                The namespace of a synapse, with its ends `context.source` and `context.target` and its member
                `context.edge` of the group on the edges.
        """
        super()._prepare(context)
        s = context
        pre, post, kappa = s.source, s.target, s.edge.kappa
        pre_pulse = 2 * (1 - cos(pre.theta)) ** 2 / 3
        post_pulse = 2 * (1 - cos(post.theta)) ** 2 / 3
        change = s.epsilon * (s.A_plus * pre.a * post_pulse - s.A_minus * post.b * pre_pulse)
        bounded = where(change > 0, change * (s.kappa_max - kappa), change * kappa)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=post.theta, rate=(1 + cos(post.theta)) * kappa * pre_pulse / s.k),
            DynamicLaw(target=kappa, rate=bounded / s.kappa_max),
        ]


class STDPNetworkSystem(BaseSystem):
    """Theta neurons on a random directed network with plastic synapses.

    The synapses learn by spike-timing-dependent plasticity.

    The neurons fire periodically with excitabilities spread around `eta`, and every synapse is potentiated when its
    presynaptic neuron fires shortly before its postsynaptic neuron and depressed when it fires shortly after. Spikes of
    neurons that fire at different rates fall at all delays, so the mean change of the efficacies follows the integral
    of the window, `(A_plus - A_minus) tau`: a window dominated by depression weakens the synapses and one dominated by
    potentiation strengthens them, while the spread of the efficacies grows. The system has the phases `neurons.theta`,
    the traces `neurons.a` and `neurons.b`, and the efficacies `synapses.kappa` on the edges.

    Args:
        n_neurons:
            The number of neurons.

        p:
            The probability of every directed synapse.

        eta:
            The mean excitability.

        spread:
            The half-width of the uniform spread of the excitabilities.

        epsilon:
            The learning rate.

        A_plus:
            The amplitude of potentiation.

        A_minus:
            The amplitude of depression.

        tau:
            The time of both windows of the plasticity.

        kappa:
            The initial efficacy of every synapse.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network, the excitabilities, and the initial phases.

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
        - Song, Miller, and Abbott 2000
        - Berner et al. 2023
    """

    _topics = ('plasticity', 'stdp', 'adaptive network', 'theta neurons', 'ode')

    def __init__(
        self,
        *,
        n_neurons: int = 20,
        p: float = 0.3,
        eta: float = 0.5,
        spread: float = 0.2,
        epsilon: float = 0.05,
        A_plus: float = 1.0,
        A_minus: float = 1.05,
        tau: float = 2.0,
        kappa: float = 0.5,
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
        self.n_neurons = n_neurons
        self.p = p
        self.eta = eta
        self.spread = spread
        self.epsilon = epsilon
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.tau = tau
        self.kappa = kappa

    def _build_system(self) -> System:
        """Return the system of theta neurons on a random directed network."""
        rng = check_random_state(self.random_state)
        graph = nx.gnp_random_graph(self.n_neurons, self.p, seed=int(rng.integers(2**31)), directed=True)
        space = NetworkSpace(graph)
        neurons = TracedThetaNeuronElement(
            'neurons',
            theta=rng.uniform(0, 2 * np.pi, self.n_neurons),
            space=space,
        )
        excitabilities = self.eta + rng.uniform(-self.spread, self.spread, self.n_neurons)
        synapses = SynapseElement('synapses', kappa=self.kappa, space=space, on='edges')
        plasticity = SpikeTimingPlasticityInteraction(
            'stdp',
            among='neurons',
            k=max(self.p * (self.n_neurons - 1), 1.0),
            epsilon=self.epsilon,
            A_plus=self.A_plus,
            A_minus=self.A_minus,
        )
        phases = ThetaNeuronInteraction('phases', target='neurons', eta=excitabilities)
        traces = SpikeTraceInteraction('traces', target='neurons', tau_plus=self.tau, tau_minus=self.tau)
        return System(
            self.label,
            elements=[neurons, synapses],
            interactions=[phases, traces, plasticity],
        )


SYSTEM = 'stdp_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    STDPNetworkSystem(A_minus=1.3, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(301) * 0.5, observers=[observer])
)

# %%
# Drift of the efficacies
# -----------------------
# The mean efficacy should fall when depression dominates the window, `A_minus > A_plus`, and rise when potentiation
# dominates, while the efficacies spread out.

fig, (drift, spread) = plt.subplots(1, 2, figsize=(11, 4.5))
for a_minus in (0.6, 1.0, 1.3):
    run = STDPNetworkSystem(A_minus=a_minus, random_state=0).prepare().simulate(horizon=np.arange(301) * 0.5)
    drift.plot(run.times, run.get_values('synapses.kappa').mean(axis=1), label=f'A_minus = {a_minus}')
drift.set_xlabel('time')
drift.set_ylabel('mean efficacy')
drift.set_title('The window decides the drift')
drift.legend()
final = trajectory.get_values('synapses.kappa')[-1]
spread.hist(final, bins=20)
spread.set_xlabel('efficacy at the end')
spread.set_ylabel('synapses')
spread.set_title('Efficacies of the run above')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and depression-dominated windows weaken the synapses while
# potentiation-dominated ones strengthen them.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt):
    """Return the trajectory of a system run until a time, every `dt`."""
    return system.prepare().simulate(_frames(until, dt))


check_system(STDPNetworkSystem(A_minus=1.3, random_state=0))

weakened = _run_until(STDPNetworkSystem(A_minus=1.5, random_state=0), 150, dt=0.5).get_values('synapses.kappa')
strengthened = _run_until(STDPNetworkSystem(A_minus=0.6, random_state=0), 150, dt=0.5).get_values('synapses.kappa')
assert weakened[-1].mean() < 0.45
assert strengthened[-1].mean() > 0.55
assert np.all((weakened >= 0) & (strengthened <= 1))
