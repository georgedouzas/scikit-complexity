"""
# Delayed LIF network

Ten leaky integrate-and-fire neurons, each driven above threshold, fire on their own at a regular rate. Their spikes
reach the neurons they connect to after a delay and kick their potential up, so each neuron fires a little faster
than it would alone.
"""

# %%
# The example builds `DelayedLIFNetworkSystem` with excitatory links of 0.5 mV, a delay of 1.5 ms, and a drive of 25 mV.
# The observer saves every frame with the default blueprint, whose primary view is the time series of the potentials.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.excitable import SpikeResetInteraction
from shared.biology.neuroscience import LeakyIntegrationInteraction
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

THRESHOLD = 20.0


RESET = 10.0


TRACE_TIME = 2.0


class SpikingNeuronElement(Element):
    """Leaky integrate-and-fire neuron with a synaptic trace of its own spikes.

    The trace is exponential.

    The potential follows `tau v' = -v + mu` plus synaptic input, and the trace decays as `s' = -s / tau_s`. A spike
    reset sets the potential back and raises the trace by `1 / tau_s`, so every spike carries a unit area of trace.
    Units are mV and ms. The element holds the states and constants and has no laws of its own: the leak and trace
    interactions of `DelayedLIFNetworkSystem` read its constants.

    Args:
        label:
            The label of the neuron.

        v:
            The initial potential.

        s:
            The initial synaptic trace.
    """

    def __init__(
        self,
        label: str,
        *,
        v: float = 0.0,
        s: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.v = v
        self.s = s


class DelayedSynapseInteraction(Interaction):
    """Synapse that adds the delayed presynaptic trace to the postsynaptic potential.

    The trace is the one from a transmission delay ago.

    The target gains `J s_source(t - D)`, so every presynaptic spike moves the postsynaptic potential by `J` in
    total, spread over the decay time of the trace and arriving after the delay `D`.

    Args:
        label:
            The label of the interaction.

        source:
            The path of the presynaptic neuron.

        target:
            The path of the postsynaptic neuron.

        J:
            The efficacy in mV, positive for excitation and negative for inhibition.

        D:
            The transmission delay in ms.
    """

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        J: float = 0.5,
        D: Annotated[float, RealSet.open(0, oo)] = 1.5,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.J = J
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the delayed synaptic input `J s_source(t - D)` of the postsynaptic potential.

        Args:
            context:
                The namespace of the source and the target.
        """
        super()._prepare(context)
        delayed = context.get_value(f'{self.source}.s')(t=context.get_value('time') - context.get_value('D'))
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(f'{self.target}.v'), rate=context.get_value('J') * delayed),
        ]


class DelayedLIFNetworkSystem(BaseSystem):
    """A random network of leaky integrate-and-fire neurons with delayed spikes.

    The spikes reach their targets after a delay.

    Every neuron is driven above threshold and fires on its own with period `tau ln((mu - reset) / (mu - threshold))`.
    Each directed link exists with a probability and moves the target's potential by `J` per spike, after the delay `D`.
    Excitation speeds the firing up and inhibition slows it down. The system has the potentials `neuron_<i>.v`, the
    traces `neuron_<i>.s`, and the spikes of neuron `i` as `spike_<i>` events.

    Args:
        n_neurons:
            The number of neurons.

        probability:
            The probability of each directed link.

        J:
            The efficacy of every link in mV.

        D:
            The transmission delay in ms.

        mu:
            The constant drive in mV.

        tau:
            The membrane time constant.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the links and the initial potentials.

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
        - Brunel and Hakim 1999
        - arXiv:2112.12147
    """

    _topics = ('neuron', 'spiking', 'network', 'delay', 'events')

    def __init__(
        self,
        *,
        n_neurons: int = 10,
        probability: float = 0.3,
        J: float = 0.5,
        D: float = 1.5,
        mu: float = 25.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 20.0,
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
        self.probability = probability
        self.J = J
        self.D = D
        self.mu = mu
        self.tau = tau

    @staticmethod
    def _get_random_connections(n_neurons: int, probability: float, rng: np.random.Generator) -> list[tuple[int, int]]:
        """Return the directed links of a random network without self-links."""
        return list(nx.gnp_random_graph(n_neurons, probability, seed=rng, directed=True).edges)

    def _build_system(self) -> System:
        """Return the system of a random network of leaky integrate-and-fire neurons."""
        rng = check_random_state(self.random_state)
        potentials = rng.uniform(10.0, 20.0, self.n_neurons)
        neurons = [
            SpikingNeuronElement(f'neuron_{index}', v=float(potentials[index])) for index in range(self.n_neurons)
        ]
        leaks = [
            LeakyIntegrationInteraction(
                f'leak_{index}',
                target=neuron.label,
                state='v',
                goal=self.mu,
                time=self.tau,
            )
            for index, neuron in enumerate(neurons)
        ]
        traces = [
            Interaction(
                f'trace_decay_{index}',
                constants={'tau_s': TRACE_TIME},
                laws=lambda s, label=neuron.label: [
                    DynamicLaw(
                        target=s.get_value(f'{label}.s'),
                        rate=-s.get_value(f'{label}.s') / s.get_value('tau_s'),
                    ),
                ],
            )
            for index, neuron in enumerate(neurons)
        ]
        spikes = [
            SpikeResetInteraction(
                f'spike_{index}',
                target=neuron.label,
                threshold=THRESHOLD,
                after=RESET,
                kicked='s',
                kick=1 / TRACE_TIME,
            )
            for index, neuron in enumerate(neurons)
        ]
        synapses = [
            DelayedSynapseInteraction(
                f'synapse_{source}_{target}',
                source=f'neuron_{source}',
                target=f'neuron_{target}',
                J=self.J,
                D=self.D,
            )
            for source, target in self._get_random_connections(self.n_neurons, self.probability, rng)
        ]
        return System(self.label, components=[*neurons, *leaks, *traces, *spikes, *synapses])


SYSTEM = 'delayed_lif_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    DelayedLIFNetworkSystem(n_neurons=10, J=0.5, D=1.5, mu=25.0, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# Excitation speeds the firing up
# -------------------------------
# A spike event resets the potential of the neuron that fired, which identifies it. Alone, every neuron should fire
# with the period `tau ln((mu - reset) / (mu - threshold))`, and coupled by excitatory links its rate should be at
# least as high, more so for neurons with more inputs.


def spikes_of(trajectory):
    """Return the time and the neuron of every spike."""
    times, neurons = [], []
    for event in trajectory.events:
        if event.label.startswith('spike'):
            potentials_before, potentials_after = event.before[::2], event.after[::2]
            for neuron in np.nonzero(potentials_after < potentials_before - 1)[0]:
                times.append(event.time)
                neurons.append(neuron)
    return np.array(times), np.array(neurons)


coupled = spikes_of(trajectory)
alone = spikes_of(DelayedLIFNetworkSystem(J=0.0, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.5))
fig, (raster, rates) = plt.subplots(1, 2, figsize=(11, 4))
raster.plot(*coupled, '|', color='black', markersize=10)
raster.set_xlabel('time (ms)')
raster.set_ylabel('neuron')
raster.set_title('Spikes of the coupled network')
counts_alone = np.bincount(alone[1], minlength=10)
counts_coupled = np.bincount(coupled[1], minlength=10)
rates.bar(np.arange(10) - 0.2, counts_alone * 10, width=0.4, label='J = 0')
rates.bar(np.arange(10) + 0.2, counts_coupled * 10, width=0.4, label='J = 0.5 mV')
rates.set_xlabel('neuron')
rates.set_ylabel('firing rate (Hz)')
rates.set_title(f'Mean rate {counts_alone.mean() * 10:.0f} Hz alone, {counts_coupled.mean() * 10:.0f} Hz coupled')
rates.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, uncoupled neurons fire at the leaky integrate-and-fire period,
# and inhibition slows them.

check_system(DelayedLIFNetworkSystem(n_neurons=10, J=0.5, D=1.5, mu=25.0, random_state=0))

period = 20.0 * math.log((25.0 - 10.0) / (25.0 - 20.0))
counts = []
for J in (0.0, -2.0):
    run = (
        DelayedLIFNetworkSystem(n_neurons=5, J=J, probability=0.5, random_state=0)
        .prepare()
        .system_.simulate(horizon=np.arange(61.0))
    )
    counts.append(len(run.events))
    if J == 0.0:
        index = list(run.problem.states.names).index('neuron_0.v')
        times = [event.time for event in run.events if event.before[index] != event.after[index]]
        np.testing.assert_allclose(np.diff(times), period, rtol=1e-3)
assert counts[1] < counts[0]
