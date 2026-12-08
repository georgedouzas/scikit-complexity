"""Neuroscience systems: networks of spiking neurons and of relaxation oscillators."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, oo, tanh
from sage.sets.real_set import RealSet
from scipy.ndimage import convolve

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import logistic, reduction
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ..common.excitable import SpikeResetInteraction
from ._leaky_integration import LeakyIntegrationInteraction

SILENT = -2.0
NEAREST = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
LEGION_OBJECTS = ((1, 1, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 1))
THRESHOLD = 20.0
RESET = 10.0
TRACE_TIME = 2.0


class InhibitorElement(Element):
    """Global inhibitor of a LEGION network, with its activity `z`.

    Args:
        label:
            The label of the inhibitor.

        z:
            The initial activity.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import InhibitorElement
        >>> InhibitorElement('inhibitor').z
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        z: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.z = z


class InhibitorDecayInteraction(Interaction):
    """Decay of a global inhibitor without drive, `z' = -phi z`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the inhibitor, whose value is `z`.

        phi:
            The rate of the inhibitor.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import InhibitorDecayInteraction
        >>> InhibitorDecayInteraction('decay', target='inhibitor').target
        'inhibitor'
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, phi: Annotated[float, RealSet.open(0, oo)] = 3.0) -> None:
        super().__init__(label)
        self.target = target
        self.phi = phi

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the decay of the inhibitor.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [RateLaw(context.target.z, -context.phi * context.target.z)]


class SpikingNeuronElement(Element):
    """Leaky integrate-and-fire neuron with a synaptic trace of its own spikes.

    The trace is exponential.

    The potential follows `tau v' = -v + mu` plus synaptic input, and the trace decays as `s' = -s / tau_s`. A spike
    reset sets the potential back and raises the trace by `1 / tau_s`, so every spike carries a unit area of trace.
    Units are mV and ms. The element holds the states and parameters and has no laws of its own: the leak and trace
    interactions of `DelayedLIFNetworkSystem` read its parameters.

    Args:
        label:
            The label of the neuron.

        v:
            The initial potential.

        s:
            The initial synaptic trace.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import SpikingNeuronElement
        >>> SpikingNeuronElement('neuron').v
        0.0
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


class TermanWangElement(Element):
    """Relaxation oscillators of Terman and Wang, one per site of a LEGION lattice.

    The marks `m` and the shares `share` are the stimulus of a lattice of oscillators, the data its coupling reads.
    The coupling along the bonds adds `W share m (sum_k m_k H(x_k - theta_x))` over the four nearest sites, where `H`
    is a smooth step of width `kappa`, `m` marks the stimulated sites, so only stimulated neighbours excite each other,
    and `share` divides the total weight `W` of the coupling among the stimulated neighbours of the site.

    Args:
        label:
            The label of the oscillator or the lattice field.

        x:
            The initial fast variable.

        y:
            The initial slow variable.

        m:
            1 for a stimulated site and 0 otherwise.

        share:
            The share of the total excitatory weight that each stimulated neighbour carries into the site.

        space:
            The lattice whose sites hold one oscillator each, or `None` for one oscillator.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import TermanWangElement
        >>> TermanWangElement('oscillator').share
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: float | Array = SILENT,
        y: float | Array = 0.0,
        m: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        share: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x
        self.y = y
        self.m = m
        self.share = share


class TermanWangInteraction(Interaction):
    """Dynamics of relaxation oscillators of Terman and Wang.

    The fast variable follows `x' = 3x - x³ + 2 - y + I` and the slow one `y' = epsilon (gamma (1 + tanh(x / beta)) -
    y)`. A positive input `I` makes the oscillator oscillate and a negative one makes it excitable.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillators, whose values are `x` and `y`.

        I:
            The external input of every oscillator.

        epsilon:
            The time scale of the slow variable.

        gamma:
            The height of the slow nullcline.

        beta:
            The width of the slow nullcline's step.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import TermanWangInteraction
        >>> TermanWangInteraction('oscillation', target='oscillators').target
        'oscillators'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        I: Annotated[npt.ArrayLike, PerMember('target')] = 0.2,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 0.02,
        gamma: Annotated[float, RealSet.open(0, oo)] = 6.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.I = I
        self.epsilon = epsilon
        self.gamma = gamma
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fast variable and the slow recovery of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        self.laws_ = [
            RateLaw(s.x, 3 * s.x - s.x**3 + 2 - s.y + context.I),
            RateLaw(s.y, context.epsilon * (context.gamma * (1 + tanh(s.x / context.beta)) - s.y)),
        ]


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

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import DelayedSynapseInteraction
        >>> DelayedSynapseInteraction('synapse', source='a', target='b', J=-1.0).D
        1.5
    """

    _law_classes = (RateLaw,)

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
        delayed = context.source.s(t=context.t - context.D)
        self.laws_: list[BaseLaw] = [RateLaw(context.target.v, context.J * delayed)]


class GlobalInhibitionInteraction(Interaction):
    """Inhibition of every oscillator of a lattice by a global inhibitor.

    The inhibition acts once the inhibitor exceeds its threshold.

    Every oscillator gets `-W_z H(z - theta_z)` from the inhibitor, a smooth step of width `kappa` of the oscillator.
    It is the coupling of the members of a group to a hub element, and `InhibitorDriveInteraction` drives the hub.

    Args:
        label:
            The label of the interaction.

        oscillators:
            The path of the lattice of oscillators.

        inhibitor:
            The path of the inhibitor.

        W_z:
            The strength of the inhibition.

        theta_z:
            The threshold of the inhibitor.

        kappa:
            The width of the smooth steps.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import GlobalInhibitionInteraction
        >>> GlobalInhibitionInteraction('inhibition', inhibitor='z', oscillators='grid').W_z
        1.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        oscillators: Role,
        inhibitor: Role,
        W_z: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        theta_z: float = 0.1,
        kappa: Annotated[float, RealSet.open(0, oo)] = 0.02,
    ) -> None:
        super().__init__(label)
        self.oscillators = oscillators
        self.inhibitor = inhibitor
        self.W_z = W_z
        self.theta_z = theta_z
        self.kappa = kappa

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the inhibition `-W_z H(z - theta_z)` of every oscillator.

        Args:
            context:
                The namespace of the oscillators and the inhibitor.
        """
        super()._prepare(context)
        member, hub = context.oscillators, context.inhibitor
        inhibition = -context.W_z * logistic(hub.z - context.theta_z, 0, context.kappa)
        self.laws_: list[BaseLaw] = [RateLaw(member.x, inhibition)]


class InhibitorDriveInteraction(Interaction):
    """Drive of a global inhibitor by the largest activity of the lattice oscillators.

    The activity is `m H(x - theta_x)`.

    The inhibitor gets `phi max_j m_j H(x_j - theta_x)`, with the rate `phi` of the inhibitor and a smooth step of
    width `kappa` of every oscillator, so it is driven when at least one stimulated oscillator is active. It is the
    coupling of a hub element to a group by the largest value over the group.

    Args:
        label:
            The label of the interaction.

        inhibitor:
            The path of the inhibitor.

        oscillators:
            The path of the lattice of oscillators.

        phi:
            The rate of the inhibitor.

        theta_x:
            The threshold of the active phase.

        kappa:
            The width of the smooth steps.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import InhibitorDriveInteraction
        >>> InhibitorDriveInteraction('drive', inhibitor='z', oscillators='grid').oscillators
        'grid'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        inhibitor: Role,
        oscillators: Role,
        phi: Annotated[float, RealSet.open(0, oo)] = 3.0,
        theta_x: float = -0.5,
        kappa: Annotated[float, RealSet.open(0, oo)] = 0.02,
    ) -> None:
        super().__init__(label)
        self.inhibitor = inhibitor
        self.oscillators = oscillators
        self.phi = phi
        self.theta_x = theta_x
        self.kappa = kappa

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive `phi max_j m_j H(x_j - theta_x)` of the inhibitor.

        Args:
            context:
                The namespace of the inhibitor and the oscillators.
        """
        super()._prepare(context)
        hub, other = context.inhibitor, context.oscillators
        drive = context.phi * other.m * logistic(other.x - context.theta_x, 0, context.kappa) * SR(1)
        self.laws_: list[BaseLaw] = [RateLaw(hub.z, reduction(drive, kind='max', over=other))]


class DelayedLIFNetworkSystem(BaseSystem):
    """A random network of leaky integrate-and-fire neurons with delayed spikes.

    The spikes reach their targets after a delay.

    Every neuron is driven above threshold and fires on its own with period `tau ln((mu - reset) / (mu - threshold))`.
    Each directed link exists with a probability and moves the target's potential by `J` per spike, after the delay `D`.
    Excitation speeds the firing up and inhibition slows it down. The system has the potentials `neuron_<i>.v`, the
    traces `neuron_<i>.s`, and the spikes of neuron `i` as `spike_<i>` events.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import DelayedLIFNetworkSystem
        >>> len(DelayedLIFNetworkSystem(n_neurons=5, random_state=0).prepare().system_.elements)
        5
    """

    _horizon = np.arange(201) * 0.5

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
                roles={'target': neuron.label},
                params={'tau_s': TRACE_TIME},
                laws=lambda s: [RateLaw(s.target.s, -s.target.s / s.tau_s)],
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
        return System(self.label, elements=neurons, interactions=[*leaks, *traces, *spikes, *synapses])


class LegionSystem(BaseSystem):
    """A LEGION network, a lattice of relaxation oscillators.

    The network segments a stimulus into its objects.

    Stimulated oscillators excite their stimulated neighbours, so each connected object synchronizes, and a global
    inhibitor lets only one object be active at a time, so different objects take turns. The inhibitor is driven by the
    largest activity of the oscillators, so one active oscillator drives it fully. Unstimulated sites have a negative
    input and stay silent.

    The default `epsilon = 0.1` gives a cycle of about 60 time units, so with the default stimulus the second object
    first fires near `t = 51` and the first near `t = 70`. The value 0.02 of Terman and Wang makes the slow phases five
    times longer, and then no object starts an active phase before `t = 220`. The system has the fast variables
    `oscillators.x`, the slow variables `oscillators.y`, and the inhibitor `inhibitor.z`.

    `simulate()` runs to time 150 in frames 0.5 apart by default.

    Args:
        stimulus:
            The lattice of 1 for stimulated and 0 for unstimulated sites, by rows. The default holds two objects.

        epsilon:
            The time scale of the slow variables.

        W:
            The total excitatory weight into a stimulated site, shared among its stimulated neighbours.

        I_stimulated:
            The external input of a stimulated oscillator.

        I_unstimulated:
            The external input of an unstimulated oscillator.

        W_z:
            The strength of the global inhibition.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial states.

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
        - Terman and Wang 1995
        - Wang and Terman 1995
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import LegionSystem
        >>> LegionSystem(random_state=0).prepare().system_.elements[0].space.shape
        (4, 4)
    """

    _horizon = np.arange(301) * 0.5

    _topics = ('oscillators', 'synchronization', 'segmentation', 'lattice', 'field')

    def __init__(
        self,
        *,
        stimulus: Sequence[Sequence[float]] = LEGION_OBJECTS,
        epsilon: float = 0.1,
        W: Annotated[float, RealSet.closed_open(0, oo)] = 6.0,
        W_z: float = 1.5,
        I_stimulated: float = 0.2,
        I_unstimulated: float = -0.02,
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
        self.stimulus = stimulus
        self.epsilon = epsilon
        self.W = W
        self.W_z = W_z
        self.I_stimulated = I_stimulated
        self.I_unstimulated = I_unstimulated

    @staticmethod
    def _get_excitation(s: SimpleNamespace) -> Expression:
        """Return the excitation of an oscillator by a stimulated neighbour.

        The neighbour excites it in its active phase.
        """
        active = s.other.m * logistic(s.other.x - s.theta_x, 0, s.kappa)
        excitation: Expression = s.W * s.member.share * s.member.m * active
        return excitation

    @staticmethod
    def _get_exchange(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the excitation of the two oscillators at the ends of a bond, each by the other."""
        get_excitation = LegionSystem._get_excitation
        settings = {'theta_x': s.theta_x, 'kappa': s.kappa, 'W': s.W}
        return [
            RateLaw(s.target.x, get_excitation(SimpleNamespace(member=s.target, other=s.source, **settings))),
            RateLaw(s.source.x, get_excitation(SimpleNamespace(member=s.source, other=s.target, **settings))),
        ]

    @staticmethod
    def _get_shares(stimulus: Array) -> Array:
        """Return the share of the total weight of each link into every site.

        The total weight is shared among the stimulated neighbours of the site.
        """
        neighbours = convolve(stimulus, NEAREST, mode='constant')
        return 1.0 / np.maximum(neighbours, 1.0)

    def _build_system(self) -> System:
        """Return the system of a LEGION network."""
        marks = np.asarray(self.stimulus, dtype=float)
        rng = check_random_state(self.random_state)
        oscillators = TermanWangElement(
            'oscillators',
            x=rng.uniform(-2.0, 2.0, marks.shape),
            y=rng.uniform(0.0, 6.0, marks.shape),
            m=marks,
            share=self._get_shares(marks),
            space=LatticeSpace(marks.shape, boundary={'x': ('fixed', SILENT), 'y': 'zero-flux'}),
        )
        excitation = Interaction(
            'excitation',
            roles={'nodes': 'oscillators'},
            laws=self._get_exchange,
            along='edges',
            params={'theta_x': -0.5, 'kappa': 0.02, 'W': self.W},
        )
        drive = InhibitorDriveInteraction('drive', inhibitor='inhibitor', oscillators='oscillators')
        inhibition = GlobalInhibitionInteraction(
            'inhibition',
            inhibitor='inhibitor',
            oscillators='oscillators',
            W_z=self.W_z,
        )
        return System(
            self.label,
            elements=[oscillators, InhibitorElement('inhibitor')],
            interactions=[
                TermanWangInteraction(
                    'oscillation',
                    target='oscillators',
                    I=np.where(marks > 0, self.I_stimulated, self.I_unstimulated).ravel(),
                    epsilon=self.epsilon,
                ),
                InhibitorDecayInteraction('decay', target='inhibitor'),
                excitation,
                drive,
                inhibition,
            ],
        )
