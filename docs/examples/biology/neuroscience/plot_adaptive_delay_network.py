"""
# Adaptive delay network

Phase units are coupled through axons whose conduction delays adapt to the activity they carry, as myelination does.
Fixed delays leave the units incoherent, while delays that follow the phase differences of their units bring partial
synchrony back.
"""

# %%
# The example builds `AdaptiveDelayNetworkSystem` with five units. The observer saves a frame every 1.25 time units
# with the default blueprint, whose primary view is the time series of the phases and delays.

import math
from collections.abc import Mapping, Sequence
from itertools import permutations
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sin, tanh
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    clip,
)
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Period, Role, check_random_state


class AxonElement(Element):
    """Axon on an edge of a network, whose conduction delay myelination changes.

    Args:
        label:
            The label of the axon or of the group on the edges.

        tau:
            The initial conduction delay.
    """

    def __init__(
        self,
        label: str,
        *,
        tau: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.tau = tau


class PhaseUnitElement(Element):
    """Neural unit reduced to a phase `theta` that wraps around, with its natural frequency `omega`.

    Args:
        label:
            The label of the unit or of the group of units.

        theta:
            The initial phase.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[float, Period(2 * math.pi)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.theta = theta


class RotationInteraction(Interaction):
    """Rotation of the phase of a unit at its natural frequency, `theta' = omega`.

    Couplings to other units add to the rate of the phase.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the unit, whose value is `theta`.

        omega:
            The natural frequency of the unit.
    """

    def __init__(self, label: str, *, target: Role, omega: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rotation of the phase of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.theta'), rate=context.get_value('omega'))]


class DelayAdaptationInteraction(Interaction):
    """Phase coupling through adaptive conduction delays.

    The delays adapt to the phase differences of the units they join.

    The target unit reads the phase of the source unit along the axon as it was one conduction delay ago,
    `dtheta_i/dt += kappa sin(theta_j(t - tau_ij) - theta_i)`. The delay relaxes to its baseline and is pushed by the
    phase difference, `dtau_ij/dt = epsilon H(tau_ij) (-(tau_ij - tau0_ij) + rho sin(theta_j - theta_i))`, where the
    smooth step `H(tau) = (1 + tanh(tau / width)) / 2` keeps the delay nonnegative. The coupling reads the delay no
    shorter than `shortest`, which bounds the steps of the solver.

    Args:
        label:
            The label of the interaction.

        source:
            The path of the unit that sends the signal.

        target:
            The path of the unit that receives the signal.

        axon:
            The path of the axon that conducts it.

        kappa:
            The coupling strength of an edge.

        epsilon:
            The adaptation rate of the delays.

        rho:
            The strength of the push of the phase difference on the delay.

        tau0:
            The baseline delay that the delay relaxes to.

        width:
            The width of the smooth step.

        shortest:
            The shortest delay the coupling reads.
    """

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        axon: Role,
        kappa: float = 0.1,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        rho: float = 1.0,
        tau0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        width: Annotated[float, RealSet.open(0, oo)] = 0.05,
        shortest: float = 0.1,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.axon = axon
        self.kappa = kappa
        self.epsilon = epsilon
        self.rho = rho
        self.tau0 = tau0
        self.width = width
        self.shortest = shortest

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the delayed coupling of the target and the adaptation of the delay.

        Args:
            context:
                The namespace of the units and the axon.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        source, target, tau = (
            s.get_value(f'{self.source}.theta'),
            s.get_value(f'{self.target}.theta'),
            s.get_value(f'{self.axon}.tau'),
        )
        step = (1 + tanh(tau / s.get_value('width'))) / 2
        self.laws_ = [
            DynamicLaw(
                target=target.diff(t),
                rate=s.get_value('kappa') * sin(source(t=t - clip(tau, low=self.shortest)) - target),
            ),
            DynamicLaw(
                target=tau.diff(t),
                rate=s.get_value('epsilon')
                * step
                * (-(tau - s.get_value('tau0')) + s.get_value('rho') * sin(source - target)),
            ),
        ]


class AdaptiveDelayNetworkSystem(BaseSystem):
    """Phase units coupled all to all through adaptive conduction delays.

    The delays adapt to the activity of the units, as myelination.

    Unit `i` follows `dtheta_i/dt = omega_i + (kappa / N) sum_j sin(theta_j(t - tau_ij) - theta_i)`, and every delay
    `dtau_ij/dt = epsilon H(tau_ij) (-(tau_ij - tau0) + rho sin(theta_j - theta_i))` relaxes to its baseline `tau0` and
    is pushed by the phase difference of its units. With the defaults, fixed delays of 3 leave the units incoherent, and
    the adaptation of the delays restores a partial synchrony. The system has the phases `unit_<i>.theta` of the units
    and the delays `axon_<i>_<j>.tau` of the axons from unit `i` to unit `j`.

    Args:
        n_units:
            The number of units.

        omega:
            The mean natural frequency.

        spread:
            The standard deviation of the natural frequencies.

        kappa:
            The coupling strength, divided by the number of units.

        epsilon:
            The adaptation rate of the delays.

        rho:
            The strength of the push of the phase difference on the delays.

        tau0:
            The baseline delay of every edge.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the frequencies and the initial phases.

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
        - Park and Lefebvre 2020
        - Berner et al. 2023
    """

    _topics = ('adaptive delays', 'myelination', 'phase oscillators', 'adaptive network', 'dde')

    def __init__(
        self,
        *,
        n_units: int = 5,
        omega: float = 1.0,
        spread: float = 0.1,
        kappa: float = 1.0,
        epsilon: float = 0.1,
        rho: float = 1.0,
        tau0: float = 3.0,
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
        self.n_units = n_units
        self.omega = omega
        self.spread = spread
        self.kappa = kappa
        self.epsilon = epsilon
        self.rho = rho
        self.tau0 = tau0

    def _build_system(self) -> System:
        """Return the system of phase units coupled all to all through adaptive delays."""
        rng = check_random_state(self.random_state)
        phases, frequencies = rng.uniform(0, 2 * np.pi, self.n_units), rng.normal(self.omega, self.spread, self.n_units)
        units = [PhaseUnitElement(f'unit_{index}', theta=float(phases[index])) for index in range(self.n_units)]
        pairs = list(permutations(range(self.n_units), 2))
        axons = [AxonElement(f'axon_{source}_{target}', tau=self.tau0) for source, target in pairs]
        adaptations = [
            DelayAdaptationInteraction(
                f'myelination_{source}_{target}',
                source=f'unit_{source}',
                target=f'unit_{target}',
                axon=f'axon_{source}_{target}',
                kappa=self.kappa / self.n_units,
                epsilon=self.epsilon,
                rho=self.rho,
                tau0=self.tau0,
            )
            for source, target in pairs
        ]
        rotations = [
            RotationInteraction(f'rotation_{index}', target=f'unit_{index}', omega=float(frequencies[index]))
            for index in range(self.n_units)
        ]
        return System(self.label, components=[*units, *axons, *rotations, *adaptations])


SYSTEM = 'adaptive_delay_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    AdaptiveDelayNetworkSystem(random_state=0).prepare().simulate(horizon=np.arange(241) * 1.25, observers=[observer])
)

# %%
# Synchrony with fixed and adaptive delays
# ----------------------------------------
# The order parameter `R = |mean exp(i theta)|` should stay low with fixed delays, `epsilon = 0`, and rise when the
# delays adapt.


def order(trajectory):
    phases = np.array([trajectory.get_values(f'unit_{index}.theta') for index in range(5)]).T
    return np.abs(np.exp(1j * phases).mean(axis=1))


fixed = AdaptiveDelayNetworkSystem(epsilon=0.0, random_state=0).prepare().simulate(horizon=np.arange(241) * 1.25)
fig, (coherence, delays) = plt.subplots(1, 2, figsize=(11, 4.5))
coherence.plot(fixed.times, order(fixed), label='fixed delays')
coherence.plot(trajectory.times, order(trajectory), label='adaptive delays')
coherence.set_xlabel('time')
coherence.set_ylabel('order parameter R')
coherence.set_title('Adaptive delays restore synchrony')
coherence.legend()
for source in range(5):
    for target in range(5):
        if source != target:
            delays.plot(
                trajectory.times,
                trajectory.get_values(f'axon_{source}_{target}.tau'),
                lw=0.8,
            )
delays.set_xlabel('time')
delays.set_ylabel('conduction delay')
delays.set_title('Delays of the twenty axons')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and adaptive delays synchronize units that fixed delays leave
# incoherent.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt):
    """Return the trajectory of a system run until a time, every `dt`."""
    return system.prepare().simulate(_frames(until, dt))


def _coherence(epsilon):
    """Return the mean coherence of the five units over the last 200 frames of a run."""
    trajectory = _run_until(AdaptiveDelayNetworkSystem(epsilon=epsilon, random_state=0), 300, dt=0.5)
    phases = np.array([trajectory.get_values(f'unit_{index}.theta') for index in range(5)]).T
    return float(np.abs(np.exp(1j * phases).mean(axis=1))[-200:].mean())


check_system(AdaptiveDelayNetworkSystem(random_state=0))

assert _coherence(0.1) > _coherence(0.0) + 0.2
