"""
# Theta neurons

Fifty theta neurons that are each below their firing threshold stay quiet on their own. Coupled strongly enough by
excitatory pulses, they kick each other over threshold and the whole network fires together in collective bursts.
"""

# %%
# The example builds `ThetaNeuronsSystem` with excitabilities centred below threshold, `eta = -0.2`, and the coupling
# `kappa = 1.5`. The recorded run keeps four neurons for ten time units, so that their phases read in the time series
# view of the default blueprint. The analysis below uses fifty.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos
from scipy import stats
from scipy.integrate import solve_ivp

from shared.biology.excitable import ThetaNeuronElement, ThetaNeuronInteraction
from shared.checks import check_system
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.laws.utils import (
    reduction,
)
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class PulseCouplingInteraction(Interaction):
    """Global coupling of theta neurons through the mean of their pulses.

    Every neuron emits smooth pulses.

    Every neuron receives the current `(1 + cos theta) kappa I`, where `I = mean_j a_n (1 - cos theta_j)^n` is the mean
    pulse of all neurons at the current state. The pulse peaks when a neuron fires, and `a_n` gives it a unit mean over
    the phase. With `kappa > 0` the coupling is excitatory.

    Args:
        label:
            The label of the interaction.

        neurons:
            The path of the group of theta neurons.

        kappa:
            The coupling strength.

        n:
            The sharpness of the pulses, a positive integer.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        neurons: Role,
        kappa: float = 1.0,
        n: int = 2,
    ) -> None:
        super().__init__(label)
        self.neurons = neurons
        self.kappa = kappa
        self.n = n

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the current of the mean pulse into every neuron.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        s = context
        theta = s.neurons.theta
        normalization = 2**self.n * math.factorial(self.n) ** 2 / math.factorial(2 * self.n)
        pulses = reduction(normalization * (1 - cos(theta)) ** self.n, kind='mean')
        self.laws_: list[BaseLaw] = [RateLaw(theta, (1 + cos(theta)) * s.kappa * pulses)]


class ThetaNeuronsSystem(BaseSystem):
    """A network of theta neurons coupled all to all.

    Theta neurons are equivalently quadratic integrate-and-fire neurons.

    Neuron `i` follows `theta_i' = (1 - cos theta_i) + (1 + cos theta_i)(eta_i + kappa I)`, where `I` is the mean pulse
    `a_n (1 - cos theta_j)^n` of all neurons at the current state. The excitabilities are evenly spaced quantiles of a
    Lorentzian distribution of center `eta` and half-width `delta`, the distribution for which Ott and Antonsen's ansatz
    reduces the network exactly to one complex equation. Strong excitatory coupling switches the network from a quiet
    state to collective firing. The system has the phases `neurons.theta` as its only state.

    Args:
        n_neurons:
            The number of neurons.

        eta:
            The center of the excitabilities.

        delta:
            The half-width of the excitabilities.

        kappa:
            The coupling strength.

        n:
            The sharpness of the pulses, a positive integer.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial phases.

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
        - Ermentrout and Kopell 1986
        - Luke, Barreto, and So 2013
        - arXiv:1902.05307
    """

    _topics = ('neuron', 'phase oscillators', 'mean field', 'network')

    def __init__(
        self,
        *,
        n_neurons: int = 50,
        eta: float = -0.2,
        delta: float = 0.1,
        kappa: float = 1.5,
        n: int = 2,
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
        self.eta = eta
        self.delta = delta
        self.kappa = kappa
        self.n = n

    @staticmethod
    def _get_lorentzian_quantiles(center: float, width: float, size: int) -> list[float]:
        """Return evenly spaced quantiles of a Lorentzian distribution."""
        levels = (np.arange(size) + 0.5) / size
        return [float(value) for value in center + width * stats.cauchy.ppf(levels)]

    def _build_system(self) -> System:
        """Return the system of a network of theta neurons."""
        phases = check_random_state(self.random_state).uniform(0.0, 2 * math.pi, self.n_neurons)
        neurons = ThetaNeuronElement(
            'neurons',
            theta=phases,
            n_members=self.n_neurons,
        )
        excitabilities = np.asarray(self._get_lorentzian_quantiles(self.eta, self.delta, self.n_neurons))
        return System(
            self.label,
            elements=[neurons],
            interactions=[
                ThetaNeuronInteraction('phases', target='neurons', eta=excitabilities),
                PulseCouplingInteraction('coupling', neurons='neurons', kappa=self.kappa, n=self.n),
            ],
        )


SYSTEM = 'theta_neurons'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    ThetaNeuronsSystem(n_neurons=4, kappa=1.5, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(101) * 0.1)
)

# %%
# Coupling switches on collective firing
# --------------------------------------
# A neuron fires when its phase crosses `π`. Marking every crossing, the uncoupled network should stay almost silent,
# with only the few neurons of the Lorentzian tail above threshold firing, while the coupled network should fire many
# times more often, in volleys shared by many neurons.


def spikes_of(trajectory):
    """Return the step and the neuron of every crossing of π."""
    wrapped = np.mod(trajectory.get_values('neurons.theta'), 2 * np.pi)
    steps, neurons = np.nonzero((wrapped[:-1] < np.pi) & (wrapped[1:] >= np.pi))
    return trajectory.times[steps + 1], neurons


coupled = ThetaNeuronsSystem(n_neurons=50, kappa=1.5, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.1)
uncoupled = ThetaNeuronsSystem(n_neurons=50, kappa=0.0, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, trajectory, label in zip(axes, [uncoupled, coupled], ['kappa = 0', 'kappa = 1.5'], strict=True):
    times, neurons = spikes_of(trajectory)
    ax.plot(times, neurons, '|', color='black')
    ax.set_xlabel('time')
    ax.set_title(f'{label}: {times.size} spikes')
axes[0].set_ylabel('neuron')
fig.suptitle('Coupling turns a quiet network into collective firing')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, an uncoupled neuron fires with period `pi / sqrt(eta)`, and 2000
# neurons follow the Ott-Antonsen reduction after the transient.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _ott_antonsen(z0, times, *, eta=-0.2, delta=0.1, kappa=1.5, n=2):
    """Return the order parameter of the Ott-Antonsen reduction of Luke, Barreto, and So for theta neurons."""
    normalization = 2**n * math.factorial(n) ** 2 / math.factorial(2 * n)
    grid = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    coefficients = np.fft.fft((1 - np.cos(grid)) ** n).real / grid.size

    def pulses(z):
        return normalization * (coefficients[0] + sum(coefficients[k] * 2 * (z**k).real for k in range(1, n + 1)))

    def rates(t, y):
        z = y[0] + 1j * y[1]
        rate = -1j * (z - 1) ** 2 / 2 + (z + 1) ** 2 / 2 * (-delta + 1j * eta + 1j * kappa * pulses(z))
        return [rate.real, rate.imag]

    solution = solve_ivp(rates, (times[0], times[-1]), [z0.real, z0.imag], t_eval=times, rtol=1e-9, atol=1e-11)
    return solution.y[0] + 1j * solution.y[1]


check_system(ThetaNeuronsSystem(n_neurons=4, kappa=1.5, random_state=0))

system = ThetaNeuronsSystem(n_neurons=1, eta=1.0, delta=0.0, kappa=0.0, random_state=0).prepare().system_
phase = np.unwrap(system.prepare().simulate(horizon=_frames(20, 0.05)).get_values('neurons.theta')[:, 0])
turns = (phase[-1] - phase[0]) / (2 * math.pi)
assert abs(20 / turns - math.pi) < 0.05

system = ThetaNeuronsSystem(n_neurons=2000, random_state=0).prepare().system_
run = system.set_params(solver=RungeKuttaSolver(dt=0.02)).prepare().simulate(horizon=np.arange(41.0))
assert run.problem.states.names == ['neurons.theta']
order = np.exp(1j * run.get_values('neurons.theta')).mean(axis=1)
reduced = _ott_antonsen(order[0], run.times)
assert np.abs(order - reduced)[run.times >= 20].max() < 0.05
