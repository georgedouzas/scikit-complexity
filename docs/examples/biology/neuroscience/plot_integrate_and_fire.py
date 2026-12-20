"""
# Leaky integrate-and-fire neuron

A constant current charges the membrane of the leaky integrate-and-fire neuron along an exponential curve. Each time
the potential reaches the threshold the neuron spikes and resets, which gives a sawtooth of regular spikes.
"""

# %%
# The example builds `IntegrateAndFireSystem` with an input that drives `R I = 20 mV`, above the 15 mV between rest and
# threshold, and runs it for 100 ms. The observer saves every fourth frame with the default blueprint, whose primary
# view is the time series of the potential.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.excitable import SpikeResetInteraction
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class LeakyIntegrateAndFireElement(Element):
    """Leaky integrate-and-fire neuron with the potential `v`.

    Args:
        label:
            The label of the neuron.

        v:
            The initial potential.
    """

    def __init__(self, label: str, *, v: float = -65.0) -> None:
        super().__init__(label)
        self.v = v


class LeakyIntegrateAndFireInteraction(Interaction):
    """Leak of the potential of a neuron towards `rest + resistance I` over the time `tau`.

    The potential follows `tau v' = -(v - rest) + resistance I`. A spike reset fires the neuron. Units are mV, ms, MΩ,
    and nA.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the neuron, with the potential `v`.

        rest:
            The resting potential.

        resistance:
            The membrane resistance.

        tau:
            The membrane time constant.

        I:
            The input current.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        rest: float = -65.0,
        resistance: Annotated[float, RealSet.open(0, oo)] = 10.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 10.0,
        I: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.rest = rest
        self.resistance = resistance
        self.tau = tau
        self.I = I

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the leaky integration of the input current.

        Args:
            context:
                The namespace of the neuron, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        v = s.target.v
        self.laws_ = [RateLaw(v, (-(v - s.rest) + s.resistance * s.I) / s.tau)]


class IntegrateAndFireSystem(BaseSystem):
    """The leaky integrate-and-fire neuron, `tau v' = -(v - rest) + R I`.

    It spikes and resets at a threshold.

    With `R I` above `threshold - rest` it fires periodically with period `tau ln(R I / (R I - threshold + rest))` when
    `reset = rest`. The system has the membrane potential `neuron.v` and its spikes recorded as `spike` events.

    Args:
        v:
            The initial membrane potential in mV.

        rest:
            The resting potential in mV.

        threshold:
            The potential at which the neuron spikes in mV.

        reset:
            The potential after a spike in mV.

        resistance:
            The membrane resistance in MΩ.

        tau:
            The membrane time constant in ms.

        I:
            The input current in nA.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Lapicque 1907
        - Gerstner et al. 2014
    """

    _topics = ('neuron', 'spiking', 'events')

    def __init__(
        self,
        *,
        v: float = -65.0,
        rest: float = -65.0,
        threshold: float = -50.0,
        reset: float = -65.0,
        resistance: float = 10.0,
        tau: float = 10.0,
        I: float = 2.0,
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
        self.v = v
        self.rest = rest
        self.threshold = threshold
        self.reset = reset
        self.resistance = resistance
        self.tau = tau
        self.I = I

    def _build_system(self) -> System:
        """Return the system of the leaky integrate-and-fire neuron."""
        neuron = LeakyIntegrateAndFireElement('neuron', v=self.v)
        membrane = LeakyIntegrateAndFireInteraction(
            'membrane',
            target='neuron',
            rest=self.rest,
            resistance=self.resistance,
            tau=self.tau,
            I=self.I,
        )
        spike = SpikeResetInteraction('spike', target='neuron', threshold=self.threshold, after=self.reset)
        return System(self.label, elements=[neuron], interactions=[membrane, spike])


SYSTEM = 'integrate_and_fire'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = IntegrateAndFireSystem(I=2.0).prepare().simulate(horizon=np.arange(1001) * 0.1, observers=[observer])

# %%
# The firing-rate curve
# ---------------------
# When `reset = rest` the neuron fires with period `tau ln(R I / (R I - threshold + rest))` above the rheobase
# current `(threshold - rest) / R = 1.5 nA` and not at all below it. Rerunning the neuron at several currents, the
# simulated rates should fall on that curve.

currents = np.linspace(1.0, 5.0, 17)
rates = []
for current in currents:
    events = IntegrateAndFireSystem(I=current).prepare().simulate(horizon=np.arange(2001) * 0.1).events
    rates.append(1000 * sum(event.label == 'spike' for event in events) / 200)
grid = np.linspace(1.51, 5.0, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(currents, rates, 'o', label='simulated')
ax.plot(grid, 1000 / (10 * np.log(10 * grid / (10 * grid - 15))), '--', color='black', label='closed form')
ax.axvline(1.5, color='grey', linestyle=':', label='rheobase')
ax.set_xlabel('input current (nA)')
ax.set_ylabel('firing rate (Hz)')
ax.set_title('Firing rate against input current')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the neuron spikes with the analytic period at tight solver
# tolerances.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(IntegrateAndFireSystem(I=2.0))

solver = ScipyODESolver(rtol=1e-9, atol=1e-11)
trajectory = IntegrateAndFireSystem().set_params(solver=solver).prepare().simulate(horizon=_frames(100, 0.1))
intervals = np.diff([0.0] + [event.time for event in trajectory.events])
assert np.allclose(intervals, 10 * math.log(20 / 5), rtol=0, atol=1e-5)
