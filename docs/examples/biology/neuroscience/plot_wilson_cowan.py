"""
# Wilson-Cowan

An excitatory and an inhibitory population of neurons, each driving the other, oscillate under a moderate input: the
excitatory activity rises, recruits the inhibition, which shuts it down, and the cycle repeats as a limit cycle of
population activity.
"""

# %%
# The example builds `WilsonCowanSystem` with Wilson and Cowan's couplings and the input `P = 1.25`. The observer saves
# every second frame with the default blueprint, whose primary view is the time series of both activities.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.neuroscience import LeakyIntegrationInteraction
from shared.checks import check_system, expect_error
from shared.general.dynamics import RelaxationInteraction
from skcomplex.components.laws.utils import (
    logistic,
)
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable


class WilsonCowanElement(Element):
    """Excitatory and inhibitory populations of Wilson and Cowan.

    The populations are fractions of active cells.

    The excitatory activity follows `tau_e E' = -E + (k_e - r_e E) S_e(c1 E - c2 I + P)` and the inhibitory activity
    `tau_i I' = -I + (k_i - r_i I) S_i(c3 E - c4 I + Q)`, where `S(x) = 1 / (1 + exp(-a (x - theta))) - 1 / (1 +
    exp(a theta))` is a sigmoid shifted to vanish at zero input and `k` is its largest value. The element holds the
    states and constants and has no laws of its own: the relaxations of `WilsonCowanSystem` read its constants.

    Args:
        label:
            The label of the populations.

        E:
            The initial excitatory activity.

        I:
            The initial inhibitory activity.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        I: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.I = I


class WilsonCowanSystem(BaseSystem):
    """The Wilson-Cowan system of interacting excitatory and inhibitory populations.

    The populations are made of neurons.

    With the published couplings, a moderate excitatory input `P = 1.25` gives a limit cycle of population activity, and
    no input lets the activity decay to rest. The system has the activities `cortex.E` and `cortex.I`.

    Args:
        E:
            The initial excitatory activity.

        I:
            The initial inhibitory activity.

        P:
            The external input to the excitatory population.

        Q:
            The external input to the inhibitory population.

        c1:
            The excitatory to excitatory coupling.

        c2:
            The inhibitory to excitatory coupling.

        c3:
            The excitatory to inhibitory coupling.

        c4:
            The inhibitory to inhibitory coupling.

        tau_e:
            The time constant of the excitatory population.

        tau_i:
            The time constant of the inhibitory population.

        a_e:
            The gain of the excitatory sigmoid.

        theta_e:
            The threshold of the excitatory sigmoid.

        a_i:
            The gain of the inhibitory sigmoid.

        theta_i:
            The threshold of the inhibitory sigmoid.

        r_e:
            The refractory period of the excitatory population.

        r_i:
            The refractory period of the inhibitory population.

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
        - Wilson and Cowan 1972
        - arXiv:2112.12147
    """

    _topics = ('neural mass', 'oscillations', 'excitation-inhibition')

    def __init__(
        self,
        *,
        E: float = 0.1,
        I: float = 0.05,
        P: float = 1.25,
        Q: float = 0.0,
        c1: float = 16.0,
        c2: float = 12.0,
        c3: float = 15.0,
        c4: float = 3.0,
        tau_e: Annotated[float, RealSet.open(0, oo)] = 1.0,
        tau_i: Annotated[float, RealSet.open(0, oo)] = 1.0,
        a_e: Annotated[float, RealSet.open(0, oo)] = 1.3,
        theta_e: float = 4.0,
        a_i: Annotated[float, RealSet.open(0, oo)] = 2.0,
        theta_i: float = 3.7,
        r_e: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        r_i: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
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
        self.E = E
        self.I = I
        self.P = P
        self.Q = Q
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.c4 = c4
        self.tau_e = tau_e
        self.tau_i = tau_i
        self.a_e = a_e
        self.theta_e = theta_e
        self.a_i = a_i
        self.theta_i = theta_i
        self.r_e = r_e
        self.r_i = r_i

    @staticmethod
    def _get_response(x: Expression, gain: Expression, threshold: Expression) -> Expression:
        """Return the response `logistic(x) - logistic(0)` of a sigmoid.

        The sigmoid has a gain and a threshold, and the response is 0 at no input.
        """
        response: Expression = logistic(x, threshold, 1 / gain) - logistic(0, threshold, 1 / gain)
        return response

    @staticmethod
    def _get_saturation(gain: Expression, threshold: Expression) -> Expression:
        """Return the largest value of the response of a sigmoid of a gain and a threshold."""
        saturation: Expression = 1 - logistic(0, threshold, 1 / gain)
        return saturation

    def _get_excitation(self, s: SimpleNamespace) -> Expression:
        """Return the response of the Wilson-Cowan excitatory population to its input."""
        excitatory, inhibitory = s.get_value('cortex.E'), s.get_value('cortex.I')
        gain, threshold = s.get_value('a_e'), s.get_value('theta_e')
        drive = s.get_value('c1') * excitatory - s.get_value('c2') * inhibitory + s.get_value('P')
        excitation: Expression = (
            self._get_saturation(gain, threshold) - s.get_value('r_e') * excitatory
        ) * self._get_response(drive, gain, threshold)
        return excitation

    def _get_inhibition(self, s: SimpleNamespace) -> Expression:
        """Return the response of the Wilson-Cowan inhibitory population to its input."""
        excitatory, inhibitory = s.get_value('cortex.E'), s.get_value('cortex.I')
        gain, threshold = s.get_value('a_i'), s.get_value('theta_i')
        drive = s.get_value('c3') * excitatory - s.get_value('c4') * inhibitory + s.get_value('Q')
        inhibition: Expression = (
            self._get_saturation(gain, threshold) - s.get_value('r_i') * inhibitory
        ) * self._get_response(drive, gain, threshold)
        return inhibition

    def _build_system(self) -> System:
        """Return the Wilson-Cowan system of interacting excitatory and inhibitory populations."""
        cortex = WilsonCowanElement(
            'cortex',
            E=self.E,
            I=self.I,
        )
        relaxations = [
            LeakyIntegrationInteraction(
                'excitatory_relaxation',
                target='cortex',
                state='E',
                goal=self._get_excitation,
                time=self.tau_e,
                constants={
                    'c1': self.c1,
                    'c2': self.c2,
                    'P': self.P,
                    'a_e': self.a_e,
                    'theta_e': self.theta_e,
                    'r_e': self.r_e,
                },
            ),
            LeakyIntegrationInteraction(
                'inhibitory_relaxation',
                target='cortex',
                state='I',
                goal=self._get_inhibition,
                time=self.tau_i,
                constants={
                    'c3': self.c3,
                    'c4': self.c4,
                    'Q': self.Q,
                    'a_i': self.a_i,
                    'theta_i': self.theta_i,
                    'r_i': self.r_i,
                },
            ),
        ]
        return System(self.label, components=[cortex, *relaxations])


SYSTEM = 'wilson_cowan'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = WilsonCowanSystem(P=1.25).prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.2)

# %%
# Limit cycle against rest
# ------------------------
# With the input the trajectory should settle on a closed orbit in the `(E, I)` plane whatever its start, while
# without input the activity should decay to rest.

oscillating = trajectory
second = WilsonCowanSystem(E=0.4, I=0.3, P=1.25).prepare().simulate(horizon=np.arange(501) * 0.2)
resting = WilsonCowanSystem(E=0.4, I=0.3, P=0.0).prepare().simulate(horizon=np.arange(501) * 0.2)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(oscillating.get_values('cortex.E'), oscillating.get_values('cortex.I'), label='P = 1.25, from (0.1, 0.05)')
ax.plot(second.get_values('cortex.E'), second.get_values('cortex.I'), '--', label='P = 1.25, from (0.4, 0.3)')
ax.plot(
    resting.get_values('cortex.E'),
    resting.get_values('cortex.I'),
    ':',
    color='black',
    label='P = 0, decays to rest',
)
ax.set_xlabel('excitatory activity E')
ax.set_ylabel('inhibitory activity I')
ax.set_title('An input turns rest into a limit cycle')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the populations oscillate with input and decay to rest without,
# and the leaky integration of neuroscience is the general relaxation, following a moving goal.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


class _NodeElement(Element):
    """Node element with the value `x`."""

    def __init__(self, label, *, x=0.0):
        super().__init__(label)
        self.x = x


check_system(WilsonCowanSystem(P=1.25))

amplitudes = []
for drive in (0.0, 1.25):
    run = WilsonCowanSystem(P=drive).prepare().simulate(horizon=_frames(100, 0.2))
    amplitudes.append(np.ptp(run.get_values('cortex.E')[run.times > 50]))
assert amplitudes[0] < 1e-6
assert amplitudes[1] > 0.1

assert issubclass(LeakyIntegrationInteraction, RelaxationInteraction)

system = System(
    components=[
        _NodeElement('cell', x=0.0),
        LeakyIntegrationInteraction('relaxation', target='cell', goal=lambda s: s.get_value('time'), time=2.0),
    ],
    solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
)
run = system.prepare().simulate(horizon=_frames(3, 0.5))
expected = run.times - 2.0 * (1 - np.exp(-run.times / 2.0))
np.testing.assert_allclose(run.get_values('cell.x'), expected, rtol=1e-7, atol=1e-9)

with expect_error(ValidationError, 'goal'):
    LeakyIntegrationInteraction('relaxation', target='cell', goal='zero').prepare()
