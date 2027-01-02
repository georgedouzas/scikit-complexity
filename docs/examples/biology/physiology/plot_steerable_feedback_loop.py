"""
# Steerable feedback loop

A receptor and an effector hold a product at its set point by negative feedback. A steering signal, such as a toxin
acting on the temperature receptors in fever, shifts the set point while it acts, and the loop returns once it ends.
"""

# %%
# The example builds `SteerableFeedbackLoopSystem` with a steering signal from time 20 to 40, and the observer saves
# every third frame with the default blueprint, whose primary view is the time series of the product and the effector.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression
from scipy.optimize import brentq

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import pulse
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class SteerableFeedbackLoopSystem(DynamicalSystem):
    """A receptor-effector loop that holds a product at its set point.

    It holds it until a steering signal shifts it.

    The loop of the negative feedback system of Konieczny et al. (2023) settles at the set point where synthesis `v / (1
    + (x / K)^n)` balances consumption `d x`. A steering signal, such as a bacterial toxin acting on the temperature
    receptors in fever, raises the sensitivity of the receptor by the factor `1 + steering`, so the loop climbs to a
    higher set point while it acts and returns once it ends. A slow effector or a long transmission delay turns the
    regulation into sustained oscillations around the set point. The system has the product `loop.x` and the effector
    activity `loop.e`.

    Args:
        v:
            The largest rate of synthesis.

        d:
            The consumption rate of the product.

        K:
            The sensitivity of the receptor.

        n:
            The steepness of the receptor.

        T:
            The response time of the effector.

        tau:
            The transmission delay between the receptor and the effector.

        steering:
            The relative shift of the sensitivity by the steering signal.

        start:
            The time the steering signal starts.

        duration:
            The duration of the steering signal.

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
        - Wach et al. 2015
        - Konieczny et al. 2023
    """

    _topics = ('negative feedback', 'homeostasis', 'set point', 'fever', 'delay')

    def __init__(
        self,
        *,
        v: float = 2.0,
        d: float = 1.0,
        K: float = 1.0,
        n: float = 4.0,
        T: float = 1.0,
        tau: float = 0.5,
        steering: float = 0.5,
        start: float = 20.0,
        duration: float = 20.0,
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
            element='loop',
            label=label,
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
        self.d = d
        self.K = K
        self.n = n
        self.T = T
        self.tau = tau
        self.steering = steering
        self.start = start
        self.duration = duration

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'x': 0.0,
            'e': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'v': self.v,
            'd': self.d,
            'K': self.K,
            'n': self.n,
            'T': self.T,
            'tau': self.tau,
            'steering': self.steering,
        }

    def _get_equations(self) -> Equations:
        """Return the synthesis and consumption of the product and the effector response."""
        return {
            'x': lambda s: s.get_value('v') * s.get_value('loop.e') - s.get_value('d') * s.get_value('loop.x'),
            'e': lambda s: (self._get_receptor(s) - s.get_value('loop.e')) / s.get_value('T'),
        }

    def _get_sensitivity(self, s: SimpleNamespace) -> Expression:
        """Return `sensitivity` from the namespace of an equation."""
        return s.get_value('K') * (1 + s.get_value('steering') * pulse(s.get_value('time'), self.start, self.duration))

    def _get_receptor(self, s: SimpleNamespace) -> Expression:
        """Return `receptor` from the namespace of an equation."""
        return 1 / (1 + (s.get_value('loop.x', lag=s.get_value('tau')) / self._get_sensitivity(s)) ** s.get_value('n'))


SYSTEM = 'steerable_feedback_loop'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = SteerableFeedbackLoopSystem().prepare().simulate(horizon=np.arange(601) * 0.1, observers=[observer])

# %%
# Set points and delay
# --------------------
# The set point solves `v / (1 + (x / K)^n) = d x`, with `K` raised by half during the signal. A long transmission
# delay should turn the regulation into oscillations around the set point.


def set_point(sensitivity):
    return brentq(lambda x: 2.0 / (1 + (x / sensitivity) ** 4) - x, 0.0, 3.0)


delayed = SteerableFeedbackLoopSystem(tau=3.0).prepare().simulate(horizon=np.arange(601) * 0.1)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(trajectory.times, trajectory.get_values('loop.x'), label='delay 0.5')
ax.plot(delayed.times, delayed.get_values('loop.x'), alpha=0.6, label='delay 3')
ax.axhline(set_point(1.0), color='black', linestyle='--', label='set point')
ax.axhline(set_point(1.5), color='tab:red', linestyle='--', label='steered set point')
ax.axvspan(20, 40, color='gray', alpha=0.15, label='steering signal')
ax.set_xlabel('time')
ax.set_ylabel('product x')
ax.set_title('Steering shifts the set point, a long delay makes the loop oscillate')
ax.legend(fontsize=8)
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the loop holds its set point, climbs to the steered one while
# the signal acts and returns after, and a long transmission delay makes it oscillate.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(SteerableFeedbackLoopSystem())

run = SteerableFeedbackLoopSystem().prepare().simulate(horizon=_frames(60, 0.5))
product, times = run.get_values('loop.x'), run.times
assert np.all(np.abs(product[(times > 15) & (times < 20)] - 1.0) <= 1e-3)
assert np.all(np.abs(product[(times > 35) & (times < 40)] - 1.2911656) <= 1e-3)
assert np.all(np.abs(product[times > 55] - 1.0) <= 1e-3)

run = SteerableFeedbackLoopSystem(tau=3.0, steering=0.0).prepare().simulate(horizon=_frames(60, 0.5))
assert np.ptp(run.get_values('loop.x')[60:]) > 0.8
