"""
# Adaptrode

A synapse with three weights on three time scales remembers its input at three depths. While a train of pulses
arrives, the fast weight follows every pulse, the medium weight builds up, and the slow weight builds up behind it.
After the train stops, the fast weight falls back to the medium one, and the slow weight keeps rising for a while and
holds the longest memory.
"""

# %%
# The example builds `AdaptrodeSystem` with a pulse every ten steps until step 150. The observer saves every second step
# with the default blueprint, whose primary view is the time series of the three weights.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import (
    mod,
    where,
)
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class AdaptrodeSystem(DynamicalSystem):
    """An Adaptrode synapse driven by a train of input pulses that stops after a while.

    While the pulses arrive the fast weight follows each pulse, the medium weight builds up, and the slow weight builds
    up further. After the input stops the fast weight falls back quickly to the medium one, which keeps a trace of the
    activity far longer, while the slow weight retains a long-term memory. The system has the weights `synapse.w0`,
    `synapse.w1`, and `synapse.w2`.

    Args:
        alpha0:
            The learning rate of the fast weight.

        alpha1:
            The learning rate of the medium weight.

        alpha2:
            The learning rate of the slow weight.

        delta0:
            The decay rate of the fast weight.

        delta1:
            The decay rate of the medium weight.

        delta2:
            The decay rate of the slow weight.

        period:
            The number of steps between the starts of two pulses.

        stop:
            The step after which the input stays off.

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
        - Mobus 1994
        - Mobus 2022
    """

    _topics = ('synapse', 'learning', 'memory', 'discrete map')

    def __init__(
        self,
        *,
        alpha0: float = 0.25,
        alpha1: float = 0.05,
        alpha2: float = 0.01,
        delta0: float = 0.1,
        delta1: float = 0.02,
        delta2: float = 0.002,
        period: float = 10.0,
        stop: float = 150.0,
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
            element='synapse',
            time='discrete',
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
        self.alpha0 = alpha0
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.delta0 = delta0
        self.delta1 = delta1
        self.delta2 = delta2
        self.period = period
        self.stop = stop

    @staticmethod
    def _get_input(s: SimpleNamespace) -> Expression:
        """Return the input pulse train of the Adaptrode.

        The train is `amplitude` for `width` steps every `period` until `stop`.
        """
        pulse: Expression = where(
            mod(s.get_value('time'), s.get_value('period')) < s.get_value('width'),
            where(s.get_value('time') < s.get_value('stop'), s.get_value('amplitude'), 0),
            0,
        )
        return pulse

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'w0': 0.0,
            'w1': 0.0,
            'w2': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'w_max': 1.0,
            'alpha0': self.alpha0,
            'alpha1': self.alpha1,
            'alpha2': self.alpha2,
            'delta0': self.delta0,
            'delta1': self.delta1,
            'delta2': self.delta2,
            'amplitude': 1.0,
            'period': self.period,
            'width': 3.0,
            'stop': self.stop,
        }

    def _get_equations(self) -> Equations:
        """Return the next fast, medium, and slow weights, the fast one driven by the input pulses."""
        return {
            'w0': lambda s: (
                s.get_value('synapse.w0')
                + s.get_value('alpha0') * self._get_input(s) * (s.get_value('w_max') - s.get_value('synapse.w0'))
                - s.get_value('delta0') * (s.get_value('synapse.w0') - s.get_value('synapse.w1'))
            ),
            'w1': lambda s: (
                s.get_value('synapse.w1')
                + s.get_value('alpha1') * (s.get_value('synapse.w0') - s.get_value('synapse.w1'))
                - s.get_value('delta1') * (s.get_value('synapse.w1') - s.get_value('synapse.w2'))
            ),
            'w2': lambda s: s.get_value('synapse.w2')
            + s.get_value('alpha2') * (s.get_value('synapse.w1') - s.get_value('synapse.w2'))
            - s.get_value('delta2') * s.get_value('synapse.w2'),
        }


SYSTEM = 'adaptrode'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = AdaptrodeSystem(period=10.0, stop=150.0).prepare().simulate(horizon=np.arange(401), observers=[observer])

# %%
# Three memories
# --------------
# Normalizing each weight by its value when the input stops, the fast weight should drop fastest, the medium weight
# more slowly, and the slow weight should first keep growing on what the faster weights hold and then decay slowest.

stop = trajectory.times.searchsorted(150)
fig, (weights, decay) = plt.subplots(1, 2, figsize=(11, 4))
for name, label in [('w0', 'fast'), ('w1', 'medium'), ('w2', 'slow')]:
    weights.plot(trajectory.times, trajectory.get_values(f'synapse.{name}'), label=f'{label} {name}')
    decay.semilogy(
        trajectory.times[stop:] - 150,
        trajectory.get_values(f'synapse.{name}')[stop:] / trajectory.get_values(f'synapse.{name}')[stop],
        label=label,
    )
weights.axvline(150, color='grey', linestyle=':', label='input stops')
weights.set_xlabel('step')
weights.set_ylabel('weight')
weights.set_title('Learning while the pulses arrive')
weights.legend()
decay.set_xlabel('steps after the input stops')
decay.set_ylabel('weight / weight at the stop')
decay.set_title('Forgetting on three time scales')
decay.axhline(1.0, color='grey', linestyle=':')
decay.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Adaptrode weights order by time scale during the input
# while the slow weight outlasts it.

check_system(AdaptrodeSystem(period=10.0, stop=150.0))

trajectory = AdaptrodeSystem().prepare().simulate(horizon=np.arange(401.0))
w0, w1, w2 = (trajectory.get_values(f'synapse.w{index}') for index in range(3))
during = (trajectory.times > 100) & (trajectory.times < 150)
assert np.all(w0[during] > w1[during])
assert np.all(w1[during] > w2[during])
after = trajectory.times == 200
assert w0[after][0] - w1[after][0] < 0.05
assert w2[-1] > 0.5 * w2[trajectory.times == 150][0]
