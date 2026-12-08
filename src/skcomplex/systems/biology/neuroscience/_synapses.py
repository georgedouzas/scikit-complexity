"""Neuroscience systems: adaptive synapses with memory on several time scales."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression

from ....core.components.laws.utils import mod, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations


class AdaptrodeSystem(DynamicalSystem):
    """An Adaptrode synapse driven by a train of input pulses that stops after a while.

    While the pulses arrive the fast weight follows each pulse, the medium weight builds up, and the slow weight builds
    up further. After the input stops the fast weight falls back quickly to the medium one, which keeps a trace of the
    activity far longer, while the slow weight retains a long-term memory. The system has the weights `synapse.w0`,
    `synapse.w1`, and `synapse.w2`.

    `simulate()` runs to time 400 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import AdaptrodeSystem
        >>> AdaptrodeSystem(stop=50.0).prepare().system_.get_params()['equations__stop']
        50.0
    """

    _horizon = np.arange(401.0)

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
            mod(s.t, s.period) < s.width,
            where(s.t < s.stop, s.amplitude, 0),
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

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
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
                s.target.w0
                + s.alpha0 * self._get_input(s) * (s.w_max - s.target.w0)
                - s.delta0 * (s.target.w0 - s.target.w1)
            ),
            'w1': lambda s: (
                s.target.w1 + s.alpha1 * (s.target.w0 - s.target.w1) - s.delta1 * (s.target.w1 - s.target.w2)
            ),
            'w2': lambda s: s.target.w2 + s.alpha2 * (s.target.w1 - s.target.w2) - s.delta2 * s.target.w2,
        }
