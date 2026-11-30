"""Integrate Caputo fractional differential equations on a fixed grid."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping
from typing import ClassVar

import numpy as np
from scipy.special import gamma

from ..._tags import SolverTags, Tags
from ...errors import SolverError, ValidationError
from ...types import Array
from ..problems import Problem
from ._rows import INITIAL_ROWS, _Rows
from ._solver import Solver

GRID_TOLERANCE = 1e-9
CHANGE_TOLERANCE = 1e-12
SLOWEST_MODE = 1e-7
FASTEST_MODE = 60.0
MODE_SPACING = 0.35


class FractionalSolver(Solver):
    """A solver of Caputo fractional differential equations on a fixed grid.

    A state of order `alpha` follows `D^alpha x = f(t, x)`, whose rate remembers the whole past of the state, such as
    the slow relaxation of a polymer from 1 to 0.43 in one time unit, and a state of order 1 follows `dx/dt = f(t, x)`.
    The scheme is the `method`:

    - `'abm'`, the default, is the Adams-Bashforth-Moulton method of Diethelm, Ford, and Freed. It solves
      `x(t) = x_0 + (1 / Gamma(alpha)) int_0^t (t - s)^(alpha - 1) f(s, x(s)) ds`, the same equation written as an
      integral over the past, with a rectangle rule that predicts the next state and a trapezoidal rule that corrects
      it, so it is of order `1 + alpha`. States of order 1 take Heun steps.
    - `'l1'` draws the state as straight lines between grid points inside the fractional integral, so a step sets
      `Gamma(2 - alpha) dt^alpha f(t_(k-1), x_(k-1)) = sum_(j=0)^(k-1) b_j (x_(k-j) - x_(k-j-1))` with the weights
      `b_j = (j + 1)^(1 - alpha) - j^(1 - alpha)`. It is of order 1 and suits orders below 1 with a smooth solution.
    - `'grunwald-letnikov'` sets `dt^alpha f(t_(k-1), x_(k-1)) = sum_(j=0)^k w_j (x_(k-j) - x_0)` with the weights
      `w_j = (-1)^j binomial(alpha, j)`, so it is of order 1.

    The explicit schemes `'l1'` and `'grunwald-letnikov'` take explicit Euler steps for states of order 1 and accept
    the setting `memory` in `method_params`, the length of time over which the history enters with its exact weights,
    or `None`, the default, for the whole run. The history older than the window enters through exponential modes
    fitted to the weights, so a step costs the same however long the run. The solver keeps the history of the run on
    the grid `t0 + k dt` from the start of the run. A change of a fractional state between frames starts a new history
    from the changed state, and a change of a state of order 1 goes on. It solves materials with memory, anomalous
    diffusion, and epidemics with memory.

    Read more in the user guide, under Solvers.

    Args:
        method:
            The scheme, `'abm'`, `'l1'`, or `'grunwald-letnikov'`.

        dt:
            The fixed step. Frames must fall on multiples of it.

        method_params:
            The settings of the method, or `None` for the defaults. `'l1'` and `'grunwald-letnikov'` take `memory`.

    Attributes:
        orders_:
            The order of every state component.

    See Also:
        FractionalEulerMaruyamaSolver: Steps noise with long memory.

    Examples:
        >>> from skcomplex.core.engine.solvers import FractionalSolver
        >>> from skcomplex.systems.mathematics.fractional_dynamics import FractionalRelaxationSystem
        >>> for method in ('abm', 'l1', 'grunwald-letnikov'):
        ...     system = FractionalRelaxationSystem(order=0.5, solver=FractionalSolver(method, dt=0.001)).prepare()
        ...     print(system.simulate(until=1, dt=1).get_values('relaxation.x').round(2).tolist())
        [1.0, 0.43]
        [1.0, 0.43]
        [1.0, 0.43]
    """

    _methods: ClassVar[Mapping[str, Mapping[str, object]]] = {
        'abm': {},
        'l1': {'memory': None},
        'grunwald-letnikov': {'memory': None},
    }

    def __init__(
        self,
        method: str = 'abm',
        dt: float = 0.01,
        method_params: Mapping[str, object] | None = None,
    ) -> None:
        self.method = method
        self.dt = dt
        self.method_params = method_params

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'fractional differential equations',
                other_forms=frozenset({'ordinary differential equations'}),
                time=frozenset({'continuous'}),
                law_forms=frozenset({'boundary', 'constraint', 'rate'}),
                orders=frozenset({'fractional', 'integer'}),
            ),
        )

    def _check(self) -> None:
        """Raise an error for an unknown method, a step that is not positive, or a memory that is not positive.

        Raises:
            ValidationError:
                The method or a key of `method_params` is unknown, the step dt is not positive, or the memory is
                neither positive nor `None`.
        """
        super()._check()
        name = type(self).__name__
        if not self.dt > 0:
            error_msg = f'The dt of {name} is {self.dt!r}. Give a positive step.'
            raise ValidationError(error_msg)
        memory = self._get_method_params().get('memory')
        if memory is not None and not (isinstance(memory, int | float) and memory > 0):
            error_msg = f'The memory in the method_params of {name} is {memory!r}. Give a positive number or None.'
            raise ValidationError(error_msg)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the stepper for a problem.

        Args:
            context:
                The compiled problem of the fractional form, or of the ODE form whose states all have order 1.

        Raises:
            SolverError:
                The problem has another form, delays, events, or renewal laws.
        """
        super()._prepare(context)
        problem = self.problem_
        if problem.delays or problem.events:
            error_msg = f'{type(self).__name__} does not integrate delays or events.'
            raise SolverError(error_msg)
        self.orders_ = problem.orders if problem.orders.size else np.ones(problem.states.size)
        self._fractional = self.orders_ != 1
        self._unique, self._groups = np.unique(self.orders_, return_inverse=True)
        self._origin = math.nan
        self._step_index = 0
        self._state = np.zeros(0)
        self._initial = np.zeros(0)

    def _get_index(self, time: float) -> int:
        """Return the index of a time on the grid of the run.

        The time is checked to lie on the grid.
        """
        position = (time - self._origin) / self.dt
        index = round(position)
        if abs(position - index) > GRID_TOLERANCE * max(1.0, abs(position)):
            error_msg = (
                f'{type(self).__name__} steps on multiples of dt = {self.dt} from t = {self._origin}, but was asked '
                f'for t = {time}. Make the time between frames a multiple of dt.'
            )
            raise SolverError(error_msg)
        return int(index)

    def _continues(self, t: float, x: Array) -> bool:
        """Check whether a run goes on from the last step with the same fractional states."""
        if not self._state.size or not math.isclose(t, self._origin + self._step_index * self.dt, abs_tol=1e-12):
            return False
        fractional = self._fractional
        return bool(np.allclose(x[fractional], self._state[fractional], rtol=CHANGE_TOLERANCE, atol=0.0))

    def _convolve(self, weights: Array, rows: Array) -> Array:
        """Return the sum over rows of every column weighted by the column of its order."""
        if self._unique.size == 1:
            return weights[:, 0] @ rows
        result = np.zeros(rows.shape[1])
        for group in range(self._unique.size):
            columns = self._groups == group
            result[columns] = weights[:, group] @ rows[:, columns]
        return result

    def _get_per_state(self, values: Array) -> Array:
        """Return one value per state from one value per distinct order."""
        return values[self._groups]

    def _restart_abm(self) -> None:
        """Start the history of drifts and the weights of the predictor and the corrector."""
        self._drifts: _Rows | None = None
        self._resize(INITIAL_ROWS)
        alpha = self._unique
        self._predictor_scale = self._get_per_state(self.dt**alpha / gamma(alpha + 1))
        self._corrector_scale = self._get_per_state(self.dt**alpha / gamma(alpha + 2))

    def _resize(self, count: int) -> None:
        """Compute the weights of the predictor and the corrector up to a lag."""
        self._predictor = self._get_predictor_weights(self._unique, count)
        self._corrector = self._get_corrector_weights(self._unique, count)

    def _step_abm(self, p: Array) -> None:
        """Advance the run by one predictor-corrector step."""
        drift = self._get_drift()
        step = self._step_index
        time = self._origin + step * self.dt
        current = drift(time, self._state, p)
        if self._drifts is None:
            self._drifts = _Rows(current, None)
        else:
            self._drifts.append(current)
        if step + 1 >= self._predictor.shape[0]:
            self._resize(2 * (step + 1))
        drifts = self._drifts.get_rows(0, step + 1)
        ordinary = ~self._fractional
        predicted = self._initial + self._predictor_scale * self._convolve(self._predictor[step::-1], drifts)
        predicted[ordinary] = self._state[ordinary] + self.dt * current[ordinary]
        alpha = self._unique
        first = self._get_per_state(step ** (alpha + 1) - (step - alpha) * (step + 1) ** alpha) * drifts[0]
        past = self._convolve(self._corrector[step - 1 :: -1], drifts[1:]) if step else 0.0
        following = drift(time + self.dt, predicted, p)
        corrected = self._initial + self._corrector_scale * (following + first + past)
        corrected[ordinary] = self._state[ordinary] + self.dt / 2 * (current[ordinary] + following[ordinary])
        self._state = self._get_bounded(time + self.dt, corrected, p)

    def _get_weights(self, alpha: Array, count: int) -> Array:
        """Return the weights `c_0` to `c_count` of the explicit method on the displacements, one column per order."""
        if self.method == 'l1':
            return self._get_l1_weights(alpha, count)
        return self._get_grunwald_letnikov_weights(alpha, count)

    def _get_tail(self, alpha: Array, rates: Array, window: int) -> Array:
        """Return the coefficients of the exponential modes of the weights of the explicit method past a window."""
        if self.method == 'l1':
            return self._get_l1_tail(alpha, rates, window)
        return self._get_grunwald_letnikov_tail(alpha, rates, window)

    def _get_gain(self, alpha: Array) -> Array:
        """Return the factor `g` of the drift of every order, `Gamma(2 - alpha)` for L1 and 1 for Grünwald-Letnikov."""
        if self.method == 'l1':
            return np.asarray(gamma(2 - alpha))
        return np.ones_like(alpha)

    def _restart_explicit(self, x: Array) -> None:
        """Start the history of displacements, the weights, and the exponential modes of the tail."""
        memory = self._get_method_params().get('memory')
        self._window = max(1, round(memory / self.dt)) if isinstance(memory, int | float) else None
        self._rows = _Rows(np.zeros(x.size), self._window)
        self._table = self._get_weights(self._unique, INITIAL_ROWS if self._window is None else self._window)
        self._scale = self._get_per_state(self._get_gain(self._unique) * self.dt**self._unique)
        if self._window is not None:
            rates = self._get_tail_rates(self._window)
            self._decay = np.exp(-rates)[:, None]
            self._modes = self._get_tail(self._unique, rates, self._window)[:, self._groups]
            self._amplitudes = np.zeros((rates.size, x.size))

    def _get_history_sum(self, step: int) -> Array:
        """Return the weighted sum of the displacements before a step.

        It includes the tail of a memory window.
        """
        window = self._window
        lags = step - 1 if window is None else min(step - 1, window)
        if lags >= self._table.shape[0]:
            self._table = self._get_weights(self._unique, 2 * lags)
        total = self._convolve(self._table[lags:0:-1], self._rows.get_rows(step - lags, step)) if lags else 0.0
        if window is None or step <= window + 1:
            return np.asarray(total + np.zeros(self._state.size))
        self._amplitudes = self._decay * self._amplitudes + self._rows.get_row(step - window - 1)
        return np.asarray(total + np.sum(self._modes * self._amplitudes, axis=0))

    def _step_explicit(self, p: Array) -> None:
        """Advance the displacements by one explicit step."""
        step = self._step_index + 1
        time = self._origin + self._step_index * self.dt
        drift = self._get_drift()(time, self._state, p)
        displacement = self._scale * drift - self._get_history_sum(step)
        self._state = self._get_bounded(time + self.dt, self._initial + displacement, p)
        self._rows.append(self._state - self._initial)

    def _carry(self, x: Array) -> None:
        """Take the values of the states of order 1 that changed between frames.

        The explicit methods also replace the last displacement of these states.
        """
        ordinary = ~self._fractional
        self._state[ordinary] = x[ordinary]
        if self.method != 'abm':
            self._rows.get_row(self._step_index)[ordinary] = x[ordinary] - self._initial[ordinary]

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate from time `t` to time `until` on the grid of the run.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The time to advance to.

        Returns:
            state:
                The state vector at time `until`.

        Raises:
            SolverError:
                `until` is not on the grid of the run.
        """
        if until <= t or self.problem_.drift is None:
            return x
        abm = self.method == 'abm'
        if self._continues(t, x):
            self._carry(x)
        else:
            self._origin, self._step_index = t, 0
            self._initial, self._state = x.copy(), x.copy()
            if abm:
                self._restart_abm()
            else:
                self._restart_explicit(x)
        stop = self._get_index(until)
        while self._step_index < stop:
            if abm:
                self._step_abm(p)
            else:
                self._step_explicit(p)
            self._step_index += 1
        return self._state.copy()

    @staticmethod
    def _get_predictor_weights(alpha: Array, count: int) -> Array:
        """Return the weights `(m + 1)^alpha - m^alpha` of the predictor.

        They cover lags 0 to `count`, with one column per order.
        """
        lags = np.arange(count + 1, dtype=float)[:, None]
        return (lags + 1) ** alpha[None, :] - lags ** alpha[None, :]

    @staticmethod
    def _get_corrector_weights(alpha: Array, count: int) -> Array:
        """Return the corrector weights at lags 0 to `count`.

        They cover every value but the first, with one column per order.
        """
        lags = np.arange(count + 1, dtype=float)[:, None]
        power = alpha[None, :] + 1
        return (lags + 2) ** power + lags**power - 2 * (lags + 1) ** power

    @staticmethod
    def _get_tail_rates(window: int) -> Array:
        """Return the decay rates per step of the exponential modes of the tail.

        These modes hold the history older than a window.
        """
        exponents = np.arange(math.log(SLOWEST_MODE), math.log(FASTEST_MODE / (window + 1)), MODE_SPACING)
        return np.exp(exponents)

    @staticmethod
    def _get_l1_weights(alpha: Array, count: int) -> Array:
        """Return the weights `a_0` to `a_count` of the L1 scheme on displacements.

        The displacements are from the start, with one column per order. The weights are the differences `b_j - b_(j-1)`
        of the L1 weights `b_j = (j + 1)^(1 - alpha) - j^(1 - alpha)` on the increments, with `b_0 = 1`, so the sums run
        over the displacements from the initial state.
        """
        lags = np.arange(count + 1, dtype=float)[:, None]
        exponent = 1 - alpha[None, :]
        increments = (lags + 1) ** exponent - lags**exponent
        increments[0] = 1.0
        return np.vstack([np.ones((1, alpha.size)), np.diff(increments, axis=0)])

    @staticmethod
    def _get_l1_tail(alpha: Array, rates: Array, window: int) -> Array:
        """Return the coefficients of the exponential modes of the L1 tail weights.

        The sum of the modes gives the L1 weights past a window. The weights have the Laplace representation `a_j = -((1
        - alpha) / Gamma(alpha)) int exp(-s j) s^(alpha - 2) (1 - exp(-s))^2 exp(s) ds`, discretised with the
        trapezoidal rule in `log s`.
        """
        s, a = rates[:, None], alpha[None, :]
        density = -(1 - a) / gamma(a) * s ** (a - 2) * np.expm1(-s) ** 2 * np.exp(-s * window)
        return MODE_SPACING * s * density

    @staticmethod
    def _get_grunwald_letnikov_weights(alpha: Array, count: int) -> Array:
        """Return the Grünwald-Letnikov weights `w_0` to `w_count`, one column per order."""
        lags = np.arange(1, count + 1, dtype=float)[:, None]
        factors = 1 - (alpha[None, :] + 1) / lags
        return np.vstack([np.ones((1, alpha.size)), np.cumprod(factors, axis=0)])

    @staticmethod
    def _get_grunwald_letnikov_tail(alpha: Array, rates: Array, window: int) -> Array:
        """Return the coefficients of the exponential modes of the tail weights.

        The sum of the modes gives the Grünwald-Letnikov weights past a window. The weights have the Laplace
        representation `w_j = -(sin(pi alpha) / pi) int exp(-s j) exp(s alpha) (1 - exp(-s))^alpha ds`, discretised with
        the trapezoidal rule in `log s`.
        """
        s, a = rates[:, None], alpha[None, :]
        density = -np.sin(np.pi * a) / np.pi * np.exp(-s * (window + 1 - a)) * (-np.expm1(-s)) ** a
        return MODE_SPACING * s * density
