"""Explicit Runge-Kutta integrators of ordinary differential equations with fixed steps."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from typing import ClassVar

import numpy as np

from ..._tags import SolverTags, Tags
from ...errors import ValidationError
from ...types import Array
from ..problems import Problem
from ..problems._steps import step_count
from ..types import Interpolant
from ._base import BaseSolver
from ._history import History
from ._solver import Solver

SECOND_ORDER = 2


class RungeKuttaSolver(Solver):
    """A solver of ordinary differential equations by explicit Runge-Kutta steps.

    It steps the rates `f(t, x)` with steps no longer than `dt`. The scheme is the `method`:

    - `'euler'` sets `x + h f(t, x)` every step of length `h`, so a population that doubles its rate grows from 1 to
      2.25 over one time unit in two steps of 0.5. It is the rule that Vensim and Stella use by default, so a run with
      the time step of a model file of those tools matches it step by step. It suits teaching and quick checks.
    - `'rk4'`, the default, is the classical rule of fourth order, which evaluates the rates four times per step, so
      its error falls with the fourth power of the step, such as `e` to six places for a population that grows at rate
      1 over one time unit. With the Numba backend every step of a frame runs in compiled code. It suits smooth flows,
      such as orbits, oscillators, and epidemics.
    - `'ssprk'` takes the strong stability preserving steps of Shu and Osher of order 2 or 3. Each step is an average
      of Euler steps, so a field with shocks, such as a traffic jam, gains no new wiggles and keeps its total. With
      finite volume fields the step is the smallest of `dt`, `cfl * h / s`, for the cell size `h` and the largest wave
      speed `s`, and the stability limit of the diffusion. It suits conservation laws with shocks, in traffic, gas
      flows, and shallow water. Its settings in `method_params` are `order`, 2 or 3 with the default 3, and `cfl`,
      the Courant number with the default 0.4.

    Read more in the user guide, under Solvers.

    Args:
        method:
            The scheme, `'euler'`, `'rk4'`, or `'ssprk'`.

        dt:
            The largest internal time step.

        method_params:
            The settings of the method, or `None` for the defaults. `'ssprk'` takes `order` and `cfl`.

    See Also:
        ScipyODESolver: Steps with adaptive steps of SciPy.
        SymplecticSolver: Steps particles and keeps their energy over long runs.

    Examples:
        >>> from skcomplex.core.engine.solvers import RungeKuttaSolver
        >>> from skcomplex.systems.biology.ecology import ExponentialGrowthSystem
        >>> system = ExponentialGrowthSystem(n=1.0, r=1.0, solver=RungeKuttaSolver('euler', dt=0.5)).prepare()
        >>> system.simulate(until=1, dt=1).get_values('population.x').tolist()
        [1.0, 2.25]
        >>> system = ExponentialGrowthSystem(n=1.0, r=1.0, solver=RungeKuttaSolver('rk4', dt=0.001)).prepare()
        >>> system.simulate(until=1, dt=1).get_values('population.x').round(6).tolist()
        [1.0, 2.718282]
        >>> from skcomplex.systems.physics.fluids import BurgersSystem
        >>> solver = RungeKuttaSolver('ssprk', dt=0.01)
        >>> u = BurgersSystem(64, solver=solver).prepare().simulate(until=1, dt=1).get_values('line.u')
        >>> round(float(u[0].sum()), 6), round(float(u[-1].sum()), 6)
        (96.0, 96.0)
    """

    _methods: ClassVar[Mapping[str, Mapping[str, object]]] = {
        'euler': {},
        'rk4': {},
        'ssprk': {'order': 3, 'cfl': 0.4},
    }

    def __init__(
        self,
        method: str = 'rk4',
        dt: float = 1e-3,
        method_params: Mapping[str, object] | None = None,
    ) -> None:
        self.method = method
        self.dt = dt
        self.method_params = method_params

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps.

        The classical rule also fires jumps and renewals and runs bilinear laws, constraints, and linear programs, the
        Euler rule runs systems without space, and the strong stability preserving steps run no events.
        """
        space: frozenset[str] = frozenset()
        law_forms = {'boundary', 'rate'}
        if self.method == 'euler':
            space = frozenset({'none'})
            law_forms |= {'event'}
        elif self.method == 'rk4':
            law_forms |= {'bilinear', 'constraint', 'event', 'jump', 'linear program', 'renewal'}
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'ordinary differential equations',
                time=frozenset({'continuous'}),
                space=space,
                law_forms=frozenset(law_forms),
                orders=frozenset({'integer'}),
                renewing=self.method == 'rk4',
            ),
        )

    def _check(self) -> None:
        """Raise an error for an unknown method, a step that is not positive, or an order other than 2 or 3.

        Raises:
            ValidationError:
                The method or a key of `method_params` is unknown, the step dt is not positive, or the order of
                `'ssprk'` is not 2 or 3.
        """
        super()._check()
        name = type(self).__name__
        if not self.dt > 0:
            error_msg = f'The dt of {name} is {self.dt!r}. Give a positive step.'
            raise ValidationError(error_msg)
        params = self._get_method_params()
        order, cfl = params.get('order', 3), params.get('cfl', 0.4)
        if order not in {2, 3}:
            error_msg = f'The order in the method_params of {name} is {order!r}. Give 2 or 3.'
            raise ValidationError(error_msg)
        if not (isinstance(cfl, int | float) and cfl > 0):
            error_msg = f'The cfl in the method_params of {name} is {cfl!r}. Give a positive number.'
            raise ValidationError(error_msg)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the stepper, and the smallest spacing of the finite volume fields for `'ssprk'`.

        Args:
            context:
                The compiled problem.
        """
        super()._prepare(context)
        self.spacing_ = min((min(volume.spacings) for volume in self.problem_.volumes), default=None)

    def _step(self, time: float, state: Array, p: Array, lengths: float | Array) -> Array:
        """Return the state after one Runge-Kutta step and the boundary laws.

        There is one step length, or one per state.
        """
        drift = self._get_drift()

        def field(time: float, state: Array) -> Array:
            return drift(time, state, p)

        return self._get_bounded(time + float(np.max(lengths)), self._get_rk4_step(field, time, state, lengths), p)

    def _advance_hybrid(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate with fixed Euler or RK4 steps.

        Every step is interpolated for delays, by a straight line for Euler and a cubic for RK4, and events are located
        in it.
        """
        problem = self.problem_
        drift = self._get_drift()
        history = self.history_ = History._open_history(problem, self.history_, t, x)

        def take_euler(time: float, state: Array, step: float, ceiling: float) -> tuple[Array, Interpolant]:
            """Return the state after one step and its straight line over the step."""
            start = min(time, ceiling)
            slope = drift(start, state, History._copy_with_delays(problem, history, start, state, p))
            following = state + step * slope

            def interpolant(moment: float) -> Array:
                """Return the state at a moment of the step."""
                return state + (moment - time) * slope

            return following, interpolant

        def take_rk4(time: float, state: Array, step: float, ceiling: float) -> tuple[Array, Interpolant]:
            """Return the state after one step and its cubic Hermite interpolant over the step."""

            def field(time: float, state: Array) -> Array:
                time = min(time, ceiling)
                return drift(time, state, History._copy_with_delays(problem, history, time, state, p))

            following = self._get_rk4_step(field, time, state, step)
            interpolant = self._get_hermite(
                time,
                state,
                field(time, state),
                t1=time + step,
                x1=following,
                f1=field(time + step, following),
            )
            return following, interpolant

        return BaseSolver._advance_fixed_steps(
            t,
            x,
            p,
            until,
            dt=self.dt,
            locator=self.locator_,
            history=history,
            bounded=self._get_bounded,
            take=take_euler if self.method == 'euler' else take_rk4,
        )

    def _advance_euler(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate the drift in equal Euler steps no longer than `dt`."""
        if BaseSolver._is_hybrid(self.problem_, t, until):
            return self._advance_hybrid(t, x, p, until)
        drift = self._get_drift()
        n_steps = step_count(t, until, self.dt)
        step = (until - t) / n_steps
        state = x.copy()
        for index in range(n_steps):
            time = t + index * step
            state = self._get_bounded(time + step, state + step * drift(time, state, p), p)
        return state

    def _advance_rk4(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate the drift in equal RK4 steps no longer than `dt`, with renewals, delays, and events."""
        if self.problem_.renewals:
            return self._advance_renewals(t, x, p, until, dt=self.dt, step=self._step)
        if BaseSolver._is_hybrid(self.problem_, t, until):
            return self._advance_hybrid(t, x, p, until)
        accelerated = self.problem_.accelerated
        if accelerated is not None and accelerated.rk4 is not None:
            return accelerated.rk4(t, x, p, until, self.dt)
        n_steps = step_count(t, until, self.dt)
        step = (until - t) / n_steps
        state = x.copy()
        for index in range(n_steps):
            state = self._step(t + index * step, state, p, step)
        return state

    def _get_ssprk_step_size(self, x: Array, p: Array) -> float:
        """Return the step allowed by the CFL condition and the diffusion, at most `dt`.

        The diffusion is that of finite-volume fields.
        """
        problem = self.problem_
        step = min([self.dt, *(limit.step(p) for limit in problem.diffusive_limits)])
        speed = max((volume.get_max_speed(x, p) for volume in problem.volumes), default=None)
        if speed is None or self.spacing_ is None or speed <= 0:
            return step
        cfl = self._get_method_params()['cfl']
        return min(step, float(cfl) * self.spacing_ / speed) if isinstance(cfl, int | float) else step

    def _advance_ssprk(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate with strong stability preserving steps of the CFL condition."""
        drift = self._get_drift()
        order = self._get_method_params()['order']
        state, time = x.copy(), t
        while time < until - 1e-12 * max(1.0, abs(until)):
            h = min(self._get_ssprk_step_size(state, p), until - time)
            first = state + h * drift(time, state, p)
            if order == SECOND_ORDER:
                state = (state + first + h * drift(time + h, first, p)) / 2
            else:
                second = 0.75 * state + 0.25 * (first + h * drift(time + h, first, p))
                state = state / 3 + 2 / 3 * (second + h * drift(time + h / 2, second, p))
            time += h
            state = self._get_bounded(time, state, p)
        return state

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate the drift from time `t` to time `until` with the steps of the method.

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
        """
        if until <= t or self.problem_.drift is None:
            return x
        if self.method == 'euler':
            return self._advance_euler(t, x, p, until)
        if self.method == 'ssprk':
            return self._advance_ssprk(t, x, p, until)
        return self._advance_rk4(t, x, p, until)

    @staticmethod
    def _get_rk4_step(field: Callable[[float, Array], Array], time: float, state: Array, step: float | Array) -> Array:
        """Return the state after one classical Runge-Kutta step.

        There is one step length, or one per state component. The step spans the longest of the step lengths in time.

        Args:
            field:
                The drift `field(t, x)`.

            time:
                The time at the start of the step.

            state:
                The state at the start of the step.

            step:
                The step length, or one step length per state component.

        Returns:
            state:
                The state at the end of the step, before the boundary laws.
        """
        span = float(np.max(step))
        k1 = field(time, state)
        k2 = field(time + span / 2, state + step / 2 * k1)
        k3 = field(time + span / 2, state + step / 2 * k2)
        k4 = field(time + span, state + step * k3)
        return state + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    @staticmethod
    def _get_hermite(t0: float, x0: Array, f0: Array, *, t1: float, x1: Array, f1: Array) -> Interpolant:
        """Return the cubic Hermite interpolant between two states with their derivatives.

        Args:
            t0:
                The first time.

            x0:
                The first state.

            f0:
                The derivative at the first time.

            t1:
                The second time.

            x1:
                The second state.

            f1:
                The derivative at the second time.

        Returns:
            interpolant:
                The function of time.
        """
        span = t1 - t0

        def evaluate(time: float) -> Array:
            s = (time - t0) / span if span else 0.0
            return (
                (2 * s**3 - 3 * s**2 + 1) * x0
                + (s**3 - 2 * s**2 + s) * span * f0
                + (-2 * s**3 + 3 * s**2) * x1
                + (s**3 - s**2) * span * f1
            )

        return evaluate
