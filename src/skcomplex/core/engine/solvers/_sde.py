"""Integrate stochastic differential equations with fixed steps."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping
from typing import ClassVar

import numpy as np

from ..._tags import SolverTags, Tags
from ...errors import ValidationError
from ...types import Array
from ..problems._steps import step_count
from ..types import Interpolant
from ._base import BaseSolver
from ._history import History
from ._solver import Solver


class SDESolver(Solver):
    """A solver of stochastic differential equations with a fixed step.

    Each step of length `h` adds the drift and one random increment `dW` of variance `h` of the noise, such as the
    daily shocks of a stock price. The scheme is the `method`:

    - `'euler-maruyama'` sets `x + f(x) h + g(x) dW`, the drift `f` plus the noise `g` times the increment, such as a
      stock price of 100 that ends near 131 after a year in one run. It is the default for noise in continuous time.
    - `'heun'` takes the predictor `X~ = X + f(X) h + g(X) dW` and the corrector `X + (f(X) + f(X~)) h / 2 + g(X) dW`,
      which averages the drift over the step, so it is of strong order 1 for noise of fixed size.
    - `'milstein'` is the derivative-free scheme of Platen. It takes a helper value `Y = X + f h + g sqrt(h)` and
      corrects the noise by `(g(Y) - g(X)) (dW^2 - h) / (2 sqrt(h))`, so it is of strong order 1 for diagonal noise
      whose size depends on the state.

    The steps stop at breakpoints, read delays by straight lines between steps, and find events within them. It solves
    stock prices, diffusing particles, and noisy genes.

    Read more in the user guide, under Solvers.

    Args:
        method:
            The scheme, `'euler-maruyama'`, `'heun'`, or `'milstein'`.

        dt:
            The largest internal time step.

    See Also:
        FractionalEulerMaruyamaSolver: Steps fractional noise with long memory.
        RungeKuttaSolver: Steps rates without noise.

    Examples:
        >>> from skcomplex.core.engine.solvers import SDESolver
        >>> from skcomplex.systems.economics.finance import GeometricBrownianMotionSystem
        >>> for method in ('euler-maruyama', 'heun', 'milstein'):
        ...     solver = SDESolver(method=method, dt=0.01)
        ...     system = GeometricBrownianMotionSystem(solver=solver, random_state=0).prepare()
        ...     print(system.simulate(until=1, dt=1).get_values('asset.price').round(2).tolist())
        [100.0, 131.0]
        [100.0, 131.01]
        [100.0, 130.8]
    """

    _methods: ClassVar[Mapping[str, Mapping[str, object]]] = {'euler-maruyama': {}, 'heun': {}, 'milstein': {}}

    def __init__(
        self,
        method: str = 'euler-maruyama',
        dt: float = 1e-3,
    ) -> None:
        self.method = method
        self.dt = dt

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps.

        Euler-Maruyama also fires jumps and renewals, Heun also runs linear programs, and Milstein runs only diagonal
        noise.
        """
        law_forms = {'boundary', 'constraint', 'event', 'noise', 'rate'}
        noise = {'conserved', 'correlated', 'diagonal', 'shared'}
        if self.method == 'euler-maruyama':
            law_forms |= {'jump', 'renewal'}
        elif self.method == 'heun':
            law_forms |= {'linear program'}
        elif self.method == 'milstein':
            noise = {'diagonal'}
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'stochastic differential equations',
                time=frozenset({'continuous'}),
                law_forms=frozenset(law_forms),
                noise=frozenset(noise),
                orders=frozenset({'integer'}),
                renewing=self.method == 'euler-maruyama',
            ),
        )

    def _check(self) -> None:
        """Raise an error for an unknown method or an internal step that is not positive.

        Raises:
            ValidationError:
                The method is unknown, or the step dt is not positive.
        """
        super()._check()
        if not self.dt > 0:
            error_msg = f'The dt of {type(self).__name__} is {self.dt!r}. Give a positive step.'
            raise ValidationError(error_msg)

    def _increment_euler_maruyama(
        self,
        time: float,
        state: Array,
        p: Array,
        step: float | Array,
        noise: Array,
    ) -> Array:
        """Return the state after one Euler-Maruyama step with given Wiener increments."""
        following = state + self._get_drift()(time, state, p) * step
        np.add.at(following, self.problem_.noise_rows, self._get_diffusion()(time, state, p) * noise)
        return following

    def _increment_heun(
        self,
        time: float,
        state: Array,
        p: Array,
        *,
        step: float | Array,
        noise: Array,
        end: float,
    ) -> Array:
        """Return the state after one Heun step with given Wiener increments.

        The corrector drift is taken at the end.
        """
        problem, field = self.problem_, self._get_drift()
        drift = field(time, state, p)
        diffusion = np.zeros_like(state)
        np.add.at(diffusion, problem.noise_rows, self._get_diffusion()(time, state, p) * noise)
        predictor = state + drift * step + diffusion
        return state + (drift + field(end, predictor, p)) * step / 2 + diffusion

    def _increment_milstein(self, time: float, state: Array, p: Array, step: float | Array, noise: Array) -> Array:
        """Return the state after one derivative-free Milstein step with given Wiener increments."""
        problem, diffusion = self.problem_, self._get_diffusion()
        drift = self._get_drift()(time, state, p)
        amplitudes = diffusion(time, state, p)
        root = np.sqrt(step)
        support = state + drift * step
        np.add.at(support, problem.noise_rows, amplitudes * root)
        correction = (diffusion(time, support, p) - amplitudes) * (noise**2 - step) / (2 * root)
        following = state + drift * step
        np.add.at(following, problem.noise_rows, amplitudes * noise + correction)
        return following

    def _increment(
        self,
        time: float,
        state: Array,
        p: Array,
        *,
        step: float | Array,
        noise: Array,
        end: float,
    ) -> Array:
        """Return the state after one step of the method with given Wiener increments.

        The state is taken before the boundary laws.

        Args:
            time:
                The time at the start of the step.

            state:
                The state at the start of the step.

            p:
                The parameter vector.

            step:
                The step length, or one step length per state component.

            noise:
                The Wiener increments, one per noise amplitude.

            end:
                The time at the end of the step, capped before the next breakpoint.

        Returns:
            state:
                The state at the end of the step.
        """
        if self.method == 'heun':
            return self._increment_heun(time, state, p, step=step, noise=noise, end=end)
        if self.method == 'milstein':
            return self._increment_milstein(time, state, p, step, noise)
        return self._increment_euler_maruyama(time, state, p, step, noise)

    def _draw_increments(self, scale: float) -> Array:
        """Return the Wiener increment every noise amplitude of the problem multiplies.

        It is drawn for one step. The increments of the processes are normal with the standard deviation `scale`,
        correlated within every block by its covariance factor. Amplitudes that share a process take its increment.

        Args:
            scale:
                The square root of the step.

        Returns:
            increments:
                One increment per noise amplitude, in the order of `noise_rows`.
        """
        problem = self.problem_
        increments = self.rng_.normal(0.0, scale, size=problem.n_processes)
        for block in problem.noise_blocks:
            part = slice(block.start, block.start + block.size)
            increments[part] = block.factor @ increments[part]
        return increments[problem.noise_columns]

    def _step(self, time: float, state: Array, p: Array, lengths: Array) -> Array:
        """Return the state after one Euler-Maruyama step and the boundary laws.

        There is one step length per state.
        """
        noise = self._draw_increments(1.0) * np.sqrt(lengths[self.problem_.noise_rows])
        end = time + float(np.max(lengths))
        return self._get_bounded(end, self._increment(time, state, p, step=lengths, noise=noise, end=end), p)

    def _advance_hybrid(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate with fixed steps.

        Delays are read and events located by linear interpolation of every step.
        """
        problem = self.problem_
        history = self.history_ = History._open_history(problem, self.history_, t, x)

        def take(time: float, state: Array, step: float, ceiling: float) -> tuple[Array, Interpolant]:
            parameters = History._copy_with_delays(problem, history, time, state, p)
            noise = self._draw_increments(math.sqrt(step))
            following = self._increment(time, state, parameters, step=step, noise=noise, end=min(time + step, ceiling))
            start, end = state.copy(), following.copy()

            def interpolant(s: float) -> Array:
                return start + (s - time) / step * (end - start)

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
            take=take,
        )

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate the drift and the noise from time `t` to time `until` in steps no longer than `dt`.

        Euler-Maruyama fires renewals, and runs in compiled code with the Numba backend. The other methods take the
        path of delays and events throughout.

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
        problem = self.problem_
        if until <= t or problem.drift is None or problem.diffusion is None:
            return x
        if self.method != 'euler-maruyama':
            return self._advance_hybrid(t, x, p, until)
        if problem.renewals:
            return self._advance_renewals(t, x, p, until, dt=self.dt, step=self._step)
        if BaseSolver._is_hybrid(problem, t, until):
            return self._advance_hybrid(t, x, p, until)
        accelerated = problem.accelerated
        if accelerated is not None and accelerated.euler_maruyama is not None:
            return accelerated.euler_maruyama(t, x, p, until, self.dt, self.rng_)
        n_steps = step_count(t, until, self.dt)
        step = (until - t) / n_steps
        state = x.copy()
        for index in range(n_steps):
            time = t + index * step
            noise = self._draw_increments(math.sqrt(step))
            following = self._increment(time, state, p, step=step, noise=noise, end=time + step)
            state = self._get_bounded(time + step, following, p)
        return state
