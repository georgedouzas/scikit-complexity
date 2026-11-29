"""Base class of steppers of Caputo fractional differential equations."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from abc import abstractmethod

import numpy as np

from ...components.laws import ConstraintLaw, RateLaw
from ...components.laws._boundary import _BoundaryLaw
from ...components.spaces import BaseSpace
from ...components.spaces._continuous_time import _ContinuousTime
from ...enums import FormKind, OrderKind
from ...errors import SolverError, ValidationError
from ...types import Array
from ..backends import SupportSpec
from ..problems import ProblemSpec
from ._solver import Solver

GRID_TOLERANCE = 1e-9
CHANGE_TOLERANCE = 1e-12


class CaputoSolver(Solver):
    """An abstract solver of Caputo fractional differential equations on a fixed grid.

    A state of order `alpha` follows `D^alpha x = f(t, x)`, whose rate remembers the whole past of the state, such as
    the slow relaxation of a polymer, and a state of order 1 follows `dx/dt = f(t, x)`. The solver keeps the history of
    the run on the grid `t0 + k dt` from the start of the run. A change of a fractional state between frames starts a
    new history from the changed state, and a change of a state of order 1 goes on. It is the base of the solvers of
    materials with memory, anomalous diffusion, and epidemics with memory.

    Read more in the user guide, under Solvers.

    See Also:
        FractionalABMSolver: The default fractional solver.
        L1Solver: Weighs the past steps by the L1 scheme.
        GrunwaldLetnikovSolver: Weighs the past steps by Grünwald-Letnikov.

    Examples:
        >>> from skcomplex.core.engine.solvers import CaputoSolver, L1Solver
        >>> isinstance(L1Solver(dt=0.01), CaputoSolver)
        True
    """

    @classmethod
    def _get_support(cls) -> SupportSpec:
        """Return the times, spaces, laws, noise, and orders the solver solves."""
        return SupportSpec(
            time={_ContinuousTime},
            space={None, BaseSpace},
            laws={RateLaw, ConstraintLaw, _BoundaryLaw},
            orders=frozenset(OrderKind),
        )

    @classmethod
    def _get_form(cls) -> FormKind:
        """Return the form the solver solves."""
        return FormKind.FRACTIONAL

    @classmethod
    def _get_forms(cls) -> frozenset[FormKind]:
        """Return the other forms the solver also solves."""
        return frozenset({FormKind.ODE})

    def _prepare(self, context: ProblemSpec | None) -> None:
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

    @abstractmethod
    def _restart(self, t: float, x: Array) -> None:
        """Start the history of a run at a time from a state.

        Args:
            t:
                The time of the start.

            x:
                The state at the start.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError

    @abstractmethod
    def _carry(self, x: Array) -> None:
        """Take the values of the states of order 1 that changed between frames.

        Args:
            x:
                The state given at the start of a frame.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError

    @abstractmethod
    def _step(self, p: Array) -> None:
        """Advance the run by one step of the grid.

        Args:
            p:
                The parameter vector.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError

    def _check(self) -> None:
        """Raise an error for an internal step that is not positive.

        Raises:
            ValidationError:
                The step dt is not positive.
        """
        super()._check()
        if not self.dt > 0:
            error_msg = f'The dt of {type(self).__name__} is {self.dt!r}. Give a positive step.'
            raise ValidationError(error_msg)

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
        if self._continues(t, x):
            self._carry(x)
        else:
            self._origin, self._step_index = t, 0
            self._initial, self._state = x.copy(), x.copy()
            self._restart(t, x)
        stop = self._get_index(until)
        while self._step_index < stop:
            self._step(p)
            self._step_index += 1
        return self._state.copy()
