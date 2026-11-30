"""Symplectic integrators of particles and other split systems."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections import deque

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression

from ..._tags import SolverTags, Tags
from ...errors import SolverError, ValidationError
from ...types import Array
from .._utils import components_of
from ..problems import Problem
from ..problems._steps import step_count
from ._base import BaseSolver
from ._solver import Solver

ORDERS = (2, 4)
OUTER_WEIGHT = 1 / (2 - 2 ** (1 / 3))
WEIGHTS = np.array([OUTER_WEIGHT, 1 - 2 * OUTER_WEIGHT, OUTER_WEIGHT])


class SymplecticSolver(Solver):
    """A solver of moving particles by symplectic steps, whose energy stays bounded over long runs.

    It keeps the energy of conservative forces from drifting over long runs, such as a spring that swings from 1 to -1
    in half a period. With the Numba backend every step of a frame runs in compiled code. The scheme is the `order`:

    - `2` is velocity Verlet. Every step kicks the velocities by half a step, moves the positions, applies the boundary
      laws, and kicks the velocities again with the accelerations at the new positions, so a step costs one evaluation
      of the forces. Every state is a position or a velocity, with `dx/dt = v`.
    - `4` is the method of Yoshida. It splits the states into two blocks whose rates each read only the other block,
      such as the positions and the momenta of a planet, and composes three velocity Verlet steps of the lengths
      `w1 h`, `w0 h`, and `w1 h`, with `w1 = 1 / (2 - 2^(1/3))` and `w0 = 1 - 2 w1`.

    It solves Newtonian particles over long runs, in molecules, planets, crowds, and particle beams.

    Read more in the user guide, under Solvers.

    Args:
        order:
            The order of the scheme, 2 or 4.

        dt:
            The largest internal time step.

    Attributes:
        first_:
            The flat indices of the states of the block that drifts, the positions for order 2.

        second_:
            The flat indices of the states of the block that kicks, the velocities for order 2.

    Raises:
        SolverError:
            The problem has delays or events, or its states admit no split into positions and velocities for order 2,
            or into two blocks whose rates read only the other for order 4.

    See Also:
        RungeKuttaSolver: Steps smooth flows without a split.
        LammpsSolver: Runs large systems of particles in LAMMPS.

    Examples:
        >>> from skcomplex.core.engine.solvers import SymplecticSolver
        >>> from skcomplex.systems.physics.mechanics import HarmonicOscillatorSystem
        >>> for order in (2, 4):
        ...     system = HarmonicOscillatorSystem(solver=SymplecticSolver(order=order, dt=0.01)).prepare()
        ...     print(system.simulate(until=3.1416, dt=3.1416).get_values('mass.x').round(3).tolist())
        [1.0, -1.0]
        [1.0, -1.0]
    """

    def __init__(
        self,
        order: int = 2,
        dt: float = 1e-3,
    ) -> None:
        self.order = order
        self.dt = dt

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'ordinary differential equations',
                time=frozenset({'continuous'}),
                law_forms=frozenset({'boundary', 'constraint', 'rate'}),
                orders=frozenset({'integer'}),
            ),
        )

    def _check(self) -> None:
        """Raise an error for an order other than 2 or 4, or an internal step that is not positive.

        Raises:
            ValidationError:
                The order is not 2 or 4, or the step dt is not positive.
        """
        super()._check()
        name = type(self).__name__
        if self.order not in ORDERS:
            error_msg = f'The order of {name} is {self.order!r}. Give 2 or 4.'
            raise ValidationError(error_msg)
        if not self.dt > 0:
            error_msg = f'The dt of {name} is {self.dt!r}. Give a positive step.'
            raise ValidationError(error_msg)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the stepper and split the states of the problem into the block that drifts and the one that kicks.

        Args:
            context:
                The compiled problem.

        Raises:
            SolverError:
                The problem has delays or events, or its states admit no split.
        """
        super()._prepare(context)
        problem = self.problem_
        BaseSolver._reject_hybrid(problem, type(self).__name__)
        if self.order == ORDERS[0]:
            self.first_, self.second_ = self._get_position_pairs(problem)
        else:
            self.first_, self.second_ = self._split(problem)

    def _get_reads(self, problem: Problem) -> list[set[int]]:
        """Return the state components the rate of every component reads.

        They come from the Jacobian and the own equations.
        """
        size = problem.initial_state.size
        jacobian = problem.jacobian
        pattern = None if jacobian is None else jacobian.get_pattern()
        if pattern is None:
            error_msg = (
                'SymplecticSolver of order 4 splits the states by the sparsity of the Jacobian, which the problem does '
                'not state. Use RungeKuttaSolver or ScipyODESolver for this system.'
            )
            raise SolverError(error_msg)
        rows, columns = pattern.nonzero()
        reads: list[set[int]] = [set() for _ in range(size)]
        for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
            if row != column:
                reads[row].add(column)
        indices = {}
        for entry in problem.states.entries:
            for column, item in enumerate(components_of(problem.symbols[entry.name])):
                indices[item] = entry.start + np.arange(entry.rows) * entry.columns + column
        for name, equation in problem.equations.items():
            item = problem.equation_symbols[name]
            if item in indices and SR(equation).has(item):
                for index in indices[item].tolist():
                    reads[index].add(index)
        return reads

    def _get_names(self, problem: Problem) -> list[str]:
        """Return the name of every state component by its flat index."""
        names = [''] * problem.initial_state.size
        for entry in problem.states.entries:
            names[entry.start : entry.start + entry.size] = entry.component_names
        return names

    def _get_color(self, reads: list[set[int]]) -> list[int]:
        """Return the block of every component, alternating along the reads.

        Unread components go to the first block.
        """
        neighbors: list[set[int]] = [set(items) for items in reads]
        for index, items in enumerate(reads):
            for item in items:
                neighbors[item].add(index)
        colors = [-1] * len(reads)
        for start in range(len(reads)):
            if colors[start] >= 0:
                continue
            colors[start] = 0
            queue = deque([start])
            while queue:
                index = queue.popleft()
                for item in sorted(neighbors[index]):
                    if colors[item] < 0:
                        colors[item] = 1 - colors[index]
                        queue.append(item)
        return colors

    def _split(self, problem: Problem) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Return the flat indices of the block that drifts and of the block that kicks.

        An error is raised when the states cannot be split.
        """
        reads = self._get_reads(problem)
        colors = self._get_color(reads)
        conflicts = [{item for item in items if colors[item] == colors[index]} for index, items in enumerate(reads)]
        worst = max(range(len(reads)), key=lambda index: len(conflicts[index]), default=None)
        if worst is not None and conflicts[worst]:
            names = self._get_names(problem)
            read = ', '.join(names[item] for item in sorted(conflicts[worst]))
            error_msg = (
                f'SymplecticSolver of order 4 splits the states into two blocks whose rates read only the other block, '
                f'but the rate of {names[worst]} reads {read} of its own block. Use a solver that needs no split, such '
                'as RungeKuttaSolver.'
            )
            raise SolverError(error_msg)
        first = [index for index, color in enumerate(colors) if color == 0]
        second = [index for index, color in enumerate(colors) if color == 1]
        return np.array(first, dtype=np.int64), np.array(second, dtype=np.int64)

    def _get_stage(self, time: float, state: Array, p: Array, rates: Array, substep: float) -> tuple[Array, Array]:
        """Return the state and rates after one velocity Verlet step of a length.

        The step starts from the rates at its start.
        """
        drift = self._get_drift()
        state[self.second_] += substep / 2 * rates[self.second_]
        rates = drift(time, state, p)
        state[self.first_] += substep * rates[self.first_]
        state = self._get_bounded(time + substep, state, p)
        rates = drift(time + substep, state, p)
        state[self.second_] += substep / 2 * rates[self.second_]
        return state, rates

    def _advance_velocity_verlet(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate positions and velocities in equal velocity Verlet steps no longer than `dt`."""
        drift = self._get_drift()
        positions, velocities = self.first_, self.second_
        accelerated = self.problem_.accelerated
        if accelerated is not None and accelerated.velocity_verlet is not None:
            return accelerated.velocity_verlet(t, x, p, until, self.dt, positions, velocities)
        n_steps = step_count(t, until, self.dt)
        step = (until - t) / n_steps
        state = x.copy()
        rates = drift(t, state, p)
        for index in range(n_steps):
            time = t + (index + 1) * step
            state[velocities] += step / 2 * rates[velocities]
            state[positions] += step * state[velocities]
            state = self._get_bounded(time, state, p)
            rates = drift(time, state, p)
            state[velocities] += step / 2 * rates[velocities]
        return state

    def _advance_yoshida(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate the two blocks in equal Yoshida steps no longer than `dt`."""
        drift = self._get_drift()
        accelerated = self.problem_.accelerated
        if accelerated is not None and accelerated.yoshida4 is not None:
            return accelerated.yoshida4(t, x, p, until, self.dt, self.first_, self.second_, WEIGHTS)
        n_steps = step_count(t, until, self.dt)
        step = (until - t) / n_steps
        state = x.copy()
        rates = drift(t, state, p)
        for index in range(n_steps):
            time = t + index * step
            for weight in WEIGHTS:
                state, rates = self._get_stage(time, state, p, rates, weight * step)
                time += weight * step
        return state

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate the two blocks from time `t` to time `until` in equal steps no longer than `dt`.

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
        if self.order == ORDERS[0]:
            return self._advance_velocity_verlet(t, x, p, until)
        return self._advance_yoshida(t, x, p, until)

    @staticmethod
    def _get_position_pairs(problem: Problem) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Return the flat indices of the position components and of their velocities.

        They come in matching order.
        """
        indices: dict[Expression, npt.NDArray[np.int64]] = {}
        for entry in problem.states.entries:
            for column, item in enumerate(components_of(problem.symbols[entry.name])):
                indices[item] = entry.start + np.arange(entry.rows) * entry.columns + column
        positions, velocities = [], []
        for name, equation in problem.equations.items():
            if equation.is_symbol() and equation in indices:
                positions.append(indices[problem.equation_symbols[name]])
                velocities.append(indices[equation])
        position_indices = np.concatenate([np.zeros(0, dtype=np.int64), *positions]).astype(np.int64)
        velocity_indices = np.concatenate([np.zeros(0, dtype=np.int64), *velocities]).astype(np.int64)
        covered = set(position_indices.tolist()) | set(velocity_indices.tolist())
        missing = [
            entry.name
            for entry in problem.states.entries
            if not set(range(entry.start, entry.start + entry.size)) <= covered
        ]
        if missing:
            error_msg = (
                f'SymplecticSolver of order 2 integrates positions and velocities, with dx/dt = v, but '
                f'{", ".join(missing)} are neither. Use RungeKuttaSolver or ScipyODESolver for this system.'
            )
            raise SolverError(error_msg)
        return position_indices, velocity_indices
