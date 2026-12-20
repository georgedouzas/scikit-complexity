"""Encounter law lowered to sparse contractions of densities on activity grids."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numba
import numpy as np
from sage.all__sagemath_symbolics import Expression

from ...types import AnyArray, Array, Indices
from ._base import BaseKernel
from ._expression_printer import ExpressionPrinter
from ._run_state import RunState


@dataclass(frozen=True)
class _TableValues:
    """A record of the values of chosen entries of a table at a parameter vector.

    The table holds numbers or parameter expressions.

    Args:
        table:
            The table, a float array or an object array of Sage expressions.

        positions:
            The indices of the selected entries, one array per dimension.

        parameters:
            The flat index in the parameter vector of every parameter symbol the selected entries read.

        time:
            The time symbol.
    """

    table: AnyArray
    positions: tuple[Indices, ...]
    parameters: Mapping[Expression, int]
    time: Expression


@numba.njit(cache=True)
def _fused_gain(entries: Indices, weights: Array, f: Array, g: Array, size: int) -> Array:  # pragma: no cover
    """Return the gain of every outcome activity in one fused loop."""
    gain = np.zeros(size)
    for entry in range(weights.size):
        gain[entries[2, entry]] += weights[entry] * f[entries[0, entry]] * g[entries[1, entry]]
    return gain


class EncounterKernel(BaseKernel):
    """A kernel of encounters between the classes of densities, as sparse sums.

    When members of one class meet members of another at a rate and may leave in a new class, such as two agents of
    opinions `h` and `k` who meet and one of them takes opinion `i`, the change of every density is a sum over the pairs
    of classes weighted by the rates and the outcome probabilities. The kernel computes these sums over the nonzero
    outcomes only, which particle solvers also sample. It moves opinions in a population, wealth between traders, and
    the speeds of particles in a gas.

    Read more in the user guide, under Extend the library.

    Args:
        owner:
            The path of the component that returns the law.

        kind:
            `'transition'` for a conservative encounter, or `'bilinear'` for a gain or a loss at a signed rate.

        candidate:
            The flat state indices of the candidate density, one per activity.

        field:
            The flat state indices of the field density.

        test:
            The flat state indices of the test density, which gains the particles.

        rate:
            The values of the encounter rate `eta[h, k]` of every candidate and field activity, flattened by row.

        entries:
            The candidate, field, and outcome activities of the nonzero outcome probabilities.

        probabilities:
            The values of the nonzero outcome probabilities.

        fused:
            Whether the gain runs in one fused loop compiled with Numba, rather than in NumPy.

        positions:
            The number of positions of a phase space, each with its own encounters over the classes, or 1.

    Attributes:
        values_:
            The contribution of the encounter to the rate of every state at the last run.

    See Also:
        _BilinearLaw: The law an encounter comes from.
        Problem: The problem that holds encounters.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.components.laws.utils import bilinear
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.systems import System
        >>> moves = np.full((3, 3, 3), 1 / 3)
        >>> mixing = Interaction('mixing', roles={'target': 'opinions'},
        ...     laws=lambda s: [RateLaw(s.target.x, bilinear(1.0, moves, s.target.x, s.target.x, conserved=True))])
        >>> opinions = Element('opinions', values={'x': [0.2, 0.5, 0.3]}, space=LatticeSpace(3))
        >>> system = System(elements=[opinions], interactions=[mixing])
        >>> kernel = system.prepare().simulate(horizon=0).problem.encounters[0]
        >>> type(kernel).__name__, kernel.kind
        ('EncounterKernel', 'transition')
    """

    values_: Array

    def __init__(
        self,
        owner: str,
        kind: str,
        candidate: Indices,
        field: Indices,
        test: Indices,
        *,
        rate: _TableValues,
        entries: tuple[Indices, Indices, Indices],
        probabilities: _TableValues,
        fused: bool = False,
        positions: int = 1,
    ) -> None:
        self.owner = owner
        self.kind = kind
        self.candidate = candidate
        self.field = field
        self.test = test
        self.rate = rate
        self.entries = entries
        self.probabilities = probabilities
        self.fused = fused
        self.positions = positions

    @functools.cached_property
    def _functions(self) -> dict[int, Callable[..., object]]:
        """NumPy functions of the selected entries of the tables of expressions."""
        return {}

    def _get_values(self, table: _TableValues, p: Array) -> Array:
        """Return the values of the selected entries of a table at a parameter vector."""
        values = table.table
        selected = values[table.positions] if values.ndim else np.full(table.positions[0].size, values[()])
        if selected.dtype != object:
            return np.asarray(selected, dtype=float)
        symbols = sorted(table.parameters, key=str)
        if id(table) not in self._functions:
            printer = ExpressionPrinter(time=table.time, compiled=True).prepare(symbols)
            self._functions[id(table)] = ExpressionPrinter._get_function_of(printer.apply(list(selected)).code_)
        indices = np.asarray([table.parameters[item] for item in symbols], dtype=np.intp)
        computed = self._functions[id(table)](0.0, *(float(value) for value in p[indices]))
        return np.asarray(ExpressionPrinter._get_values_of(computed), dtype=float)

    def _get_field_shape(self) -> tuple[int, int]:
        """Return the number of candidate classes and of field classes."""
        return self.candidate.size // self.positions, max(self.field.size // self.positions, 1)

    def _get_densities(self, x: Array) -> tuple[Array, Array]:
        """Return the candidate and the field density with one row per position."""
        candidates, fields = self._get_field_shape()
        f = np.reshape(x[self.candidate], (self.positions, candidates))
        return f, (
            np.reshape(x[self.field], (self.positions, fields)) if self.field.size else np.ones((self.positions, 1))
        )

    def get_rate_matrix(self, p: Array) -> Array:
        """Return the encounter rate of every candidate activity with every field activity.

        Args:
            p:
                The parameter vector.

        Returns:
            rates:
                The matrix `eta[h, k]`.
        """
        return self._get_values(self.rate, p).reshape(*self._get_field_shape())

    def get_weights(self, p: Array) -> Array:
        """Return the rate times the outcome probability of every nonzero entry.

        The value is `eta[h, k] A[h, k, i]`.

        Args:
            p:
                The parameter vector.

        Returns:
            weights:
                One weight per entry.
        """
        candidates, fields, _ = self.entries
        return self.get_rate_matrix(p)[candidates, fields] * self._get_values(self.probabilities, p)

    def _get_gain(self, x: Array, p: Array) -> Array:
        """Return the rate at which every test activity gains particles."""
        candidates, fields, outcomes = self.entries
        weights = self.get_weights(p)
        if self.fused and self.positions == 1 and self.field.size:
            return _fused_gain(np.stack(self.entries), weights, x[self.candidate], x[self.field], self.test.size)
        f, g = self._get_densities(x)
        classes = self.test.size // self.positions
        places = np.arange(self.positions)[:, None] * classes + outcomes
        gained = weights * f[:, candidates] * g[:, fields]
        return np.bincount(places.ravel(), gained.ravel(), minlength=self.test.size)

    def _get_loss(self, x: Array, p: Array) -> Array:
        """Return the rate at which every candidate activity loses particles."""
        f, g = self._get_densities(x)
        return (f * (g @ self.get_rate_matrix(p).T)).ravel()

    def _apply(self, inputs: RunState | None) -> None:
        """Set the contribution of the encounter to the rate of every state.

        It is zero outside its densities.
        """
        state = self._get_state_of(inputs)
        x, p = state.x, state.p
        rates = np.zeros(x.size)
        if self.kind == 'transition':
            rates[self.candidate] -= self._get_loss(x, p)
        rates[self.test] += self._get_gain(x, p)
        self.values_ = rates
