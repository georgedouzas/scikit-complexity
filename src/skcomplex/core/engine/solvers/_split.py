"""Steppers that treat the linear part of the rates of fields apart."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import ClassVar

import networkx as nx
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.linalg import SuperLU, splu

from ..._tags import SolverTags, Tags
from ...components.spaces import CellComplexSpace, LatticeNeighborhood, LatticeSpace, NetworkSpace
from ...errors import SolverError
from ...types import Array, ComplexArray
from .._utils import symbol
from ..compile._field_lowering import FieldLowering
from ..problems import Problem
from ..problems._expression_printer import ExpressionPrinter
from ..problems._field_element import _FieldElement
from ..problems._law_kernel import LATTICE_BOUNDARIES
from ..problems._linear_term import LinearTerm
from ..problems._reference import Reference
from ..problems._steps import step_count
from ..types import SpectralBlock
from ._solver import Solver

TIME = symbol('t')
CONTOUR_POINTS = 64


class SplitSolver(Solver):
    """A solver that steps the linear part of the rates of fields on its own.

    The rates of a field split into a linear part `L`, such as the diffusion `D ∇²u` of heat, and the rest `N`, such as
    a reaction. The linear part is held as a small matrix per Fourier mode for spectral fields and as one sparse matrix
    over all states for the other fields, so a large step stays stable where an explicit step would blow up. The scheme
    is the `method`:

    - `'imex-euler'`, of order 1, solves `(I - h L) x_{n+1} = x_n + h N(x_n)`. It is a stable first try on a stiff
      field.
    - `'imex2'`, of order 2, solves `(I - h L / 2) x_{n+1} = (I + h L / 2) x_n + h (3 N_n - N_{n-1}) / 2`, the
      trapezoidal rule for `L` and a guess of `N` from the last two steps. It starts with one Crank-Nicolson step, and a
      call that does not go on from the time and state of the last call starts again.
    - `'crank-nicolson'` predicts a trapezoidal step with `N` at the start of the step and corrects it with `N`
      averaged over the start and the predicted end, so it is of order 2.
    - `'etdrk4'` solves the linear part of a spectral field exactly per Fourier mode and steps the rest with the
      exponential time differencing of Cox and Matthews of order 4, with the weights computed by contour integrals as
      Kassam and Trefethen propose. Linked states of a field use a small matrix exponential per mode, and states
      outside spectral fields take classical Runge-Kutta steps.

    It solves heat flow, the patterns of reaction and diffusion, such as Gray-Scott and Swift-Hohenberg, and option
    prices.

    Read more in the user guide, under Solvers.

    Args:
        method:
            The scheme, `'imex-euler'`, `'imex2'`, `'crank-nicolson'`, or `'etdrk4'`.

        dt:
            The largest internal time step.

    Attributes:
        sparse_:
            The sparse matrix of the linear terms outside spectral fields, or `None` without them.

        blocks_:
            The spectral blocks.

    See Also:
        ScipyODESolver: Steps stiff fields with the implicit methods of SciPy.

    Examples:
        >>> from skcomplex.core.engine.solvers import SplitSolver
        >>> from skcomplex.systems.physics.heat import HeatDiffusionSystem
        >>> for method in ('imex-euler', 'imex2', 'crank-nicolson'):
        ...     system = HeatDiffusionSystem((16, 16), solver=SplitSolver(method=method, dt=0.5)).prepare()
        ...     u = system.simulate(until=2).get_values('plate.u')
        ...     print(round(float(u[0].sum()), 6), round(float(u[-1].sum()), 6))
        16.0 16.0
        16.0 16.0
        16.0 16.0
        >>> from skcomplex.systems.physics.pattern_formation import SwiftHohenbergSystem
        >>> system = SwiftHohenbergSystem(shape=(32, 32), solver=SplitSolver(method='etdrk4', dt=0.25)).prepare()
        >>> system.simulate(until=1, dt=1).get_values('cells.u').shape
        (2, 1024)
    """

    _methods: ClassVar[Mapping[str, Mapping[str, object]]] = {
        'imex-euler': {},
        'imex2': {},
        'crank-nicolson': {},
        'etdrk4': {},
    }

    def __init__(
        self,
        method: str = 'imex-euler',
        dt: float = 0.01,
    ) -> None:
        self.method = method
        self.dt = dt

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'ordinary differential equations',
                time=frozenset({'continuous'}),
                law_forms=frozenset({'boundary', 'linear program', 'rate'}),
                orders=frozenset({'integer'}),
                implicit=True,
            ),
        )

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the stepper and check that the problem has linear terms to treat apart.

        Args:
            context:
                The compiled problem.

        Raises:
            SolverError:
                The problem is not an ODE, has no linear terms of fields, or has delays or events.
        """
        super()._prepare(context)
        problem = self.problem_
        if not problem.linear:
            error_msg = (
                f'{type(self).__name__} splits the rates of fields into linear and nonlinear parts, but the problem '
                'has no linear terms with constant coefficients. Use ScipyODESolver or RungeKuttaSolver.'
            )
            raise SolverError(error_msg)
        if problem.delays or problem.events:
            error_msg = (
                f'{type(self).__name__} does not integrate delays or events. Use ScipyODESolver or RungeKuttaSolver.'
            )
            raise SolverError(error_msg)
        self._parameters: Array | None = None
        self._last: tuple[float, Array, float] | None = None

    def _continues(self, t: float, x: Array, h: float) -> bool:
        """Check whether a call continues the time, state, and step of the previous call."""
        if self._last is None:
            return False
        time, state, step = self._last
        tolerance = 1e-9 * max(1.0, abs(t))
        return abs(t - time) <= tolerance and abs(h - step) <= tolerance and np.array_equal(x, state)

    def _forget(self) -> None:
        """Forget the previous remainder, which only `'imex2'` reads.

        The next step then starts the scheme again.
        """
        self._previous: Array | None = None

    def _build_operator(self, p: Array) -> None:
        """Build the linear part for parameter values when they change."""
        if self._parameters is None or not np.array_equal(p, self._parameters):
            groups: dict[int, list[tuple[LinearTerm, complex]]] = {}
            triplets: list[tuple[Reference, Reference, csr_matrix]] = []
            for term in self.problem_.linear:
                coefficient = self._get_coefficient(term, p)
                if term.place.discretization != 'spectral':
                    triplets.append((term.target, term.source, self._get_term_matrix(term, coefficient)))
                elif not np.ndim(coefficient) or np.ptp(coefficient) == 0:
                    groups.setdefault(id(term.place), []).append((term, complex(np.ravel(coefficient)[0])))
            self.sparse_ = self._get_sparse(triplets, self.problem_)
            self.blocks_ = [self._get_spectral_block(terms) for terms in groups.values()]
            self._inverses: dict[float, tuple[SuperLU | None, list[ComplexArray]]] = {}
            self._parameters = p.copy()
            self._check_built(p)

    def _check_built(self, p: Array) -> None:
        """Forget the steps and the coefficients of the old linear part, and check the new one for `'etdrk4'`.

        Raises:
            SolverError:
                The method `'etdrk4'` finds a linear part outside spectral fields.
        """
        del p
        if self.method == 'imex2':
            self._forget()
        if self.method == 'etdrk4' and self.sparse_ is not None:
            error_msg = (
                "SplitSolver(method='etdrk4') needs the linear part on spectral fields. Use the method 'imex2' or "
                "'crank-nicolson'."
            )
            raise SolverError(error_msg)
        self._coefficients: dict[float, list[list[ComplexArray]]] = {}

    def _get_remainder(self, t: float, x: Array, p: Array) -> Array:
        """Return the nonlinear remainder of the rates, the rates minus their linear part."""
        return self._get_drift()(t, x, p) - self._get_linear(x)

    def _get_linear(self, x: Array) -> Array:
        """Return the linear part of the rates at a state vector.

        Args:
            x:
                The state vector.

        Returns:
            values:
                The linear part of the rates.
        """
        out = np.zeros(self.problem_.states.size)
        if self.sparse_ is not None:
            out += self.sparse_ @ x
        for block in self.blocks_:
            self._apply_block(block, block[2], x, out)
        return out

    def _solve_linear(self, factor: float, rhs: Array) -> Array:
        """Return the solution `y` of `(I - factor L) y = rhs`.

        `L` is the linear part of the rates.

        Args:
            factor:
                The factor of the linear part, such as the step for implicit Euler.

            rhs:
                The right-hand side.

        Returns:
            solution:
                The solution.
        """
        if factor not in self._inverses:
            sparse = None
            if self.sparse_ is not None:
                size = self.problem_.states.size
                sparse = splu((identity(size, format='csc') - factor * self.sparse_).tocsc())
            inverses = [np.linalg.inv(np.eye(matrix.shape[-1]) - factor * matrix) for _, _, matrix in self.blocks_]
            self._inverses[factor] = (sparse, inverses)
        sparse, inverses = self._inverses[factor]
        out = sparse.solve(rhs) if sparse is not None else rhs.copy()
        for block, inverse in zip(self.blocks_, inverses, strict=True):
            self._apply_block(block, inverse, rhs, out)
        return out

    @staticmethod
    def _apply_block(block: SpectralBlock, operator: ComplexArray, x: Array, out: Array) -> None:
        """Write a matrix of every Fourier mode of a spectral block applied to its states.

        The states are those of the block.

        Args:
            block:
                The spectral block.

            operator:
                One matrix per Fourier mode.

            x:
                The state vector the block reads.

            out:
                The vector the block writes its states into.
        """
        dimensions, rows, _ = block
        modes = np.stack([np.fft.rfftn(np.reshape(x[item], dimensions)) for item in rows], axis=-1)
        applied = np.einsum('...ij,...j->...i', operator, modes)
        for index, item in enumerate(rows):
            out[item] = np.fft.irfftn(applied[..., index], s=dimensions, axes=range(len(dimensions))).ravel()

    def _step_imex_euler(self, t: float, x: Array, p: Array, h: float) -> Array:
        """Return the state after one implicit-explicit Euler step."""
        return self._solve_linear(h, x + h * self._get_remainder(t, x, p))

    def _step_imex2(self, t: float, x: Array, p: Array, h: float) -> Array:
        """Return the state after one Crank-Nicolson Adams-Bashforth step."""
        remainder = self._get_remainder(t, x, p)
        extrapolated = remainder if self._previous is None else 1.5 * remainder - 0.5 * self._previous
        self._previous = remainder
        return self._solve_linear(h / 2, x + h / 2 * self._get_linear(x) + h * extrapolated)

    def _step_crank_nicolson(self, t: float, x: Array, p: Array, h: float) -> Array:
        """Return the state after one Crank-Nicolson step with a predicted remainder."""
        explicit = x + h / 2 * self._get_linear(x)
        start = self._get_remainder(t, x, p)
        predicted = self._solve_linear(h / 2, explicit + h * start)
        average = (start + self._get_remainder(t + h, predicted, p)) / 2
        return self._solve_linear(h / 2, explicit + h * average)

    def _get_matrices(self, h: float) -> list[list[ComplexArray]]:
        """Return the six ETDRK4 matrices of every block for a step."""
        if h not in self._coefficients:
            blocks = []
            for _, _, matrix in self.blocks_:
                values, vectors = np.linalg.eig(h * matrix)
                inverse = np.linalg.inv(vectors)
                blocks.append(
                    [np.einsum('...ij,...j,...jk->...ik', vectors, item, inverse) for item in self._get_phi(values, h)],
                )
            self._coefficients[h] = blocks
        return self._coefficients[h]

    def _map(self, index: int, h: float, x: Array) -> Array:
        """Return one of the six ETDRK4 maps applied to a state vector.

        Outside blocks, the map takes its L = 0 limit.
        """
        scalars = [1.0, 1.0, h / 2, h / 6, h / 6, h / 6]
        out = scalars[index] * x
        for block, matrices in zip(self.blocks_, self._get_matrices(h), strict=True):
            self._apply_block(block, matrices[index], x, out)
        return out

    def _step_etdrk4(self, t: float, x: Array, p: Array, h: float) -> Array:
        """Return the state after one ETDRK4 step."""
        n_x = self._get_remainder(t, x, p)
        half = self._map(1, h, x)
        a = half + self._map(2, h, n_x)
        n_a = self._get_remainder(t + h / 2, a, p)
        b = half + self._map(2, h, n_a)
        n_b = self._get_remainder(t + h / 2, b, p)
        c = self._map(1, h, a) + self._map(2, h, 2 * n_b - n_x)
        n_c = self._get_remainder(t + h, c, p)
        return self._map(0, h, x) + self._map(3, h, n_x) + 2 * self._map(4, h, n_a + n_b) + self._map(5, h, n_c)

    def _step(self, t: float, x: Array, p: Array, h: float) -> Array:
        """Return the state after one step of the method."""
        if self.method == 'imex2':
            return self._step_imex2(t, x, p, h)
        if self.method == 'crank-nicolson':
            return self._step_crank_nicolson(t, x, p, h)
        if self.method == 'etdrk4':
            return self._step_etdrk4(t, x, p, h)
        return self._step_imex_euler(t, x, p, h)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Integrate from time `t` to time `until` in equal steps no longer than `dt`.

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
        if until <= t:
            return x
        self._build_operator(p)
        n_steps = step_count(t, until, self.dt)
        step = (until - t) / n_steps
        if not self._continues(t, x, step):
            self._forget()
        state = x.copy()
        for index in range(n_steps):
            time = t + (index + 1) * step
            following = self._step(t + index * step, state, p, step)
            state = self._get_bounded(time, following, p)
            if not np.array_equal(state, following):
                self._forget()
        self._last = (until, state.copy(), step)
        return state

    @staticmethod
    def _get_lattice_operator(name: str, axis: int, place: _FieldElement, reference: Reference) -> csr_matrix:
        """Return the stencil matrix of a finite-difference operator on a field state.

        Its boundary values are left out.
        """
        space = place.space
        size = place.size_
        kind, _ = place._get_boundary(reference.entry.name.rpartition('.')[2])
        if isinstance(space, NetworkSpace):
            adjacency = csr_matrix(nx.to_scipy_sparse_array(space.graph, nodelist=list(space.graph.nodes), weight=None))
            if name != 'laplacian':
                error_msg = f'Only Laplacians act on fields on networks, but a term takes the {name}.'
                raise SolverError(error_msg)
            return adjacency - diags(np.asarray(adjacency.sum(axis=1)).ravel())
        if not isinstance(space, LatticeSpace):
            error_msg = f'Finite-difference fields live on lattices or networks, not on a {type(space).__name__}.'
            raise SolverError(error_msg)
        shape = space.shape_

        def shift(offset: tuple[int, ...]) -> csr_matrix:
            lattice = LatticeSpace(shape, boundary=LATTICE_BOUNDARIES[kind]).prepare()
            table = lattice._get_index_table(LatticeNeighborhood((offset,)))[:, 0]
            inside = table < size
            return csr_matrix((np.ones(inside.sum()), (np.flatnonzero(inside), table[inside])), shape=(size, size))

        units = [tuple(int(other == index) for other in range(space.n_dim_)) for index in range(space.n_dim_)]
        spacings = space.spacings_
        if name == 'laplacian':
            total = csr_matrix((size, size))
            for unit, step in zip(units, spacings, strict=True):
                total = total + (shift(unit) + shift(tuple(-item for item in unit)) - 2 * identity(size)) / step**2
            return total
        if name == 'partial':
            unit = units[axis]
            return (shift(unit) - shift(tuple(-item for item in unit))) / (2 * spacings[axis])
        error_msg = f'The {name} of a finite-difference field has no stencil. Use a spectral field.'
        raise SolverError(error_msg)

    @staticmethod
    def _get_term_matrix(term: LinearTerm, coefficient: float | Array) -> csr_matrix:
        """Return the sparse matrix of a linear term of a field.

        The field is a finite-difference or finite element field.
        """
        place = term.place
        matrix = identity(place.size_, format='csr')
        for name, axis in reversed(term.chain):
            operator = (
                SplitSolver._get_mesh_operator(place.space, name)
                if isinstance(place.space, CellComplexSpace) and place.space._is_mesh()
                else SplitSolver._get_lattice_operator(name, axis, place, term.source)
            )
            matrix = operator @ matrix
        return diags(np.broadcast_to(np.asarray(coefficient, dtype=float), place.size_)) @ matrix

    @staticmethod
    def _get_sparse(
        triplets: list[tuple[Reference, Reference, csr_matrix]],
        problem: Problem,
    ) -> csr_matrix | None:
        """Return the sparse matrix of linear terms over the whole state vector.

        Rows of fixed nodes are left out.
        """
        if not triplets:
            return None
        size = problem.states.size
        rows, columns, values = [], [], []
        for target, source, matrix in triplets:
            block = matrix.tocoo()
            rows.append(SplitSolver._get_rows(target)[block.row])
            columns.append(SplitSolver._get_rows(source)[block.col])
            values.append(block.data)
        sparse = csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(size, size),
        )
        if problem.constrained.size:
            keep = np.ones(size)
            keep[problem.constrained] = 0.0
            sparse = diags(keep) @ sparse
        return sparse

    @staticmethod
    def _get_spectral_block(terms: list[tuple[LinearTerm, complex]]) -> SpectralBlock:
        """Return the Fourier block of the linear terms of one spectral field.

        The terms are those of the states of the field.
        """
        place = terms[0][0].place
        states: dict[tuple[str, int], Reference] = {}
        for term, _ in terms:
            for reference in (term.target, term.source):
                states.setdefault((reference.entry.name, reference.column), reference)
        order = {key: index for index, key in enumerate(states)}
        space = place.space
        if not isinstance(space, LatticeSpace):
            error_msg = f'Spectral fields live on lattices, not on a {type(space).__name__}.'
            raise SolverError(error_msg)
        dimensions, spacings = space.shape_, space.spacings_
        matrix = np.zeros((*np.fft.rfftn(np.zeros(dimensions)).shape, len(states), len(states)), dtype=complex)
        for term, coefficient in terms:
            multiplier: complex | ComplexArray = 1.0
            for name, axis in term.chain:
                multiplier = multiplier * FieldLowering._get_spectral_multiplier(name, axis, dimensions, spacings)
            target = order[(term.target.entry.name, term.target.column)]
            source = order[(term.source.entry.name, term.source.column)]
            matrix[..., target, source] += coefficient * multiplier
        return dimensions, [SplitSolver._get_rows(reference) for reference in states.values()], matrix

    @staticmethod
    def _get_mesh_operator(space: CellComplexSpace, name: str) -> csr_matrix:
        """Return the finite element Laplacian of a mesh."""
        if name != 'laplacian':
            error_msg = f'Only Laplacians act on finite element fields, but a term takes the {name}.'
            raise SolverError(error_msg)
        return FieldLowering._get_mesh_laplacian(space)

    @staticmethod
    def _get_coefficient(term: LinearTerm, p: Array) -> float | Array:
        """Return the value of a linear term's coefficient.

        It is a number or one value per member.
        """
        symbols = sorted(term.references, key=str)
        values = []
        for item in symbols:
            reference = term.references[item]
            column = reference.entry.get_view(p)[:, reference.column]
            values.append(float(column[0]) if reference.entry.members is None else column)
        function = ExpressionPrinter(time=TIME, compiled=True).prepare(symbols).run([term.coefficient]).code_
        if not callable(function):
            error_msg = f'The printer returned a {type(function).__name__}, not a compiled function.'
            raise TypeError(error_msg)
        coefficients = function(0.0, *values)
        if not isinstance(coefficients, list):
            error_msg = f'The compiled function returned a {type(coefficients).__name__}, not a list of values.'
            raise TypeError(error_msg)
        coefficient = np.asarray(coefficients[0], dtype=float)
        return float(coefficient) if coefficient.ndim == 0 else coefficient

    @staticmethod
    def _get_phi(z: ComplexArray, h: float) -> list[ComplexArray]:
        """Return `e^z`, `e^(z/2)`, and the coefficients `Q`, `f1`, `f2`, `f3` of ETDRK4.

        They are computed by contour integrals. The integrals average over a full circle of radius 1 around every
        eigenvalue, which avoids the cancellation of the formulas near zero for complex eigenvalues as well as real
        ones.
        """
        roots = np.exp(2j * np.pi * (np.arange(1, CONTOUR_POINTS + 1) - 0.5) / CONTOUR_POINTS)
        points = z[..., None] + roots
        exponential = np.exp(points)
        q = h * np.mean((np.exp(points / 2) - 1) / points, axis=-1)
        f1 = h * np.mean((-4 - points + exponential * (4 - 3 * points + points**2)) / points**3, axis=-1)
        f2 = h * np.mean((2 + points + exponential * (-2 + points)) / points**3, axis=-1)
        f3 = h * np.mean((-4 - 3 * points - points**2 + exponential * (4 - points)) / points**3, axis=-1)
        return [np.exp(z), np.exp(z / 2), q, f1, f2, f3]

    @staticmethod
    def _get_rows(reference: Reference) -> npt.NDArray[np.intp]:
        """Return the flat state index of a component for every member."""
        return reference.flat_indices
