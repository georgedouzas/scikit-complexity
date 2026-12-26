"""Write the pure JAX functions that the JAX backend runs and differentiates."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse
from jax.scipy.special import logsumexp

from ...components.laws.terms import RateTerm, UpdateTerm
from ...enums import FormKind
from ...errors import BackendError, ValidationError
from ...types import Array
from .._enums import ReadKind
from ..problems._draw_kernel import DrawKernel
from ..problems._expression_printer import ExpressionPrinter
from ..problems._law_kernel import LawKernel
from ..problems._neighborhood_kernel import _ReductionSchedule
from ..problems._reduction_kernel import ReductionKernel, _Read
from ..problems._reference import Reference

MEMBER_READS = (ReadKind.MEMBER, ReadKind.REDUCED)
UNIFORM_FLOOR = 1e-12


type TracedArray = jax.Array
type TracedFunction = Callable[[object, TracedArray, TracedArray], TracedArray]
type TracedRead = Callable[[TracedArray, TracedArray], TracedArray]
type TracedValues = Callable[[object, TracedArray, TracedArray], list[TracedArray]]


class _JaxKernels:
    """The pure JAX functions of the kernels of a problem.

    `JaxBackend` loads it when it runs. Its static methods write the rate function `f(t, x, p)` of ordinary
    differential equations, or the update of a discrete map, as a pure JAX function of the law kernels, step it with
    `diffrax`, and unroll it over times with `jax.lax.scan`. It lives apart from `JaxBackend`, so only a run on the
    JAX backend imports JAX.

    See Also:
        JaxBackend: Runs the functions that it writes.
    """

    @staticmethod
    def _get_drawn(
        draws: DrawKernel | None,
        form: FormKind | str,
    ) -> Callable[[TracedArray, TracedArray], TracedArray] | None:
        """Return the function that writes the values a key draws after the parameters."""
        if draws is None or not draws.size:
            return None
        if draws.sampled or draws.orders or form != FormKind.DISCRETE:
            error_msg = (
                'Differentiable runs draw uniform and normal values of maps, and the system draws from scipy.stats '
                'distributions, in random orders, or in ordinary differential equations, which have no JAX form.'
            )
            raise BackendError(error_msg)
        offset, normal = draws.offset, jnp.asarray(draws.normal)
        size = int(draws.normal.size)

        def extend(p: TracedArray, key: TracedArray) -> TracedArray:
            uniform_key, normal_key = jax.random.split(key)
            uniforms = jax.random.uniform(uniform_key, (size,), minval=UNIFORM_FLOOR)
            values = jnp.where(normal, jax.random.normal(normal_key, (size,)), uniforms)
            return jnp.concatenate([jnp.atleast_1d(p)[:offset], values])

        return extend

    @staticmethod
    def _get_reader(reference: Reference, owner: str) -> TracedRead:
        """Return the function that reads one symbol of a law kernel."""
        is_state, source = reference.is_state, reference.source
        if source is ReadKind.SINGLE or (source is ReadKind.REDUCED and reference.entry.members is None):
            index = reference.index
            return lambda x, q: (x if is_state else q)[index]
        if source in MEMBER_READS:
            members = reference.members
            return lambda x, q: (x if is_state else q)[members]
        error_msg = (
            f'A law of {owner} reads {reference.entry.name} as a {source} read, which the JAX backend does not write. '
            'Write the law with reads of its own members, single elements, and reductions over groups.'
        )
        raise BackendError(error_msg)

    @staticmethod
    def _get_values_of(kernel: LawKernel) -> TracedValues:
        """Return the pure function of the values of every output of a law kernel."""
        if kernel.pairs is not None or kernel.has_python_functions:
            error_msg = (
                f'A law of {kernel.owner} runs over pairs or calls a Python function, which the JAX backend does not '
                'write. Write it as a symbolic law of the members of a group.'
            )
            raise BackendError(error_msg)
        arguments = kernel.arguments
        readers = [_JaxKernels._get_reader(kernel.references[item], kernel.owner) for item in arguments]
        printer = ExpressionPrinter('jax', time=kernel.time, compiled=True).prepare(arguments)
        function = ExpressionPrinter._get_function_of(printer.apply([item.expression for item in kernel.outputs]).code_)
        rows = kernel.rows

        def values(t: object, x: TracedArray, q: TracedArray) -> list[TracedArray]:
            computed = function(t, *[read(x, q) for read in readers])
            return [jnp.broadcast_to(jnp.asarray(value, dtype=float), (rows,)) for value in computed]

        return values

    @staticmethod
    def _get_target_of(target: Reference | None, owner: str) -> Reference:
        """Return the target of an output."""
        if target is None or target.source not in {ReadKind.MEMBER, ReadKind.SINGLE}:
            error_msg = (
                f'A law of {owner} writes through a table or to no target, which the JAX backend does not write.'
            )
            raise BackendError(error_msg)
        return target

    @staticmethod
    def _get_adding(kernels: list[LawKernel], size: int) -> TracedFunction:
        """Return the pure function that sums the outputs of kernels into a zero vector."""
        parts = [
            (
                _JaxKernels._get_values_of(kernel),
                [_JaxKernels._get_target_of(item.target, kernel.owner) for item in kernel.outputs],
            )
            for kernel in kernels
        ]

        def evaluate(t: object, x: TracedArray, q: TracedArray) -> TracedArray:
            output = jnp.zeros(size)
            for values, targets in parts:
                for target, value in zip(targets, values(t, x, q), strict=True):
                    if target.source is ReadKind.SINGLE:
                        output = output.at[target.index].add(value.sum())
                    else:
                        output = output.at[target.members].add(value)
            return output

        return evaluate

    @staticmethod
    def _get_assigning(kernels: list[LawKernel]) -> TracedFunction:
        """Return the pure function that sets the outputs of kernels on the state."""
        parts = []
        for kernel in kernels:
            if any(item.reduce is not None for item in kernel.outputs):
                error_msg = f'A law of {kernel.owner} reduces over rows, which the JAX backend does not write.'
                raise BackendError(error_msg)
            targets = [_JaxKernels._get_target_of(item.target, kernel.owner) for item in kernel.outputs]
            parts.append((_JaxKernels._get_values_of(kernel), targets, [item.combined for item in kernel.outputs]))

        def evaluate(t: object, x: TracedArray, q: TracedArray) -> TracedArray:
            output = x
            for values, targets, combined in parts:
                for target, computed, adds in zip(targets, values(t, x, q), combined, strict=True):
                    single = target.source is ReadKind.SINGLE
                    where, value = (target.index, computed[0]) if single else (target.members, computed)
                    output = output.at[where].add(value - x[where]) if adds else output.at[where].set(value)
            return output

        return evaluate

    @staticmethod
    def _get_weight_matrix(weights: scipy.sparse.csr_array | _Read) -> Callable[[TracedArray, TracedArray], object]:
        """Return the function that gives the weight matrix of a reduction."""
        if isinstance(weights, _Read) and weights.entry is not None:
            is_state, index, shape = weights.is_state, weights.index, weights.entry.shape
            return lambda x, q: (x if is_state else q)[index].reshape(shape)
        matrix = np.asarray(scipy.sparse.csr_array(weights).toarray())
        return lambda x, q: matrix

    @staticmethod
    def _get_reduction_step(reduction: object) -> TracedFunction:
        """Return the pure function that writes one reduction into the parameters."""
        if not isinstance(reduction, ReductionKernel):
            error_msg = (
                'The laws reduce over neighbourhoods, which the JAX backend does not write. Reduce over groups, or '
                'write terms that factor into a part of the member and a part of the other member.'
            )
            raise BackendError(error_msg)
        symbols = reduction.symbols
        reads = [(reduction.reads[item].is_state, reduction.reads[item].index) for item in symbols]
        printer = ExpressionPrinter('jax', time=reduction.time, compiled=True).prepare(symbols)
        condition = reduction.condition if reduction.condition is not None else 1
        function = ExpressionPrinter._get_function_of(printer.apply([reduction.argument, condition]).code_)
        kind, size, entry = reduction.kind, reduction.size, reduction.entry
        matrix = _JaxKernels._get_weight_matrix(reduction.weights) if reduction.weights is not None else None

        def step(t: object, x: TracedArray, q: TracedArray) -> TracedArray:
            argument, selected = function(t, *[(x if is_state else q)[index] for is_state, index in reads])
            argument = jnp.broadcast_to(jnp.asarray(argument, dtype=float), (size,))
            selected = jnp.broadcast_to(jnp.asarray(selected, dtype=bool), (size,))
            if matrix is None:
                return q.at[entry.start].set(_JaxKernels.get_reduced(kind, argument, selected))
            weighted = jnp.asarray(matrix(x, q)) @ jnp.where(selected, argument, 0.0)
            if kind == 'mean':
                weighted = weighted / jnp.maximum(selected.sum(), 1)
            return q.at[entry.indices].set(weighted)

        return step

    @staticmethod
    def _get_extending(function: TracedFunction, reductions: _ReductionSchedule | None) -> TracedFunction:
        """Return a pure function of the parameter vector that evaluates the reductions."""
        if reductions is None or not reductions.steps:
            return function
        steps = [_JaxKernels._get_reduction_step(item) for item in reductions.steps]
        extent, parameters = reductions.extent, reductions.parameters

        def extended(t: object, x: TracedArray, p: TracedArray) -> TracedArray:
            given = min(p.shape[0], parameters)
            q = jnp.zeros(extent).at[:given].set(p[:given])
            for step in steps:
                q = step(t, x, q)
            return function(t, x, q)

        return extended

    @staticmethod
    def get_reduced(kind: str, argument: TracedArray, condition: TracedArray) -> TracedArray:
        """Return the reduction of the selected members of a group.

        Args:
            kind:
                The reduction, one of `sum`, `mean`, `max`, `min`, `var`, `logsumexp`, or `count`.

            argument:
                The values of the members.

            condition:
                Whether each member is selected.

        Returns:
            reduced:
                The reduction, 0 when no member is selected.

        Raises:
            BackendError:
                The reduction has no JAX form.
        """
        count = condition.sum()
        if kind == 'count':
            return count.astype(float)
        if kind in {'max', 'min'}:
            fill = -jnp.inf if kind == 'max' else jnp.inf
            extreme = jnp.max if kind == 'max' else jnp.min
            return jnp.where(count > 0, extreme(jnp.where(condition, argument, fill)), 0.0)
        total = jnp.where(condition, argument, 0.0).sum()
        if kind == 'sum':
            return total
        mean = total / jnp.maximum(count, 1)
        if kind == 'mean':
            return mean
        if kind == 'var':
            return jnp.where(condition, (argument - mean) ** 2, 0.0).sum() / jnp.maximum(count, 1)
        if kind == 'logsumexp':
            return logsumexp(argument, b=condition)
        error_msg = f'The reduction {kind!r} has no JAX form. Use sum, mean, max, min, var, logsumexp, or count.'
        raise BackendError(error_msg)

    @staticmethod
    def get_traced(
        form: FormKind | str,
        kernels: Mapping[type, list[LawKernel]],
        size: int,
        reductions: _ReductionSchedule | None,
    ) -> TracedFunction:
        """Return the pure function of the kernels of a problem, its drift or its update.

        Args:
            form:
                The form of the problem, ordinary differential equations or a discrete map.

            kernels:
                The law kernels of the problem by law kind.

            size:
                The size of the state vector.

            reductions:
                The reductions over groups that the function writes into the parameters first, or `None`.

        Returns:
            traced:
                The pure function `f(t, x, p)`.
        """
        if form == FormKind.ODE:
            return _JaxKernels._get_extending(_JaxKernels._get_adding(kernels.get(RateTerm, []), size), reductions)
        return _JaxKernels._get_extending(_JaxKernels._get_assigning(kernels.get(UpdateTerm, [])), reductions)

    @staticmethod
    def get_forward(function: TracedFunction) -> Callable[[float, Array, Array], Array]:
        """Return the function on NumPy arrays that runs a pure function compiled by JAX.

        Args:
            function:
                The pure function `f(t, x, p)`.

        Returns:
            forward:
                The function that runs it in double precision on NumPy arrays.
        """
        compiled = jax.jit(function)

        def forward(t: float, x: Array, p: Array) -> Array:
            with jax.enable_x64(True):
                return np.asarray(compiled(jnp.asarray(t), jnp.asarray(x), jnp.asarray(p)))

        return forward

    @staticmethod
    def advance(
        function: TracedFunction,
        t: TracedArray,
        t1: TracedArray,
        x: TracedArray,
        p: TracedArray,
        *,
        form: FormKind | str,
        throw: bool = True,
    ) -> TracedArray:
        """Return the state after one step of a pure function, traced by JAX.

        Args:
            function:
                The pure function `f(t, x, p)`.

            t:
                The time of the state.

            t1:
                The time after the step.

            x:
                The state.

            p:
                The parameter vector.

            form:
                The form of the function, a discrete map or ordinary differential equations.

            throw:
                Whether a failed solve raises an error, or else gives states that are not finite.

        Returns:
            state:
                The state at `t1`.
        """
        if form == FormKind.DISCRETE:
            return function(t, x, p)
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(function),
            diffrax.Tsit5(),
            t0=t,
            t1=t1,
            dt0=None,
            y0=x,
            args=p,
            saveat=diffrax.SaveAt(t1=True),
            stepsize_controller=diffrax.PIDController(rtol=1e-10, atol=1e-10),
            adjoint=diffrax.RecursiveCheckpointAdjoint(),
            max_steps=100000,
            throw=throw,
        )
        if throw:
            return solution.ys[-1]
        return jnp.where(solution.result == diffrax.RESULTS.successful, solution.ys[-1], jnp.nan)

    @staticmethod
    def unroll(
        function: TracedFunction,
        form: FormKind | str,
        times: Array,
        *,
        throw: bool = True,
        draws: DrawKernel | None = None,
    ) -> Callable[..., TracedArray]:
        """Return the pure function from an initial state and parameters to states.

        The states are those at the given times.

        Args:
            function:
                The pure function `f(t, x, p)`.

            form:
                The form of the function, a discrete map or ordinary differential equations.

            times:
                The increasing times, at least 0, whole numbers for a map.

            throw:
                Whether a failed solve raises an error, or else gives states that are not finite.

            draws:
                The draw kernel of a map that draws, or `None`.

        Returns:
            run:
                The function `run(x0, p, key=None)` that returns one row of states per time.
        """
        times = np.asarray(times, dtype=float)
        if form == FormKind.DISCRETE:
            steps = np.arange(round(float(times.max()))) if times.size else np.arange(0)
            starts, ends, indices = steps.astype(float), steps + 1.0, np.rint(times).astype(int)
        else:
            ends = np.unique(times[times > 0])
            starts = np.concatenate([[0.0], ends[:-1]])
            indices = np.searchsorted(np.concatenate([[0.0], ends]), times)
        drawn = _JaxKernels._get_drawn(draws, form)

        def run(x0: TracedArray, p: TracedArray, key: TracedArray | None = None) -> TracedArray:
            if drawn is None:
                keys = jnp.zeros(starts.size)
            elif key is None:
                error_msg = 'The map draws at every step, so its run takes a JAX key, `run(x0, p, key)`.'
                raise ValidationError(error_msg)
            else:
                keys = jax.random.split(key, starts.size)

            def body(x: TracedArray, item: tuple[TracedArray, ...]) -> tuple[TracedArray, TracedArray]:
                t, t1, step_key = item
                q = p if drawn is None else drawn(p, step_key)
                following = _JaxKernels.advance(function, t, t1, x, q, form=form, throw=throw)
                return following, following

            scanned = jax.lax.scan(body, x0, (jnp.asarray(starts), jnp.asarray(ends), keys))[1]
            states = jnp.concatenate([x0[None, :], scanned])
            return states[jnp.asarray(indices)]

        return run
