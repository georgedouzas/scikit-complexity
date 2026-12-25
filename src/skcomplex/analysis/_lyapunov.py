"""Measure chaos with Lyapunov exponents."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numba
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, dirac_delta, sgn

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.backends import JaxBackend
from ..engine.compile._pass_compiler import PassCompiler
from ..engine.problems import BaseProblem, CompositeSystem, Problem
from ..engine.problems._expression_printer import ExpressionPrinter
from ..engine.problems._source_loader import SourceLoader
from ..engine.runtime import TrajectoryResult
from ..enums import FormKind
from ..errors import AnalysisError, SkcomplexError
from ..extras import has_extra, load_extra
from ..types import Array, VectorFunction
from ._base import _composite, _get_kind_params, _read_series, _read_system, _validate_source
from ._stability import _Dynamics
from ._utils import load_module
from .types import DataSource, TangentFunction

KINDS: dict[str, dict[str, object]] = {
    'spectrum': {'n_exponents': None, 'until': None, 'dt': None, 'transient': None, 'parameters': None},
    'largest': {
        'dt': 1.0,
        'dimension': 3,
        'delay': 1,
        'min_separation': None,
        'trajectory_length': 20,
        'skip': 0,
    },
    'master-stability': {
        'coupling': None,
        'alphas': None,
        'until': None,
        'dt': None,
        'transient': None,
        'parameters': None,
    },
}
FUNCTIONS: dict[str, Callable[..., Array]] = {}
DIFFERENCE_STEP = 1e-6


@numba.njit
def _flow_spectrum(
    f: VectorFunction,
    tangent: TangentFunction,
    x: Array,
    p: Array,
    n: int,
    dt: float,
    steps: int,
    skip: int,
) -> Array:
    """Integrate a flow and its tangent vectors with RK4, and average the growth.

    The tangent vectors are re-orthonormalised every step, and `tangent(t, x, p, q)` gives the Jacobian times `q`.
    """
    q = np.eye(x.size)[:, :n].copy()
    sums = np.zeros(n)
    t = 0.0
    for step in range(skip + steps):
        k1 = f(t, x, p)
        l1 = tangent(t, x, p, q)
        k2 = f(t + dt / 2, x + dt / 2 * k1, p)
        l2 = tangent(t + dt / 2, x + dt / 2 * k1, p, q + dt / 2 * l1)
        k3 = f(t + dt / 2, x + dt / 2 * k2, p)
        l3 = tangent(t + dt / 2, x + dt / 2 * k2, p, q + dt / 2 * l2)
        k4 = f(t + dt, x + dt * k3, p)
        l4 = tangent(t + dt, x + dt * k3, p, q + dt * l3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q = q + dt / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
        q, r = np.linalg.qr(q)
        q = np.ascontiguousarray(q)
        if step >= skip:
            sums += np.log(np.abs(np.diag(r)))
        t += dt
    return sums / (steps * dt)


@numba.njit
def _map_spectrum(
    f: VectorFunction,
    tangent: TangentFunction,
    x: Array,
    p: Array,
    n: int,
    steps: int,
    skip: int,
) -> Array:
    """Iterate a map and its tangent vectors, and average the growth.

    The tangent vectors are re-orthonormalised every step, and `tangent(t, x, p, q)` gives the Jacobian times `q`.
    """
    q = np.eye(x.size)[:, :n].copy()
    sums = np.zeros(n)
    for step in range(skip + steps):
        q = tangent(float(step), x, p, q)
        x = f(float(step), x, p)
        q, r = np.linalg.qr(q)
        q = np.ascontiguousarray(q)
        if step >= skip:
            sums += np.log(np.abs(np.diag(r)))
    return sums / steps


@dataclass(frozen=True)
class LyapunovResult:
    """A result of `lyapunov`, the Lyapunov exponents of a system or of series.

    It holds the exponents, the rates at which nearby runs separate along each direction, with the dimension and the
    entropy they give, or the largest exponent of every series, such as `ln 2` for the logistic map at `r = 4`. It
    reports how fast small errors grow in the weather, a double pendulum, and the orbits of asteroids.

    Read more in the user guide, under Analyse.

    Args:
        exponents:
            The exponents of the spectrum in decreasing order, per unit of time for flows and per iteration for maps,
            for `'spectrum'`, the largest exponent per unit time of every series for `'largest'`, or the largest
            transverse exponent at every value of `alphas` for `'master-stability'`.

        kaplan_yorke_dimension:
            The Kaplan-Yorke dimension of the spectrum, with `j` the largest number of exponents whose sum is
            nonnegative, or `None` for the other kinds.

        kolmogorov_sinai_entropy:
            The entropy rate of the dynamics in nats per unit time, the sum of the positive exponents, or `None` for the
            other kinds.

        labels:
            The label of every series of `'largest'`, or `None` for the other kinds.

        alphas:
            The values of the coupling `alpha` of `'master-stability'`, one per exponent, or `None` for the other kinds.

    See Also:
        lyapunov: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.analysis import lyapunov
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> flow = Interaction('flow', roles={'p': 'point'}, params={'sigma': 10.0, 'rho': 28.0, 'beta': 8 / 3},
        ...     laws=lambda s: [DynamicLaw(target=s.p.x, rate=s.sigma * (s.p.y - s.p.x)), DynamicLaw(target=s.p.y,
        ...     rate=s.p.x * (s.rho - s.p.z) - s.p.y), DynamicLaw(target=s.p.z, rate=s.p.x * s.p.y - s.beta * s.p.z)])
        >>> system = System(elements=[Element('point', values={'x': 1.0, 'y': 1.0, 'z': 1.0})], interactions=[flow])
        >>> settings = {'coupling': np.eye(3), 'alphas': [0.0, 2.0]}
        >>> lyapunov(system, kind='master-stability', kind_params=settings).exponents.round(1).tolist()
        [0.9, -1.1]
    """

    exponents: Array
    kaplan_yorke_dimension: float | None = None
    kolmogorov_sinai_entropy: float | None = None
    labels: list[str] | None = None
    alphas: Array | None = None


@carry_tags(
    Tags(
        'analysis',
        analysis_tags=AnalysisTags('system', kinds={'largest': 'series'}, randomness='deterministic'),
        extras=frozenset({'analysis'}),
    ),
)
def lyapunov(
    source: DataSource,
    *,
    kind: str = 'spectrum',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
) -> LyapunovResult:
    """Return the Lyapunov exponents of a system, or the largest exponent of series.

    An exponent is the average rate at which two nearby runs separate, `|δx(t)| ≈ |δx(0)| exp(λ t)`, and a positive
    largest exponent means chaos, such as `ln 2` per step for the logistic map at `r = 4`. The exponents of a system
    come from its equations, and the largest exponent of a series from how fast its close returns drift apart. It
    measures how fast small errors grow in the weather, a double pendulum, and the orbits of asteroids.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The system, its compiled problem, or a trajectory of it for `'spectrum'`, or an array of exponents, and
            the trajectory or the array of series for `'largest'`.

        kind:
            What to return. `'spectrum'` gives the largest `n_exponents` exponents of a flow or a map from the initial
            state of the system. The tangent dynamics use the symbolic Jacobian, in which `abs(u)` has the derivative
            `sign(u)`, and the compiled functions take the parameters as an argument, so a sweep over parameter values
            compiles them once. A group of more than 64 members and a field whose laws apply operators, such as a
            spectral Laplacian, have no written out Jacobian, and their tangent vectors follow the forward derivatives
            of JAX when the system has a JAX form and the extra `learning` is installed, or else central differences of
            the compiled drift or update, run in Python. Tangent vectors are made orthonormal again by QR after every
            step, as in the algorithm of Benettin, and the exponents are the average logarithmic growth of the diagonal
            of `R`. The Kaplan-Yorke dimension and the Kolmogorov-Sinai entropy, by the identity of Pesin the sum of
            the positive exponents, follow from the spectrum, and an array of exponents passes through as the spectrum.
            `'largest'` gives the estimate of Rosenstein of the largest exponent of every series, from the divergence of
            neighbours of its delay embedding. `'master-stability'` gives the master stability function of Pecora and
            Carroll (1998), the largest exponent of the tangent dynamics `J_g - alpha J_h` along the orbit of one
            uncoupled copy of a flow or a map from its initial state, for every `alpha` of `alphas`, with `J_g` the
            Jacobian of the system and `J_h` that of the coupling. In a network of identical copies coupled by `sigma`
            times a Laplacian, `alpha` runs over `sigma` times its nonzero eigenvalues, and synchrony is stable where
            every exponent is negative. The compiled tangent dynamics take `alpha` as a parameter, so a sweep over
            `alphas` compiles them once. Exponents near zero need long runs, since their error falls as one over the
            square root of `until`.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. The spectrum
            reads `n_exponents`, the number of exponents or `None` for all of them, `until`, the time averaged over or
            the number of iterations of a map, `None` for 1000 for flows and 10,000 for maps, `dt`, the fixed step of
            the RK4 integration of flows, `None` for 0.01, `transient`, the time or the number of iterations run before
            averaging, `None` for a tenth of `until`, and `parameters`, values of parameters by dotted path that
            replace the system's values. The largest exponent reads `dt`, the time between samples of a series,
            `dimension` and `delay`, the dimension and the delay in steps of the delay embedding, `min_separation`,
            the fewest steps between neighbours or `None` for the mean period from the spectrum,
            `trajectory_length`, the number of steps over which the divergence of neighbours is followed and fitted,
            and `skip`, the number of first steps of the divergence left out of the fit, while neighbours align with
            the unstable direction. The master stability function reads `until`, `dt`, `transient`, and `parameters`
            as the spectrum does, `alphas`, the values of `alpha`, and `coupling`, the Jacobian `J_h` of the coupling,
            as a square matrix over the state components in the order of the state, as the dotted names of the coupled
            components, which stand for a diagonal matrix with ones on them, or as a function of the state vector that
            returns the matrix. Both are required. A function runs the tangent dynamics in Python.

        variables:
            The variables of a trajectory to read for `'largest'`, or `None` for every scalar series.

    Returns:
        result:
            The spectrum with its dimension and entropy, the largest exponent of every series, or the master stability
            function at every `alpha`.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, a setting is not positive, or the coupling
            or the values of `alpha` of the master stability function are missing or do not fit the state.

        TagError:
            The system of the source is stochastic, since the exponents need a deterministic system.

    See Also:
        embedding: Gives the points made of delayed copies of one series.
        stability: Finds the fixed points of a system and whether they are stable.

    Examples:
        >>> from skcomplex.analysis import lyapunov
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> logistic = Interaction('logistic', roles={'target': 'map'}, params={'r': 4.0}, laws=lambda s: [DynamicLaw(
        ...     target=s.target.x, update=s.r * s.target.x * (1 - s.target.x))])
        >>> system = System(elements=[Element('map', values={'x': 0.2})], interactions=[logistic])
        >>> float(lyapunov(system, kind_params={'until': 20000}).exponents[0].round(2))
        0.69
    """
    _validate_source(lyapunov, source)
    source = _composite(source)
    params = _get_kind_params('lyapunov', kind, kind_params, KINDS)
    dt, dimension, delay = params['dt'], params.get('dimension', 1), params.get('delay', 1)
    if (dt is not None and dt <= 0) or dimension < 1 or delay < 1:
        error_msg = f'lyapunov has dt={dt!r}, dimension={dimension!r}, and delay={delay!r}. Use positive values.'
        raise AnalysisError(error_msg)
    if kind == 'largest':
        series = _read_series(source, variables)
        nolds = load_module('nolds', 'lyapunov')
        largest = np.asarray(
            [
                nolds.lyap_r(
                    np.asarray(column, dtype=float),
                    emb_dim=dimension,
                    lag=delay,
                    min_tsep=params['min_separation'],
                    tau=dt,
                    trajectory_len=params['trajectory_length'],
                    fit='poly',
                    fit_offset=params['skip'],
                )
                for column in series.values.T
            ],
            dtype=float,
        )
        return LyapunovResult(exponents=largest, labels=series.labels)
    if kind == 'master-stability':
        return _get_master_stability(source, params)
    if isinstance(source, CompositeSystem | BaseProblem | TrajectoryResult):
        parameters = params['parameters']
        problem, values = _Dynamics._get_problem_of(_read_system(source), parameters)
        settings = (params['n_exponents'], params['until'], dt, params['transient'])
        if _Dynamics._is_expandable(problem):
            dynamics = _Dynamics._get_dynamics_of(problem, parameters)
            f, tangent, start, values = _get_symbolic_functions(dynamics)
            exponents = _compute_spectrum(problem, f, tangent, start, values, settings, compiled=True)
        else:
            f, tangent = _get_numeric_functions(problem)
            exponents = _compute_spectrum(problem, f, tangent, problem.initial_state, values, settings, compiled=False)
    else:
        exponents = np.sort(np.asarray(source, dtype=float).ravel())[::-1]
    return LyapunovResult(
        exponents=exponents,
        kaplan_yorke_dimension=_kaplan_yorke(exponents),
        kolmogorov_sinai_entropy=float(exponents[exponents > 0].sum()),
    )


def _compute_spectrum(
    problem: Problem,
    f: VectorFunction,
    tangent: TangentFunction,
    start: Array,
    values: Array,
    settings: tuple[int | None, float | None, float | None, float | None],
    *,
    compiled: bool,
) -> Array:
    """Return the exponents of a system from its tangent dynamics.

    The settings are the number of exponents, the time averaged over, the step, and the transient. The loops run
    compiled by Numba for compiled functions and in Python otherwise.
    """
    n_exponents, until, dt, transient = settings
    count = start.size if n_exponents is None else n_exponents
    x = np.asarray(start, dtype=float)
    if problem.form == FormKind.DISCRETE:
        steps = int(until if until is not None else 10_000)
        skip = int(transient if transient is not None else steps // 10)
        iterate = _map_spectrum if compiled else _map_spectrum.py_func
        exponents = iterate(f, tangent, x, values, count, steps, skip)
    else:
        step = dt if dt is not None else 0.01
        total = until if until is not None else 1000.0
        steps = round(total / step)
        skip = round((transient if transient is not None else total / 10) / step)
        integrate = _flow_spectrum if compiled else _flow_spectrum.py_func
        exponents = integrate(f, tangent, x, values, count, step, steps, skip)
    return np.sort(np.asarray(exponents))[::-1]


def _get_symbolic_functions(dynamics: _Dynamics) -> tuple[VectorFunction, TangentFunction, Array, Array]:
    """Return the compiled rates and tangent dynamics of written out equations.

    It also returns their start and their parameters. The start is the initial state in the order of the equations, read
    from the state vector by component position, and the parameters are the values the compiled functions read, in the
    order of `dynamics.parameters`.
    """
    size = len(dynamics.symbols)
    problem = dynamics.problem
    indices = {
        name: entry.start + index
        for entry in problem.states.entries
        for index, name in enumerate(entry.component_names)
    }
    start = np.asarray([problem.initial_state[indices[name]] for name in dynamics.names], dtype=float)
    f = _function('field', dynamics, dynamics.rates, (size,))
    tangent = _function('tangent', dynamics, _jacobian(dynamics), (size, size))
    values = np.asarray([float(value) for value in dynamics.parameters.values()], dtype=float)
    return f, tangent, start, values


def _get_numeric_functions(problem: Problem) -> tuple[VectorFunction, TangentFunction]:
    """Return the compiled drift or update of a problem and its tangent dynamics.

    The tangent is the derivative along each tangent vector that JAX gives when the system has a JAX form and the extra
    `jax` is installed, and else the central difference of the compiled function along each tangent vector.
    """
    f = problem.update if problem.form == FormKind.DISCRETE else problem.drift
    if f is None:
        error_msg = 'The problem has no compiled drift or update to differentiate.'
        raise AnalysisError(error_msg)
    traced = _get_traced(problem)
    if traced is not None:
        return f, _get_jax_tangent(traced)

    def tangent(t: float, x: Array, p: Array, q: Array) -> Array:
        step = DIFFERENCE_STEP * max(1.0, float(np.abs(x).max()))
        columns = [(f(t, x + step * column, p) - f(t, x - step * column, p)) / (2 * step) for column in q.T]
        return np.ascontiguousarray(np.column_stack(columns))

    return f, tangent


def _get_traced(problem: Problem) -> Callable[..., object] | None:
    """Return the pure JAX function of the drift or the update of a problem.

    It is `None` when the system has no JAX form or the extra `learning` is not installed.
    """
    if problem.system is None or not has_extra('learning'):
        return None
    backend = JaxBackend()
    try:
        compiler = PassCompiler(backend=backend).prepare(problem.system)
        compiler.apply()
    except SkcomplexError:
        return None
    if any(issue.code == 'not-differentiable' for issue in compiler.report_.issues):
        return None
    return backend.traced_


def _get_jax_tangent(traced: Callable[..., object]) -> TangentFunction:
    """Return the tangent dynamics from the forward derivatives of a pure JAX function.

    They run in double precision.
    """
    jax = load_extra('jax', 'learning', 'lyapunov')
    jnp = load_extra('jax.numpy', 'learning', 'lyapunov')

    def push(t: object, x: object, p: object, q: object) -> object:
        along = jax.vmap(lambda vector: jax.jvp(lambda y: traced(t, y, p), (x,), (vector,))[1], in_axes=1, out_axes=1)
        return along(q)

    compiled = jax.jit(push)

    def tangent(t: float, x: Array, p: Array, q: Array) -> Array:
        with jax.enable_x64(True):
            pushed = compiled(jnp.asarray(t), jnp.asarray(x), jnp.asarray(p), jnp.asarray(q))
            return np.ascontiguousarray(np.asarray(pushed, dtype=float))

    return tangent


def _without_kinks(expression: Expression) -> Expression:
    """Return an expression with each `abs(u)` as `u sgn(u)`.

    Its derivative is then `sgn(u)`, not `u / |u|`.
    """
    wild = SR.wild(0)
    return SR(expression).subs({abs(wild): wild * sgn(wild)})


def _jacobian(dynamics: _Dynamics) -> list[Expression]:
    """Return the entries of the Jacobian of the rates row by row.

    The kinks of absolute values become signs.
    """
    wild = SR.wild(0)
    rates = [_without_kinks(rate) for rate in dynamics.rates]
    return [rate.diff(item).subs({dirac_delta(wild): 0}) for rate in rates for item in dynamics.symbols]


def _function(
    name: str,
    dynamics: _Dynamics,
    expressions: list[Expression],
    shape: tuple[int, ...],
    extra: Sequence[Expression] = (),
) -> Callable[..., Array]:
    """Return a Numba function `f(t, x, p)` that fills an array of a shape.

    A square array is the Jacobian, and its function `f(t, x, p, q)` returns the Jacobian times `q`. It is compiled once
    per printed source. The parameters are read from `p` in the order of `dynamics.parameters`, followed by the extra
    symbols, so systems of one structure share the compiled function whatever their parameter values.
    """
    parameters = [*dynamics.parameters, *extra]
    names = (
        {item: f'x[{index}]' for index, item in enumerate(dynamics.symbols)}
        | {item: f'p[{index}]' for index, item in enumerate(parameters)}
        | {dynamics.time: 't'}
    )
    printer = ExpressionPrinter('scalar', names=lambda item: names[item]).prepare()
    printed = printer.apply([SR(item) for item in expressions]).code_
    if not isinstance(printed, tuple):
        error_msg = f'The printer returned no code for the Jacobian of {name}.'
        raise AnalysisError(error_msg)
    assignments, codes = printed
    lines = ['import math', 'import numpy as np', '', '']
    arguments = 't, x, p, q' if len(shape) > 1 else 't, x, p'
    lines += [f'def {name}({arguments}):', f'    out = np.zeros({shape})']
    lines += [f'    {bound} = {code}' for bound, code in assignments]
    lines += [
        f'    out[{np.unravel_index(index, shape) if len(shape) > 1 else index}] = {code}'
        for index, code in enumerate(codes)
    ]
    lines.append('    return out @ q' if len(shape) > 1 else '    return out')
    source = '\n'.join(lines) + '\n'
    if source not in FUNCTIONS:
        module = SourceLoader('skcomplex_lyapunov').prepare().apply(source).module_
        FUNCTIONS[source] = numba.njit(getattr(module, name))
    return FUNCTIONS[source]


def _get_coupling(coupling: object, components: list[str], start: Array) -> Array | Callable[[Array], Array]:
    """Return the Jacobian of the coupling, a matrix or a function of the state."""
    size = len(components)
    listed = ', '.join(components)
    if callable(coupling):
        shape = np.shape(np.asarray(coupling(np.asarray(start, dtype=float)), dtype=float))
        if shape != (size, size):
            error_msg = (
                f'The coupling function returns a matrix of shape {shape}. Return a {size} by {size} matrix over the '
                f'components {listed}.'
            )
            raise AnalysisError(error_msg)
        return lambda state: np.asarray(coupling(state), dtype=float)
    names = [coupling] if isinstance(coupling, str) else coupling
    if isinstance(names, Sequence) and names and all(isinstance(name, str) for name in names):
        unknown = [name for name in names if name not in components]
        if unknown:
            error_msg = f'The coupling names {", ".join(unknown)}, which are no state components. Use {listed}.'
            raise AnalysisError(error_msg)
        return np.diag([1.0 if name in names else 0.0 for name in components])
    matrix = np.asarray(coupling, dtype=float)
    if matrix.shape != (size, size):
        error_msg = (
            f'The coupling matrix has shape {matrix.shape}. Give a {size} by {size} matrix over the components '
            f'{listed}.'
        )
        raise AnalysisError(error_msg)
    return matrix


def _get_coupled_tangent(
    tangent: TangentFunction,
    coupling: Array | Callable[[Array], Array],
    alpha: float,
    order: npt.NDArray[np.intp],
) -> TangentFunction:
    """Return the tangent dynamics `J_g q - alpha J_h q`, run in Python.

    The order gives the position in the state of every variable of the tangent dynamics.
    """

    def coupled(t: float, x: Array, p: Array, q: Array) -> Array:
        state = np.empty(order.size)
        state[order] = x
        matrix = coupling(state) if callable(coupling) else coupling
        return np.ascontiguousarray(tangent(t, x, p, q) - alpha * matrix[np.ix_(order, order)] @ q)

    return coupled


def _get_symbolic_master_stability(
    problem: Problem,
    dynamics: _Dynamics,
    coupling: Array | Callable[[Array], Array],
    alphas: Array,
    settings: tuple[int | None, float | None, float | None, float | None],
) -> Array:
    """Return the master stability function of written out equations.

    A constant coupling joins the compiled tangent dynamics with `alpha` as their last parameter, and a coupling
    function runs them in Python.
    """
    f, tangent, start, values = _get_symbolic_functions(dynamics)
    components = problem.states.component_names
    order = np.asarray([components.index(name) for name in dynamics.names], dtype=np.intp)
    if callable(coupling):
        return np.asarray(
            [
                _compute_spectrum(
                    problem,
                    f,
                    _get_coupled_tangent(tangent, coupling, alpha, order),
                    start,
                    values,
                    settings,
                    compiled=False,
                )[0]
                for alpha in alphas
            ],
        )
    alpha_symbol = SR.symbol()
    matrix = coupling[np.ix_(order, order)]
    entries = [
        entry - alpha_symbol * float(value) for entry, value in zip(_jacobian(dynamics), matrix.ravel(), strict=True)
    ]
    size = len(dynamics.symbols)
    coupled = _function('tangent', dynamics, entries, (size, size), (alpha_symbol,))
    return np.asarray(
        [
            _compute_spectrum(problem, f, coupled, start, np.append(values, alpha), settings, compiled=True)[0]
            for alpha in alphas
        ],
    )


def _get_master_stability(source: DataSource, params: Mapping[str, Any]) -> LyapunovResult:
    """Return the largest transverse exponent of a system at every coupling."""
    for name in ('coupling', 'alphas'):
        if params[name] is None:
            error_msg = f"lyapunov of kind 'master-stability' has no {name!r} in kind_params. Give it."
            raise AnalysisError(error_msg)
    if not isinstance(source, CompositeSystem | BaseProblem | TrajectoryResult):
        error_msg = 'The master stability function reads a system, its compiled problem, or a trajectory of it.'
        raise AnalysisError(error_msg)
    parameters = params['parameters']
    problem, values = _Dynamics._get_problem_of(_read_system(source), parameters)
    coupling = _get_coupling(params['coupling'], problem.states.component_names, problem.initial_state)
    alphas = np.asarray(params['alphas'], dtype=float).ravel()
    settings = (1, params['until'], params['dt'], params['transient'])
    if _Dynamics._is_expandable(problem):
        dynamics = _Dynamics._get_dynamics_of(problem, parameters)
        exponents = _get_symbolic_master_stability(problem, dynamics, coupling, alphas, settings)
    else:
        f, tangent = _get_numeric_functions(problem)
        order = np.arange(problem.initial_state.size)
        exponents = np.asarray(
            [
                _compute_spectrum(
                    problem,
                    f,
                    _get_coupled_tangent(tangent, coupling, alpha, order),
                    problem.initial_state,
                    values,
                    settings,
                    compiled=False,
                )[0]
                for alpha in alphas
            ],
        )
    return LyapunovResult(exponents=exponents, alphas=alphas)


def _kaplan_yorke(exponents: Array) -> float:
    """Return the Kaplan-Yorke dimension of a Lyapunov spectrum.

    It is `j + Σ_{i<=j} λ_i / |λ_{j+1}|`.
    """
    ordered = np.sort(np.asarray(exponents, dtype=float))[::-1]
    sums = np.cumsum(ordered)
    nonnegative = np.flatnonzero(sums >= 0)
    if not nonnegative.size:
        return 0.0
    count = int(nonnegative[-1]) + 1
    if count == ordered.size:
        return float(count)
    return float(count + sums[count - 1] / abs(ordered[count]))
