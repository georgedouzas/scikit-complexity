"""Solve optimal control problems of compiled systems."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import ClassVar, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, SR, Expression, oo, solve
from sage.sets.real_set import RealSet
from scipy.optimize import Bounds, minimize

from ..._tags import SolverTags, Tags
from ...enums import FormKind
from ...errors import SolverError, ValidationError
from ...types import Array
from .._utils import symbols_of
from ..compile._observables import ObservableEvaluator
from ..problems import Problem
from ..problems._expression_printer import ExpressionPrinter
from ..types import Cost, GridFunction
from ._solver import Solver

TIME_TOLERANCE = 1e-9
SENSES = ('min', 'max')
SCHEMES = ('trapezoidal', 'hermite-simpson')
OPTIMIZERS = ('SLSQP', 'trust-constr')
MIN_NODES = 2
MIN_RELAXATION = 1e-3
NONNEGATIVE_DOMAINS = frozenset({RealSet.open(0, oo), RealSet.closed_open(0, oo), NN})


@dataclass(frozen=True)
class _Control:
    """Control of an optimal control problem.

    It holds its dotted name, state index, symbol, and bounds.
    """

    name: str
    index: int
    symbol: Expression
    lower: float
    upper: float


@dataclass(frozen=True)
class _ControlProblem:
    """Optimal control problem of a compiled system.

    Its cost is written to be minimised.

    Args:
        problem:
            The compiled problem.

        names:
            The dotted names of the steered states.

        indices:
            The indices of the steered states in the state vector.

        states:
            The symbols of the steered states.

        controls:
            The controls, the bounded adaptive parameters.

        parameters:
            The symbols of the parameters.

        rates:
            The rates of the steered states.

        running:
            The running cost, written to be minimised.

        terminal:
            The terminal cost, written to be minimised.

        sign:
            1 to minimise the objective, and -1 to maximise it.

        lower:
            The lower bound of every steered state.
    """

    problem: Problem
    names: tuple[str, ...]
    indices: npt.NDArray[np.intp]
    states: tuple[Expression, ...]
    controls: tuple[_Control, ...]
    parameters: tuple[Expression, ...]
    rates: tuple[Expression, ...]
    running: Expression
    terminal: Expression
    sign: float
    lower: Array = field(repr=False)

    @property
    def time(self) -> Expression:
        """Time symbol of the expressions."""
        return self.problem.time

    @property
    def control_symbols(self) -> list[Expression]:
        """Symbols of the controls."""
        return [control.symbol for control in self.controls]

    @property
    def control_indices(self) -> npt.NDArray[np.intp]:
        """Indices of the controls in the state vector."""
        return np.array([control.index for control in self.controls], dtype=np.intp)

    @property
    def bounds(self) -> tuple[Array, Array]:
        """Lower and upper bounds of the controls."""
        return (
            np.array([control.lower for control in self.controls]),
            np.array([control.upper for control in self.controls]),
        )


@dataclass(frozen=True)
class _ControlSolution:
    """Optimal control of a run, sampled on a grid of times.

    Args:
        times:
            The times of the grid, from the start to the horizon.

        states:
            The state vector at every time of the grid, with the controls at their optimal values, one row per time.

        costates:
            The costate of every state the controls steer, by state name, one value per time, or empty when the
            solver does not compute costates.

        cost:
            The value of the objective, the running value integrated over the run plus the terminal value.

        iterations:
            The number of sweeps or optimiser iterations the solver took.
    """

    times: Array
    states: Array
    costates: Mapping[str, Array]
    cost: float
    iterations: int

    def get_state_at(self, t: float) -> Array:
        """Return the state vector at a time of the run.

        It is interpolated linearly between the times of the grid.

        Args:
            t:
                The time.

        Returns:
            state:
                The state vector.
        """
        return np.array([np.interp(t, self.times, column) for column in self.states.T])


class OptimalControlSolver(Solver):
    """A solver that finds the controls of a run that minimise a cost.

    A system states the cost with an objective law that names its controls, such as
    `ObjectiveLaw(s.plant.x**2 + s.plant.u**2, controls=[s.plant.u], terminal=...)`, whose running cost adds up over the
    run and whose terminal cost counts at the end time `until`. The bounds of a control are the allowed values of its
    element. Without such a law the solver takes the bounded adaptive parameters as controls and the costs from its
    arguments `objective` and `terminal`, minimised for `sense='min'` and maximised for `'max'`. It solves the whole run
    from the starting values and then hands it on frame by frame. The approach is the `method`:

    - `'collocation'`, the default, is direct collocation. The states and controls at the points of a time grid become
      the unknowns of one large optimisation. The trapezoidal scheme asks the states of neighbouring points to differ by
      the trapezoidal integral of their rates, and the Hermite-Simpson scheme adds a midpoint to every interval. The
      cost is the sum of the running cost over the points plus the terminal cost, the controls stay within their
      bounds, and states that cannot be negative stay nonnegative. SciPy's `minimize` solves it with the slope of the
      cost and of the constraints derived by Sage, such as the fishing effort of 1 that a fishery keeps at the start.
      Its settings are `nodes`, the number of times of the grid with the default 101, `scheme`, `'trapezoidal'` or the
      default `'hermite-simpson'`, `optimizer`, the method of `scipy.optimize.minimize`, the default `'SLSQP'` or
      `'trust-constr'`, and `tolerance`, the tolerance of the optimiser with the default `1e-10`.
    - `'pontryagin'` follows the maximum principle of Pontryagin. It builds the Hamiltonian `H = L + λ · f` from the
      running cost `L` and the rates `f` of the states, and derives by Sage the costate equations `λ' = -∂H/∂x` with
      `λ(T) = ∂φ/∂x` at the end time for the terminal cost `φ`. The controls solve `∂H/∂u = 0` within their bounds, or
      take the bound that minimises `H` where `H` is linear in them. A forward and backward sweep steps the states
      forward and the costates backward with Runge-Kutta steps, and moves the controls towards their update until they
      settle, such as a vaccination rate of 0.153 at the start of an epidemic. It suits smooth problems with few
      states. Its settings are `nodes`, with the default 201, `relaxation`, the initial weight of the update of the
      controls at every sweep, between 0 and 1 with the default 0.5, and `tolerance`, the largest relative change of
      the states, costates, and controls between sweeps at convergence, with the default `1e-6`.

    It solves vaccination plans, the harvest of a fishery, the treatment of a tumour, and the growth of an economy.

    Read more in the user guide, under Solvers.

    Args:
        method:
            The approach, `'collocation'` or `'pontryagin'`.

        objective:
            The running cost, a function of the namespace `s` of the states, parameters, and time of the system by
            dotted name, such as `lambda s: s.plant.x**2`, or a number.

        terminal:
            The terminal cost at the horizon, a function of the same namespace or a number.

        sense:
            `'min'` to minimise the objective or `'max'` to maximise it.

        max_iterations:
            The largest number of iterations of the optimiser or of sweeps.

        method_params:
            The settings of the method, or `None` for the defaults.

    Attributes:
        control_problem_:
            The optimal control problem of the compiled system.

        horizon_:
            The end of the run, the horizon of the objective.

        solution_:
            The optimal solution of the run.

    Raises:
        ValidationError:
            The method, the sense, the scheme, or the optimizer is unknown, the grid has fewer than 2 nodes, or the
            relaxation is not in `(0, 1]`.

        SolverError:
            The solver has no objective, the optimiser or the sweep does not converge, or the stationarity condition
            has no unique explicit solution.

    See Also:
        RungeKuttaSolver: Steps the rates without controls.

    Examples:
        >>> from skcomplex.systems.economics.resources import OptimalHarvestingSystem
        >>> system = OptimalHarvestingSystem().prepare()
        >>> trajectory = system.simulate(until=5.0)
        >>> system.system_.solver_.method, float(trajectory.get_values('resource.effort')[0].round(3))
        ('collocation', 1.0)
        >>> from skcomplex.systems.biology.epidemiology import SIRVaccinationSystem
        >>> system = SIRVaccinationSystem().prepare()
        >>> trajectory = system.simulate(until=5.0)
        >>> system.system_.solver_.method, float(trajectory.get_values('population.u')[0].round(3))
        ('pontryagin', 0.153)
    """

    _methods: ClassVar[Mapping[str, Mapping[str, object]]] = {
        'collocation': {'nodes': 101, 'scheme': 'hermite-simpson', 'optimizer': 'SLSQP', 'tolerance': 1e-10},
        'pontryagin': {'nodes': 201, 'relaxation': 0.5, 'tolerance': 1e-6},
    }

    def __init__(
        self,
        method: str = 'collocation',
        *,
        objective: Cost | None = None,
        terminal: Cost = 0.0,
        sense: str = 'min',
        max_iterations: int = 1000,
        method_params: Mapping[str, object] | None = None,
    ) -> None:
        self.method = method
        self.objective = objective
        self.terminal = terminal
        self.sense = sense
        self.max_iterations = max_iterations
        self.method_params = method_params

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps.

        Collocation runs systems without space, and the maximum principle runs boundary laws.
        """
        collocation = self.method == 'collocation'
        law_forms = {'constraint', 'objective', 'rate'} | (set() if collocation else {'boundary'})
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'ordinary differential equations',
                time=frozenset({'continuous'}),
                space=frozenset({'none'}) if collocation else frozenset(),
                law_forms=frozenset(law_forms),
                orders=frozenset({'integer'}),
            ),
        )

    def _integrate(self, x0: Array, controls: Array, times: Array, p: Array) -> Array:
        """Return the steered states on a grid from their initial values.

        They come from Runge-Kutta steps under given controls.
        """
        control_problem = self.control_problem_
        states = np.zeros((times.size, x0.size))
        states[0] = x0
        full = self.problem_.initial_state.copy()
        for k in range(times.size - 1):
            h = times[k + 1] - times[k]
            start, end = controls[k], controls[k + 1]
            middle = (start + end) / 2
            x = states[k]
            k1 = self.rates_(times[k], x, start, p)
            k2 = self.rates_(times[k] + h / 2, x + h / 2 * k1, middle, p)
            k3 = self.rates_(times[k] + h / 2, x + h / 2 * k2, middle, p)
            k4 = self.rates_(times[k + 1], x + h * k3, end, p)
            states[k + 1] = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if self.problem_.boundary is not None:
                full[control_problem.indices] = states[k + 1]
                full[control_problem.control_indices] = end
                states[k + 1] = self.problem_.boundary(times[k + 1], full, p)[control_problem.indices]
        return states

    def _get_cost(self, times: Array, states: Array, controls: Array, p: Array) -> float:
        """Return the value of the objective, in its own sense.

        It is taken for states and controls on a grid of times.
        """
        running = self.running_(times, states, controls, p)[:, 0]
        terminal = self.terminal_(times[-1], states[-1], controls[-1], p)[0]
        return float(self.control_problem_.sign * (np.trapezoid(running, times) + terminal))

    def _get_solution(
        self,
        x0: Array,
        times: Array,
        states: Array,
        controls: Array,
        p: Array,
        *,
        iterations: int,
        costates: Mapping[str, Array] | None = None,
    ) -> _ControlSolution:
        """Return the solution of steered states and controls on a grid, with its cost."""
        control_problem = self.control_problem_
        full = np.tile(x0, (times.size, 1))
        full[:, control_problem.indices] = states
        full[:, control_problem.control_indices] = controls
        cost = self._get_cost(times, states, controls, p)
        return _ControlSolution(times, full, dict(costates or {}), cost, iterations)

    def _check(self) -> None:
        """Raise an error for an unknown method, sense, scheme, or optimizer, too few nodes, or a bad relaxation.

        Raises:
            ValidationError:
                The method, a key of `method_params`, the sense, the scheme, or the optimizer is unknown, the grid has
                fewer than 2 nodes, or the relaxation is not in `(0, 1]`.
        """
        super()._check()
        name = type(self).__name__
        if self.sense not in SENSES:
            error_msg = f'The sense of {name} is {self.sense!r}. Use one of {", ".join(SENSES)}.'
            raise ValidationError(error_msg)
        params = self._get_method_params()
        nodes = params['nodes']
        if not (isinstance(nodes, int) and nodes >= MIN_NODES):
            error_msg = (
                f'The nodes in the method_params of {name} are {nodes!r}. Give an integer of at least {MIN_NODES}.'
            )
            raise ValidationError(error_msg)
        if self.method == 'collocation':
            if params['scheme'] not in SCHEMES:
                error_msg = (
                    f'The scheme in the method_params of {name} is {params["scheme"]!r}. Use one of '
                    f'{", ".join(SCHEMES)}.'
                )
                raise ValidationError(error_msg)
            if params['optimizer'] not in OPTIMIZERS:
                error_msg = (
                    f'The optimizer in the method_params of {name} is {params["optimizer"]!r}. Use one of '
                    f'{", ".join(OPTIMIZERS)}.'
                )
                raise ValidationError(error_msg)
            return
        relaxation = params['relaxation']
        if not (isinstance(relaxation, int | float) and 0 < relaxation <= 1):
            error_msg = f'The relaxation in the method_params of {name} is {relaxation!r}. Give a number in (0, 1].'
            raise ValidationError(error_msg)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the solver for a problem and read its optimal control problem.

        It raises an error for a missing objective.

        Args:
            context:
                The compiled problem.

        Raises:
            SolverError:
                The problem is not an ODE, or has no bounded adaptive parameter or laws the solver cannot differentiate
                symbolically, or the run has no end. The solver has no objective.
        """
        super()._prepare(context)
        problem = self.problem_
        control_problem = self._get_control_problem(problem)
        if not math.isfinite(problem.until):
            error_msg = 'An optimal control run needs a finite horizon. Run the simulation with `run(until=...)`.'
            raise SolverError(error_msg)
        self.control_problem_ = control_problem
        self.horizon_ = float(problem.until)
        self.rates_ = self._get_function(control_problem, control_problem.rates)
        self.running_ = self._get_function(control_problem, [control_problem.running])
        self.terminal_ = self._get_function(control_problem, [control_problem.terminal])
        if self.method == 'pontryagin':
            self._set_up_pontryagin(control_problem)
            find = self._solve_pontryagin
        else:
            self._set_up_collocation(control_problem)
            find = self._solve_collocation
        self.solution_ = find(self.initial_state_.copy(), problem.initial_parameters.copy(), self.horizon_)
        self.initial_state_ = self.solution_.get_state_at(0.0)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Return the state of the optimal solution at a time of the run.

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
                The optimal state vector at time `until`.

        Raises:
            SolverError:
                The time lies after the horizon the problem was solved for.
        """
        del t, x, p
        if until > self.horizon_ + TIME_TOLERANCE:
            error_msg = (
                f'The optimal control was solved until the horizon {self.horizon_}, so the run cannot go on to {until}.'
                ' Run a new simulation with a later horizon.'
            )
            raise SolverError(error_msg)
        return self.solution_.get_state_at(until)

    @staticmethod
    def _get_function(
        control_problem: _ControlProblem,
        expressions: Sequence[Expression],
        extra: Sequence[Expression] = (),
    ) -> GridFunction:
        """Return a function `f(t, x, u, p, *extra)` of expressions.

        The last axes of the result run over symbols and values.
        """
        arguments = [*control_problem.states, *control_problem.control_symbols, *control_problem.parameters, *extra]
        printer = ExpressionPrinter(time=control_problem.time, compiled=True).prepare(arguments)
        compiled = printer.run([SR(item) for item in expressions]).code_
        if not callable(compiled):
            error_msg = f'The printer returned a {type(compiled).__name__}, not a compiled function.'
            raise TypeError(error_msg)
        count = len(expressions)

        def evaluate(t: float | Array, x: Array, u: Array, p: Array, *values: Array) -> npt.NDArray[np.float64]:
            if np.ndim(x) == 1 and np.ndim(t) == 0:
                point = compiled(t, *x, *u, *p, *(item for value in values for item in value))
                if not isinstance(point, list):
                    error_msg = f'The compiled function returned a {type(point).__name__}, not a list of values.'
                    raise TypeError(error_msg)
                return np.array(point, dtype=np.float64)
            times = np.asarray(t, dtype=float)
            columns = [*np.moveaxis(x, -1, 0), *np.moveaxis(u, -1, 0), *p]
            columns += [item for value in values for item in np.moveaxis(value, -1, 0)]
            shape = np.broadcast_shapes(times.shape, *(np.shape(item) for item in columns))
            if not count:
                return np.zeros((*shape, 0))
            results = compiled(times, *columns)
            if not isinstance(results, list):
                error_msg = f'The compiled function returned a {type(results).__name__}, not a list of values.'
                raise TypeError(error_msg)
            return np.stack([np.broadcast_to(np.asarray(item, dtype=float), shape) for item in results], axis=-1)

        return evaluate

    @staticmethod
    def _check_symbols(control_problem: _ControlProblem) -> None:
        """Raise an error for a rate or a cost that reads a foreign symbol.

        Only states, controls, parameters, and time may be read.
        """
        expressions = [*control_problem.rates, control_problem.running, control_problem.terminal]
        known = {
            *control_problem.states,
            *control_problem.control_symbols,
            *control_problem.parameters,
            control_problem.time,
        }
        unknown = sorted({str(item) for item in symbols_of([SR(value) for value in expressions]) - known})
        if unknown:
            error_msg = (
                f'The dynamics or the objective read {", ".join(unknown)}, which are not variables of single '
                'elements or interactions. Optimal control solvers take systems of single elements.'
            )
            raise SolverError(error_msg)

    def _get_control_problem(self, problem: Problem) -> _ControlProblem:
        """Return the optimal control problem of a compiled problem.

        It holds its bounded controls and the objective.
        """
        self._check_supported(problem)
        symbols = self._get_single_symbols(problem)
        if problem.terminal is not None and problem.objective is not None:
            controls = self._get_objective_controls(problem, symbols)
            sign = 1.0
            running, terminal = SR(problem.objective), SR(problem.terminal)
        else:
            if self.objective is None:
                error_msg = (
                    f'{type(self).__name__} has no objective. State the cost with an objective law that names its '
                    'controls, such as `ObjectiveLaw(s.plant.x**2 + s.plant.u**2, controls=[s.plant.u])`.'
                )
                raise SolverError(error_msg)
            controls = self._controls(problem, symbols)
            sign = 1.0 if self.sense == 'min' else -1.0
            namespace = ObservableEvaluator._get_namespace_of(problem)
            running = sign * self._get_cost_value(self.objective, namespace)
            terminal = sign * self._get_cost_value(self.terminal, namespace)
        rates = {problem.equation_symbols[name]: SR(value) for name, value in problem.equations.items()}
        controlled = {control.index for control in controls}
        indices = np.array([index for index in range(len(symbols)) if index not in controlled], dtype=np.intp)
        names = [name for entry in problem.states.entries for name in entry.component_names]
        control_problem = _ControlProblem(
            problem=problem,
            names=tuple(names[index] for index in indices),
            indices=indices,
            states=tuple(symbols[index] for index in indices),
            controls=controls,
            parameters=tuple(problem.parameter_symbols),
            rates=tuple(rates.get(symbols[index], SR(0)) for index in indices),
            running=running,
            terminal=terminal,
            sign=sign,
            lower=self._lower_bounds(problem, indices),
        )
        self._check_symbols(control_problem)
        return control_problem

    @staticmethod
    def _get_cost_value(cost: Cost, namespace: SimpleNamespace) -> Expression:
        """Return the expression of a cost.

        The cost is a function of the namespace of the system or a number.
        """
        return SR(cost(namespace) if callable(cost) else cost)

    @staticmethod
    def _get_single_symbols(problem: Problem) -> list[Expression]:
        """Return the state symbols in state vector order.

        Every state is checked to be a real element scalar.
        """
        if any(element.members is not None for element in problem.elements):
            error_msg = 'Optimal control solvers take systems of single elements, but the system has groups.'
            raise SolverError(error_msg)
        symbols = problem.state_symbols
        if len(symbols) != problem.states.size:
            error_msg = 'Optimal control solvers take real states, but the system has complex states.'
            raise SolverError(error_msg)
        return symbols

    @staticmethod
    def _check_supported(problem: Problem) -> None:
        """Raise an error for a problem with laws the solver cannot read.

        These are laws with no symbolic vector field or no finite state space.
        """
        if problem.form != FormKind.ODE:
            error_msg = (
                f'Optimal control solvers take ordinary differential equations, but the system is a {problem.form}.'
            )
            raise SolverError(error_msg)
        if problem.has_callables or problem.has_group_sums or problem.delays or problem.events:
            error_msg = (
                'Optimal control solvers derive the costates and the stationarity condition symbolically, so they take '
                'symbolic rate laws without callables, sums over members, delays, or events.'
            )
            raise SolverError(error_msg)

    @staticmethod
    def _lower_bounds(problem: Problem, indices: Sequence[int] | npt.NDArray[np.intp]) -> Array:
        """Return the lower bound of the states at indices.

        It is 0 for nonnegative domains and minus infinity for others.
        """
        lower = np.full(problem.states.size, -np.inf)
        for entry in problem.states.entries:
            if entry.domain in NONNEGATIVE_DOMAINS:
                lower[entry.indices] = 0.0
        return lower[list(indices)]

    @staticmethod
    def _get_objective_controls(problem: Problem, symbols: Sequence[Expression]) -> tuple[_Control, ...]:
        """Return the controls an objective law names, bounded by their allowed values.

        A control without allowed values is unbounded.

        Args:
            problem:
                The compiled problem.

            symbols:
                The symbols of the states.

        Returns:
            controls:
                The controls, in the order of the states.

        Raises:
            SolverError:
                A control is not a scalar.
        """
        controls = []
        for entry in problem.states.entries:
            if not np.isin(np.arange(entry.start, entry.start + entry.size), problem.objective_targets).any():
                continue
            if entry.size != 1:
                error_msg = f'The control {entry.name} is not a scalar. An objective law steers scalar values.'
                raise SolverError(error_msg)
            domain = entry.domain
            lower = float(domain.inf()) if isinstance(domain, RealSet) else -math.inf
            upper = float(domain.sup()) if isinstance(domain, RealSet) else math.inf
            controls.append(_Control(entry.name, entry.start, symbols[entry.start], lower, upper))
        return tuple(controls)

    @staticmethod
    def _controls(problem: Problem, symbols: Sequence[Expression]) -> tuple[_Control, ...]:
        """Return the bounded adaptive parameters of a problem as its controls."""
        controls = []
        for name, declaration in problem.adaptive_parameters.items():
            if declaration.bounds is None:
                continue
            entry = problem.states.get_entry(name)
            if entry.size != 1:
                error_msg = f'The control {name} is not a scalar. Declare every control as a scalar adaptive parameter.'
                raise SolverError(error_msg)
            lower, upper = declaration.bounds
            controls.append(_Control(name, entry.start, symbols[entry.start], lower, upper))
        if not controls:
            error_msg = (
                'The system has no bounded adaptive parameter to control. Give the objective law the control '
                'inputs with their bounds.'
            )
            raise SolverError(error_msg)
        return tuple(controls)

    def _unpack(self, z: Array, points: int) -> tuple[Array, Array]:
        """Return the states and the controls of the points from the vector of variables."""
        n, m = len(self.control_problem_.states), len(self.control_problem_.controls)
        return z[: points * n].reshape(points, n), z[points * n :].reshape(points, m)

    def _get_cost_and_gradient(self, z: Array, points: Array, weights: Array, p: Array) -> tuple[float, Array]:
        """Return the transcribed cost and its gradient by the variables."""
        x, u = self._unpack(z, points.size)
        values = self.running_(points, x, u, p)[:, 0]
        cost = float(weights @ values + self.terminal_(points[-1], x[-1], u[-1], p)[0])
        gradient_x = weights[:, None] * self._running_states(points, x, u, p)
        gradient_x[-1] += self._terminal_states(points[-1], x[-1], u[-1], p)
        gradient_u = weights[:, None] * self._running_controls(points, x, u, p)
        return cost, np.concatenate([gradient_x.ravel(), gradient_u.ravel()])

    def _get_defects(self, z: Array, points: Array, coefficients: tuple[Array, Array], x0: Array, p: Array) -> Array:
        """Return the defects of the collocation conditions and of the initial state."""
        x, u = self._unpack(z, points.size)
        states, rates = coefficients
        defects = states @ x + rates @ self.rates_(points, x, u, p)
        return np.concatenate([defects.T.ravel(), x[0] - x0])

    def _get_jacobian(self, z: Array, points: Array, coefficients: tuple[Array, Array], p: Array) -> Array:
        """Return the Jacobian of the defects by the variables.

        It comes from the symbolic Jacobians of the rates.
        """
        x, u = self._unpack(z, points.size)
        states, rates = coefficients
        n, m, size = x.shape[1], u.shape[1], points.size
        by_states = self._rates_states(points, x, u, p).reshape(size, n, n)
        by_controls = self._rates_controls(points, x, u, p).reshape(size, n, m)
        rows = states.shape[0]
        jacobian = np.zeros((rows * n + n, size * (n + m)))
        for i in range(n):
            block = slice(i * rows, (i + 1) * rows)
            for j in range(n):
                jacobian[block, j : size * n : n] = rates * by_states[:, i, j] + (states if i == j else 0.0)
            for j in range(m):
                jacobian[block, size * n + j :: m] = rates * by_controls[:, i, j]
            jacobian[rows * n + i, i] = 1.0
        return jacobian

    def _get_bounds(self, points: int) -> Bounds:
        """Return the bounds of the variables.

        They are the lower bounds of the states and the bounds of the controls.
        """
        lower, upper = self.control_problem_.bounds
        state_lower = np.tile(self.control_problem_.lower, points)
        state_upper = np.full(state_lower.size, np.inf)
        return Bounds(
            np.concatenate([state_lower, np.tile(lower, points)]),
            np.concatenate([state_upper, np.tile(upper, points)]),
        )

    def _set_up_collocation(self, control_problem: _ControlProblem) -> None:
        """Derive the Jacobians of the rates and the gradients of the costs symbolically.

        Args:
            control_problem:
                The optimal control problem.
        """
        states, controls = control_problem.states, control_problem.control_symbols
        rates, running = control_problem.rates, control_problem.running
        self._rates_states: GridFunction = self._get_function(
            control_problem,
            [rate.diff(item) for rate in rates for item in states],
        )
        self._rates_controls: GridFunction = self._get_function(
            control_problem,
            [rate.diff(item) for rate in rates for item in controls],
        )
        self._running_states: GridFunction = self._get_function(
            control_problem,
            [running.diff(item) for item in states],
        )
        self._running_controls: GridFunction = self._get_function(
            control_problem,
            [running.diff(item) for item in controls],
        )
        self._terminal_states: GridFunction = self._get_function(
            control_problem,
            [control_problem.terminal.diff(item) for item in states],
        )

    def _solve_collocation(self, x0: Array, p: Array, horizon: float) -> _ControlSolution:
        """Return the optimal solution of the transcribed nonlinear programme.

        Args:
            x0:
                The initial state vector.

            p:
                The parameter vector.

            horizon:
                The end of the run.

        Returns:
            solution:
                The optimal solution at the points of the grid.

        Raises:
            SolverError:
                The optimiser does not converge.
        """
        control_problem = self.control_problem_
        params = self._get_method_params()
        transcribe = self._get_trapezoidal if params['scheme'] == 'trapezoidal' else self._get_hermite_simpson
        points, states, rates, weights = transcribe(np.linspace(0.0, horizon, cast(int, params['nodes'])))
        lower, upper = control_problem.bounds
        initial = x0[control_problem.indices]
        guess_controls = np.tile(np.clip(x0[control_problem.control_indices], lower, upper), (points.size, 1))
        with np.errstate(all='ignore'):
            guess_states = np.maximum(self._integrate(initial, guess_controls, points, p), control_problem.lower)
        if not np.all(np.isfinite(guess_states)):
            guess_states = np.tile(initial, (points.size, 1))
        coefficients = (states, rates)
        constraint: dict[str, object] = {
            'type': 'eq',
            'fun': lambda z: self._get_defects(z, points, coefficients, initial, p),
            'jac': lambda z: self._get_jacobian(z, points, coefficients, p),
        }
        result = minimize(
            lambda z: self._get_cost_and_gradient(z, points, weights, p),
            np.concatenate([guess_states.ravel(), guess_controls.ravel()]),
            jac=True,
            bounds=self._get_bounds(points.size),
            constraints=[constraint],
            method=cast(str, params['optimizer']),
            tol=cast(float, params['tolerance']),
            options={'maxiter': self.max_iterations},
        )
        if not result.success:
            error_msg = (
                f'The collocation programme did not converge: {result.message} Raise max_iterations, change the '
                'number of nodes, or try the other scheme or optimizer.'
            )
            raise SolverError(error_msg)
        x, u = self._unpack(result.x, points.size)
        return self._get_solution(x0, points, x, u, p, iterations=int(result.nit))

    @staticmethod
    def _get_trapezoidal(times: Array) -> tuple[Array, Array, Array, Array]:
        """Return the points, the defect coefficients, and the weights of trapezoids.

        The defect coefficients are those of states and rates, and the weights are quadrature weights.
        """
        steps = np.diff(times)
        rows = np.arange(steps.size)
        states = np.zeros((steps.size, times.size))
        rates = np.zeros((steps.size, times.size))
        states[rows, rows], states[rows, rows + 1] = -1.0, 1.0
        rates[rows, rows], rates[rows, rows + 1] = -steps / 2, -steps / 2
        weights = np.zeros(times.size)
        np.add.at(weights, rows, steps / 2)
        np.add.at(weights, rows + 1, steps / 2)
        return times, states, rates, weights

    @staticmethod
    def _get_hermite_simpson(times: Array) -> tuple[Array, Array, Array, Array]:
        """Return the points, the defect coefficients, and Simpson's weights.

        The points include the midpoints.

        The defect coefficients are those of states and rates.
        """
        steps = np.diff(times)
        points = np.empty(2 * times.size - 1)
        points[0::2], points[1::2] = times, times[:-1] + steps / 2
        intervals = np.arange(steps.size)
        first, middle, last = 2 * intervals, 2 * intervals + 1, 2 * intervals + 2
        interpolation, quadrature = 2 * intervals, 2 * intervals + 1
        states = np.zeros((2 * steps.size, points.size))
        rates = np.zeros((2 * steps.size, points.size))
        states[interpolation, middle], states[interpolation, first], states[interpolation, last] = 1.0, -0.5, -0.5
        rates[interpolation, first], rates[interpolation, last] = -steps / 8, steps / 8
        states[quadrature, last], states[quadrature, first] = 1.0, -1.0
        rates[quadrature, first], rates[quadrature, middle], rates[quadrature, last] = (
            -steps / 6,
            -2 * steps / 3,
            -steps / 6,
        )
        weights = np.zeros(points.size)
        np.add.at(weights, first, steps / 6)
        np.add.at(weights, middle, 2 * steps / 3)
        np.add.at(weights, last, steps / 6)
        return points, states, rates, weights

    def _get_costates(self, times: Array, states: Array, controls: Array, p: Array) -> Array:
        """Return the costates on a grid.

        They are integrated backward from the horizon by Runge-Kutta steps.
        """
        costates = np.zeros_like(states)
        costates[-1] = self._final(times[-1], states[-1], controls[-1], p)
        for k in range(times.size - 1, 0, -1):
            h = times[k] - times[k - 1]
            middle_time = times[k] - h / 2
            x_middle, u_middle = (states[k] + states[k - 1]) / 2, (controls[k] + controls[k - 1]) / 2
            lam = costates[k]
            k1 = self._adjoint(times[k], states[k], controls[k], p, lam)
            k2 = self._adjoint(middle_time, x_middle, u_middle, p, lam - h / 2 * k1)
            k3 = self._adjoint(middle_time, x_middle, u_middle, p, lam - h / 2 * k2)
            k4 = self._adjoint(times[k - 1], states[k - 1], controls[k - 1], p, lam - h * k3)
            costates[k - 1] = lam - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return costates

    def _update_controls(self, times: Array, states: Array, controls: Array, costates: Array, p: Array) -> Array:
        """Return the controls that minimise the Hamiltonian on a grid.

        They stay within their bounds.
        """
        lower, upper = self.control_problem_.bounds
        values = self._law(times, states, controls, p, costates)
        if self._bang_bang:
            return np.where(values > 0, lower, upper)
        return np.clip(values, lower, upper)

    def _set_up_pontryagin(self, control_problem: _ControlProblem) -> None:
        """Derive the costate equations, the terminal costates, and the control law.

        They are derived symbolically.

        Args:
            control_problem:
                The optimal control problem.

        Raises:
            SolverError:
                The stationarity condition has no unique explicit solution in the controls.
        """
        costates = [SR.var(f'_costate_{index}') for index in range(len(control_problem.states))]
        hamiltonian = control_problem.running + sum(
            (lam * rate for lam, rate in zip(costates, control_problem.rates, strict=True)),
            SR(0),
        )
        controls = control_problem.control_symbols
        gradients = [hamiltonian.diff(control) for control in controls]
        self._bang_bang = self._is_linear(gradients, controls)
        law = gradients if self._bang_bang else self._get_stationary_controls(gradients, controls)
        self._adjoint: GridFunction = self._get_function(
            control_problem,
            [-hamiltonian.diff(item) for item in control_problem.states],
            costates,
        )
        self._final: GridFunction = self._get_function(
            control_problem,
            [control_problem.terminal.diff(item) for item in control_problem.states],
        )
        self._law: GridFunction = self._get_function(control_problem, law, costates)

    def _solve_pontryagin(self, x0: Array, p: Array, horizon: float) -> _ControlSolution:
        """Return the optimal solution by a forward-backward sweep.

        The sweep uses relaxed control updates.

        Args:
            x0:
                The initial state vector.

            p:
                The parameter vector.

            horizon:
                The end of the run.

        Returns:
            solution:
                The optimal solution with its costates.

        Raises:
            SolverError:
                The sweep diverges or does not converge within the largest number of sweeps.
        """
        control_problem = self.control_problem_
        params = self._get_method_params()
        times = np.linspace(0.0, horizon, cast(int, params['nodes']))
        lower, upper = control_problem.bounds
        start = np.clip(x0[control_problem.control_indices], lower, upper)
        controls = np.tile(start, (times.size, 1))
        initial = x0[control_problem.indices]
        states = self._integrate(initial, controls, times, p)
        costates = self._get_costates(times, states, controls, p)
        weight, distance = cast(float, params['relaxation']), np.inf
        for iteration in range(1, self.max_iterations + 1):
            update = self._update_controls(times, states, controls, costates, p)
            gap = float(np.abs(update - controls).sum())
            if gap >= distance:
                weight = max(weight / 2, MIN_RELAXATION)
            distance = gap
            new_controls = (1 - weight) * controls + weight * update
            new_states = self._integrate(initial, new_controls, times, p)
            new_costates = self._get_costates(times, new_states, new_controls, p)
            if not (np.all(np.isfinite(new_states)) and np.all(np.isfinite(new_costates))):
                error_msg = (
                    f'The forward-backward sweep diverged at sweep {iteration}, as it does near unstable saddle paths. '
                    "Lower the relaxation, shorten the horizon, or use the method 'collocation'."
                )
                raise SolverError(error_msg)
            pairs = [(new_controls, controls), (new_states, states), (new_costates, costates)]
            controls, states, costates = new_controls, new_states, new_costates
            if self._get_converged(cast(float, params['tolerance']), pairs):
                named = {name: costates[:, index] for index, name in enumerate(control_problem.names)}
                return self._get_solution(x0, times, states, controls, p, iterations=iteration, costates=named)
        error_msg = (
            f'The forward-backward sweep did not converge in {self.max_iterations} sweeps. Lower the relaxation, raise '
            "max_iterations, or use the method 'collocation'."
        )
        raise SolverError(error_msg)

    @staticmethod
    def _is_linear(gradients: list[Expression], controls: list[Expression]) -> bool:
        """Check whether the Hamiltonian is linear in the controls.

        It is when no gradient of the Hamiltonian by a control depends on any control.
        """
        return all(gradient.diff(control).is_trivial_zero() for gradient in gradients for control in controls)

    @staticmethod
    def _get_stationary_controls(gradients: list[Expression], controls: list[Expression]) -> list[Expression]:
        """Return the controls that make every gradient of the Hamiltonian vanish.

        They are solved symbolically.
        """
        solutions = solve([gradient == 0 for gradient in gradients], *controls, solution_dict=True)
        explicit = [
            solution
            for solution in solutions
            if set(solution) == set(controls)
            and all(not set(SR(value).variables()) & set(controls) for value in solution.values())
        ]
        if len(explicit) != 1:
            error_msg = (
                'The condition that the Hamiltonian is stationary in the controls has no unique explicit solution. Use '
                "the method 'collocation', which needs no such solution."
            )
            raise SolverError(error_msg)
        return [SR(explicit[0][control]) for control in controls]

    @staticmethod
    def _get_converged(tolerance: float, pairs: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]) -> bool:
        """Check whether every new array is close to the old one.

        Close means a difference of at most a relative tolerance in the sum norm.
        """
        return all(
            np.abs(new - old).sum() <= tolerance * max(np.abs(new).sum(), np.finfo(float).tiny) for new, old in pairs
        )
