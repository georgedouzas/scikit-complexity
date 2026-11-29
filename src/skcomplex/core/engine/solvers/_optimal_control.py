"""Read optimal control problems from compiled systems."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, SR, Expression, oo
from sage.sets.real_set import RealSet

from ...enums import FormKind
from ...errors import SolverError, ValidationError
from ...types import Array
from .._utils import symbols_of
from ..compile._observables import ObservableEvaluator
from ..problems import ProblemSpec
from ..problems._expression_printer import ExpressionPrinter
from ..types import Cost, GridFunction
from ._solver import Solver

TIME_TOLERANCE = 1e-9
SENSES = ('min', 'max')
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

    problem: ProblemSpec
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
    """An abstract solver that finds the controls of a run that minimise a cost.

    A system states the cost with an objective law that names its controls, such as
    `ObjectiveLaw(s.plant.x**2 + s.plant.u**2, controls=[s.plant.u], terminal=...)`, whose running cost adds up over the
    run and whose terminal cost counts at the end time `until`. The bounds of a control are the allowed values of its
    element. Without such a law the solver takes the bounded adaptive parameters as controls and the costs from its
    arguments `objective` and `terminal`, minimised for `sense='min'` and maximised for `'max'`. It solves the whole run
    from the starting values and then hands it on frame by frame. A subclass writes the private method `_solve`. It is
    the base of the solvers of vaccination plans, harvests of a fishery, and the growth of an economy.

    Read more in the user guide, under Solvers.

    Attributes:
        control_problem_:
            The optimal control problem of the compiled system.

        horizon_:
            The end of the run, the horizon of the objective.

        solution_:
            The optimal solution of the run.

    See Also:
        CollocationSolver: Solves the problem as one large optimisation.
        PontryaginSolver: Solves the problem by the maximum principle.

    Examples:
        >>> from skcomplex.core.engine.solvers import OptimalControlSolver, PontryaginSolver
        >>> isinstance(PontryaginSolver(), OptimalControlSolver)
        True
    """

    @classmethod
    def _get_form(cls) -> FormKind:
        """Return the form the solver solves."""
        return FormKind.ODE

    objective: Cost | None
    terminal: Cost
    sense: str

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
        """Raise an error for an unknown sense of the objective.

        Raises:
            ValidationError:
                The sense is neither `'min'` nor `'max'`.
        """
        super()._check()
        if self.sense not in SENSES:
            error_msg = f'The sense of {type(self).__name__} is {self.sense!r}. Use one of {", ".join(SENSES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: ProblemSpec | None) -> None:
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
        self._set_up_control(control_problem)
        self.solution_ = self._solve(self.initial_state_.copy(), problem.initial_parameters.copy(), self.horizon_)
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

    def _set_up_control(self, control_problem: _ControlProblem) -> None:
        """Derive what the solver needs from the optimal control problem.

        This happens once per compiled problem.

        Args:
            control_problem:
                The optimal control problem.
        """
        del control_problem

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

    def _get_control_problem(self, problem: ProblemSpec) -> _ControlProblem:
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
    def _get_single_symbols(problem: ProblemSpec) -> list[Expression]:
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
    def _check_supported(problem: ProblemSpec) -> None:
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
    def _lower_bounds(problem: ProblemSpec, indices: Sequence[int] | npt.NDArray[np.intp]) -> Array:
        """Return the lower bound of the states at indices.

        It is 0 for nonnegative domains and minus infinity for others.
        """
        lower = np.full(problem.states.size, -np.inf)
        for entry in problem.states.entries:
            if entry.domain in NONNEGATIVE_DOMAINS:
                lower[entry.indices] = 0.0
        return lower[list(indices)]

    @staticmethod
    def _get_objective_controls(problem: ProblemSpec, symbols: Sequence[Expression]) -> tuple[_Control, ...]:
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
    def _controls(problem: ProblemSpec, symbols: Sequence[Expression]) -> tuple[_Control, ...]:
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

    @abstractmethod
    def _solve(self, x0: Array, p: Array, horizon: float) -> _ControlSolution:
        """Return the optimal solution from an initial state over a horizon.

        Args:
            x0:
                The initial state vector.

            p:
                The parameter vector.

            horizon:
                The end of the run.

        Returns:
            solution:
                The optimal solution.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError
