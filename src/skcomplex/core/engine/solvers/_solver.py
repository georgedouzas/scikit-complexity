"""Base of the solvers of the compiler's problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import warnings
from collections.abc import Callable

import numpy as np
from sage.all__sagemath_symbolics import Expression, diff

from ...enums import NoiseKind
from ...errors import SolverError
from ...types import Array, VectorFunction
from .._utils import symbols_of
from ..compile._observables import ObservableEvaluator
from ..problems import Problem, RunState
from ..problems._expression_printer import ExpressionPrinter
from ..problems._problem import _Accelerated
from ._base import BaseSolver
from ._event_locator import EventLocator
from ._history import RESTART, History
from ._renewals import RenewalClock


class Solver(BaseSolver[Problem]):
    """An abstract solver of the problems that the general compiler builds.

    It runs what every problem of the general compiler may hold besides its laws: events, renewals, delays, and boundary
    laws, such as a ball that bounces when its height reaches 0, and it reads the objective of a static system. Every
    call of `run` reads the current parameters, so a change of a parameter applies from the next call, and the boundary
    laws apply after every inner step. It is the base of the solvers of epidemics, chemical reactions, and circuits.

    Read more in the user guide, under Solvers.

    See Also:
        BaseSolver: The base of every solver.
        ScipyODESolver: The default solver of continuous flows.

    Examples:
        >>> from skcomplex.core.engine.solvers import RungeKuttaSolver, Solver
        >>> isinstance(RungeKuttaSolver(), Solver)
        True
    """

    def _check_capabilities(self, problem: Problem) -> None:
        """Raise an error for features of a problem that the stepper lacks.

        The features are renewal laws or fractional noise.
        """
        name = type(self).__name__
        tags = self.get_tags().solver_tags
        if problem.renewals and not (tags is not None and tags.renewing):
            error_msg = (
                f'{name} does not fire renewal laws. Use RungeKuttaSolver for rate laws, SDESolver for noise laws, '
                'or RenewalSolver for renewal laws alone.'
            )
            raise SolverError(error_msg)
        if problem.fractional and not (tags is not None and NoiseKind.FRACTIONAL in tags.noise):
            laws = ', '.join(dict.fromkeys(rows.law for rows in problem.fractional))
            error_msg = (
                f'{name} draws independent Wiener increments, but the {laws} needs correlated increments. Use the '
                'fractional Euler-Maruyama stepper, FractionalEulerMaruyamaSolver.'
            )
            raise SolverError(error_msg)

    def _get_objective_function(self, problem: Problem) -> Callable[[Array, Array], tuple[float, Array]]:
        """Return the function that gives the objective of a static system and its slope over the target states.

        It turns the sum of the objective laws, such as the energy `(x - 2)^2` of a ball in a well, into a function
        that the solvers of objectives minimise, follow down, or sample by their Boltzmann weight.
        """
        objective = problem.objective
        if not isinstance(objective, Expression):
            error_msg = f'{type(self).__name__} minimises an objective, but the problem has no objective law.'
            raise SolverError(error_msg)
        sources = ObservableEvaluator(problem)._get_scalar_sources()
        positions = {index: item for item, (vector, index) in sources.items() if vector == 'x'}
        missing = [int(index) for index in problem.objective_targets if int(index) not in positions]
        if missing:
            error_msg = (
                f'The objective is minimised over the state positions {missing}, which belong to group members. '
                'Minimise over the states of single elements.'
            )
            raise SolverError(error_msg)
        targets = [positions[int(index)] for index in problem.objective_targets]
        expressions = [objective, *(diff(objective, item) for item in targets)]
        arguments = sorted(symbols_of(expressions) - {problem.time}, key=str)
        unknown = [item for item in arguments if item not in sources]
        if unknown:
            error_msg = f'The objective reads {unknown}, which are no states or parameters of single elements.'
            raise SolverError(error_msg)
        printed = ExpressionPrinter(time=problem.time, compiled=True).prepare(arguments).run(expressions).code_
        if not callable(printed):
            error_msg = f'A compiled printer returns a function, not a {type(printed).__name__}.'
            raise SolverError(error_msg)
        reads = [sources[item] for item in arguments]

        def evaluate(x: Array, p: Array) -> tuple[float, Array]:
            values = printed(0.0, *(x[index] if vector == 'x' else p[index] for vector, index in reads))
            return float(np.real(values[0])), np.real(np.asarray(values[1:], dtype=complex)).astype(float)

        return evaluate

    def _get_drift(self) -> VectorFunction:
        """Return the drift `f(t, x, p)` of the problem.

        An error is raised for a problem without one.
        """
        drift = self.problem_.drift
        if drift is None:
            error_msg = f'{type(self).__name__} integrates a drift, but the problem has none.'
            raise SolverError(error_msg)
        return drift

    def _get_diffusion(self) -> VectorFunction:
        """Return the diffusion `g(t, x, p)` of the problem.

        An error is raised for a problem without one.
        """
        diffusion = self.problem_.diffusion
        if diffusion is None:
            error_msg = f'{type(self).__name__} integrates noise, but the problem has no diffusion.'
            raise SolverError(error_msg)
        return diffusion

    def _get_bounded(self, t: float, x: Array, p: Array) -> Array:
        """Return a state after the boundary laws of the problem.

        Without boundary laws, the state itself is returned.
        """
        boundary = self.problem_.boundary
        return x if boundary is None else boundary(t, x, p)

    def _advance_renewals(
        self,
        t: float,
        x: Array,
        p: Array,
        until: float,
        *,
        dt: float,
        step: Callable[[float, Array, Array, Array], Array],
    ) -> Array:
        """Integrate with fixed steps that stop at renewals and breakpoints.

        The steps stop at the renewals of every member and at the breakpoints of inputs. Members that do not interact
        take steps on their own clocks, and interacting members split every step at each renewal time inside it.
        """
        problem, clock = self.problem_, self.renewals_
        if problem.delays or problem.events or clock is None:
            error_msg = f'{type(self).__name__} does not combine renewal laws with delays or events in one system.'
            raise SolverError(error_msg)
        clock.begin(t, x, p)
        advance = clock.advance_split if problem.has_group_sums else clock.advance_members
        state, time = x.copy(), t
        for bound in EventLocator._find_bounds(problem, t, until):
            while time < bound - RESTART * max(1.0, abs(bound)):
                end = min(time + dt, bound)
                state, time = advance(time, end, state, p, step), end
            time = bound
        return state

    def _record_activity(self, t: float, x: Array, p: Array, *, first: bool = False) -> None:
        """Add the events that the activities of a state close to the records of the run.

        The first state is read once per run, at the start of the first advance.
        """
        for recorder in self.problem_.activities:
            if first and recorder.steps_:
                continue
            self.locator_.records.extend(recorder.run(RunState(t, x, p, self.rng_)).values_)

    @staticmethod
    def _warm_loops(accelerated: _Accelerated, x: Array, p: Array, drawn: tuple[np.random.Generator, ...]) -> None:
        """Call every compiled stepper loop of a problem once.

        Each loop thus finishes compiling before a run.
        """
        rng = np.random.default_rng(0)
        empty = np.zeros(0, dtype=np.int64)
        if accelerated.rk4 is not None:
            accelerated.rk4(0.0, x, p, 0.0, 1.0)
        if accelerated.velocity_verlet is not None:
            accelerated.velocity_verlet(0.0, x, p, 0.0, 1.0, empty, empty)
        if accelerated.yoshida4 is not None:
            accelerated.yoshida4(0.0, x, p, 0.0, 1.0, empty, empty, np.ones(1))
        if accelerated.euler_maruyama is not None:
            accelerated.euler_maruyama(0.0, x, p, 0.0, 1.0, rng)
        if accelerated.gillespie is not None:
            accelerated.gillespie(0.0, x, p, 0.0, rng)
        if accelerated.iterate is not None:
            accelerated.iterate(0.0, x, p, 0.0, *drawn)

    def _warm(self, problem: Problem) -> None:
        """Call every numeric function of the problem once.

        Compiled backends thus finish compiling before a run.
        """
        x, p = self.initial_state_.copy(), problem.initial_parameters.copy()
        drawn = (np.random.default_rng(0),) if problem.stochastic else ()
        for function in (problem.drift, problem.diffusion, problem.propensities, problem.boundary):
            if function is not None:
                function(0.0, x, p)
        if problem.update is not None:
            problem.update(0.0, x, p, *drawn)
        if problem.accelerated is not None:
            self._warm_loops(problem.accelerated, x, p, drawn)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the stepper for a problem and call its numeric functions once.

        Compiled backends thus compile.

        Args:
            context:
                The compiled problem.

        Raises:
            SolverError:
                The problem has a form the stepper does not solve, or renewal laws or fractional noise it does not
                integrate.
        """
        super()._prepare(context)
        problem = self.problem_
        self._check_capabilities(problem)
        self.locator_ = EventLocator(problem)
        for recorder in problem.activities:
            recorder.prepare()
        self.renewals_ = RenewalClock(problem, self.rng_, self.locator_) if problem.renewals else None
        self.history_: History | None = None
        step = getattr(self, 'dt', None)
        limit = problem.stable_step
        held = self.get_tags().solver_tags
        implicit = held is not None and held.implicit
        if limit is not None and step is not None and step > limit and not implicit:
            warning_msg = (
                f'{type(self).__name__} takes steps of {step}, above the stability limit {limit:.6g} of the diffusion '
                f"of the fields. Use dt <= {limit:.6g}, ScipyODESolver(method='BDF') or ScipyODESolver(method='Radau') "
                'for finite-difference and finite element fields, or SplitSolver for '
                'spectral fields.'
            )
            warnings.warn(warning_msg, UserWarning, stacklevel=2)
        self._warm(problem)

    def _collect(self) -> None:
        """Set the events recorded since the last run and the time of a terminal event.

        The recorded events are then forgotten.
        """
        locator = self.locator_
        self.events_, locator.records = locator.records, []
        self.stopped_at_ = locator.stopped_at
