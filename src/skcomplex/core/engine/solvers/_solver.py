"""Base of the solvers of the compiler's problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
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
from ..types import StepFunction
from ._base import RESTART, BaseSolver, _EventLocator, _History


class _RenewalClock:
    """A clock of the next renewal time of every member of every renewal law."""

    def __init__(
        self,
        problem: Problem,
        rng: np.random.Generator,
        locator: _EventLocator,
    ) -> None:
        self.problem = problem
        self.rng = rng
        self.locator = locator
        self.following: list[Array] = []
        keys = [law.states[:, 0].tobytes() if law.states.size else id(law) for law in problem.renewals]
        self.rivals = [[other for other, key in enumerate(keys) if key == own] for own in keys]

    def begin(self, t: float, x: Array, p: Array) -> None:
        """Draw the first renewal time of every member, once, from the states at the start.

        Args:
            t:
                The start time.

            x:
                The state vector.

            p:
                The parameter vector.
        """
        if self.following:
            return
        for law in self.problem.renewals:
            self.following.append(law.apply(RunState(t, x, p, self.rng)).values_)

    def get_earliest(self) -> float:
        """Return the earliest pending renewal time of any member.

        Returns:
            time:
                The earliest renewal time, or infinity without renewal laws.
        """
        return min((float(np.min(times)) for times in self.following if times.size), default=math.inf)

    def _fire_pass(self, limits: list[Array], x: Array, p: Array) -> tuple[Array, bool]:
        """Fire once every member whose next renewal is due first.

        A member is due when its next renewal is at most its limit and comes first among its laws.
        """
        state, fired = x, False
        for index, law in enumerate(self.problem.renewals):
            times = self.following[index]
            first = np.min([self.following[other] for other in self.rivals[index]], axis=0)
            due = np.flatnonzero((times <= limits[index]) & (times <= first))
            if not due.size:
                continue
            state, following, record = law._fire(times[due], due, state, p, self.rng)
            times[due] = following
            self.locator.records.append(record)
            fired = True
        return state, fired

    def fire_until(self, until: float, x: Array, p: Array) -> Array:
        """Fire every renewal up to a time and return the state after them.

        Each member fires in time order.

        Args:
            until:
                The last time a renewal fires at.

            x:
                The state vector.

            p:
                The parameter vector.

        Returns:
            state:
                The state after the renewals.
        """
        limits = [np.full(law.members, until) for law in self.problem.renewals]
        state, fired = x, True
        while fired:
            state, fired = self._fire_pass(limits, state, p)
        return state

    def _get_member_stops(self, end: float, size: int) -> Array:
        """Return the time every state component advances to.

        It is the next renewal of its member, or the end.
        """
        stops = np.full(size, end)
        for law, times in zip(self.problem.renewals, self.following, strict=True):
            if law.states.size:
                stops[law.states] = np.minimum(stops[law.states], np.minimum(times, end)[:, np.newaxis])
        return stops

    def advance_members(self, t: float, end: float, x: Array, p: Array, step: StepFunction) -> Array:
        """Advance members that do not interact.

        Each takes its own steps that end at its renewals.

        Args:
            t:
                The current time.

            end:
                The time to advance to.

            x:
                The state vector.

            p:
                The parameter vector.

            step:
                The step `step(t, x, p, h)` with one step length per state component.

        Returns:
            state:
                The state at `end`.
        """
        clock = np.full(x.size, t)
        state = x
        while True:
            stops = self._get_member_stops(end, x.size)
            lengths = stops - clock
            if np.any(lengths > 0):
                state = step(float(np.min(clock)), state, p, lengths)
            clock = stops
            if self.get_earliest() > end:
                return state
            limits = [
                clock[law.states[:, 0]] if law.states.size else np.full(law.members, end)
                for law in self.problem.renewals
            ]
            state, _ = self._fire_pass(limits, state, p)

    def advance_split(self, t: float, end: float, x: Array, p: Array, step: StepFunction) -> Array:
        """Advance interacting members together.

        The step is split at every renewal time inside it.

        Args:
            t:
                The current time.

            end:
                The time to advance to.

            x:
                The state vector.

            p:
                The parameter vector.

            step:
                The step `step(t, x, p, h)` with one step length per state component.

        Returns:
            state:
                The state at `end`.
        """
        time, state = t, x
        while (renewal := self.get_earliest()) <= end:
            if renewal > time:
                state = step(time, state, p, np.full(x.size, renewal - time))
                time = renewal
            state = self.fire_until(renewal, state, p)
        if end > time:
            state = step(time, state, p, np.full(x.size, end - time))
        return state


class Solver(BaseSolver[Problem]):
    """An abstract solver of the problems that the general compiler builds.

    It runs what every problem of the general compiler may hold besides its laws: events, renewals, delays, and boundary
    laws, such as a ball that bounces when its height reaches 0, and it reads the objective of a static system. Every
    call of `apply` reads the current parameters, so a change of a parameter applies from the next call, and the
    boundary laws apply after every inner step. It is the base of the solvers of epidemics, chemical reactions, and
    circuits.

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
        """Return the function that gives the objective of a static system and its slope.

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
        printed = ExpressionPrinter(time=problem.time, compiled=True).prepare(arguments).apply(expressions).code_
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
        for bound in _EventLocator._find_bounds(problem, t, until):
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
            self.locator_.records.extend(recorder.apply(RunState(t, x, p, self.random_state_)).values_)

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
        self.locator_ = _EventLocator(problem)
        for recorder in problem.activities:
            recorder.prepare()
        self.renewals_ = _RenewalClock(problem, self.random_state_, self.locator_) if problem.renewals else None
        self.history_: _History | None = None
        step = self.get_params(deep=False).get('dt')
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
