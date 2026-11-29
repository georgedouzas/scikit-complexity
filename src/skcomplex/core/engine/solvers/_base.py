"""Define the base of the solvers."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping
from typing import ClassVar

import numpy as np

from ...base import BaseConfig
from ...components import Tags
from ...enums import FormKind
from ...errors import ContextError, SolverError, ValidationError
from ...types import Array
from ..backends import SupportSpec
from ..problems import BaseProblemSpec, BaseRecordSpec, ProblemSpec
from ..problems._draw_recorder import DrawRecorder
from ..types import BoundaryFunction, InterpolatingStepFunction
from ._event_locator import EventLocator
from ._history import RESTART, History
from ._step_spec import StepSpec


class BaseSolver[P: BaseProblemSpec](BaseConfig[P, StepSpec]):
    """An abstract solver, which moves a compiled problem forward in time.

    A system turns its laws into a problem of one form, such as ordinary differential equations, and a solver moves that
    problem from one time to the next, such as the `ScipyODESolver` that `LogisticGrowthSystem` picks.
    `prepare(problem)` readies it for a problem, and `run(step)` moves the state of a `StepSpec` from its time to its
    end time and keeps the state there in `state_`. The last call `run(step, final=True)` frees what `prepare` took,
    such as an outside program. A subclass writes the private methods `_get_form`, `_get_support`, and `_advance`,
    and checks its options in `_check`, which `prepare` and the `prepare` of a system that holds it call first. A
    solver that draws random numbers whatever laws it solves, such as a Monte Carlo run of particles, sets the class
    attribute `draws`. Solvers move the populations of an ecosystem, the spins of a magnet, and the prices of a market.

    Read more in the user guide, under Solvers.

    Args:
        random_state:
            The seed or generator of stochastic solvers. A seed starts a stream spawned from
            `np.random.SeedSequence(random_state)`, so the dynamics never repeat the numbers that
            `np.random.default_rng(random_state)` gives a factory or a user for initial states. A generator is used
            as it is.

        until:
            The end time of the run the solver prepares for, infinite for a run that goes on until it is stopped,
            which solvers that plan or draw a whole run read.

    Attributes:
        problem_:
            The problem the solver is prepared to.

        rng_:
            The random number generator of stochastic solvers.

        initial_state_:
            The state vector of the first frame, which solvers that derive states fill in.

        events_:
            The events of the last run, in the order they happened.

        stopped_at_:
            The time at which a terminal event ended the run, or `None` while it goes on.

        snapshot_:
            The state the solver keeps outside the state vector, such as agents, after the last run, or `None`.

        agents_:
            The views of the agents alive after the last run, as rules receive them, by path of their agent group.

        state_:
            The state vector at the end time of the last step.

        draw_recorder_:
            The recorder that keeps or replays the named draws and jump firings of the run, which the simulation sets
            after preparing the solver, or `None` for a run that neither records nor replays.

    See Also:
        Solver: The base of the solvers of the general compiler.
        StepSpec: The step a solver moves.

    Examples:
        >>> from skcomplex.core.engine.solvers import BaseSolver
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> solver = LogisticGrowthSystem().prepare().system_.solver_
        >>> isinstance(solver, BaseSolver), type(solver).__name__
        (True, 'ScipyODESolver')
    """

    draws: ClassVar[bool] = False
    """Whether the solver draws random numbers whatever the laws it solves."""

    problem_: P
    rng_: np.random.Generator
    initial_state_: Array
    events_: list[BaseRecordSpec]
    stopped_at_: float | None
    snapshot_: object | None
    agents_: Mapping[str, list[object]]
    state_: Array
    draw_recorder_: DrawRecorder | None

    def __init__(self, *, random_state: int | np.random.Generator | None = None, until: float = math.inf) -> None:
        self.random_state = random_state
        self.until = until

    @classmethod
    def _get_form(cls) -> FormKind | str:
        """Return the form the solver solves.

        Returns:
            form:
                The form.

        Raises:
            NotImplementedError:
                The subclass does not implement the hook.
        """
        raise NotImplementedError

    @classmethod
    def _get_forms(cls) -> frozenset[FormKind | str]:
        """Return the other forms the solver also solves, none by default."""
        return frozenset()

    @classmethod
    def _get_support(cls) -> SupportSpec:
        """Return the times, spaces, laws, noise, and orders the solver solves.

        Returns:
            support:
                What the solver solves.

        Raises:
            NotImplementedError:
                The subclass does not implement the hook.
        """
        raise NotImplementedError

    @classmethod
    def get_supported_tags(cls) -> Tags:
        """Return the capability tags the solver supports.

        They come from the classes of time, space, and laws it supports.

        Returns:
            tags:
                The supported times, spaces, and law kinds, where an empty field supports any value.

        Examples:
            >>> from skcomplex.core.engine.solvers import GillespieSolver
            >>> sorted(GillespieSolver.get_supported_tags().laws)
            ['jump', 'update']
        """
        return cls._get_support().get_tags()

    @classmethod
    def _is_stepwise(cls) -> bool:
        """Return whether the solver advances in whole steps.

        Frames of a stepwise solver are a positive integer number of steps apart. The solvers of discrete maps, agents,
        lattices, and Monte Carlo sampling are stepwise through their forms. A solver of a form defined outside the
        engine, such as rewriting, says so here.
        """
        return False

    @classmethod
    def _is_implicit(cls) -> bool:
        """Return whether the solver treats diffusion implicitly.

        Explicit stability limits then do not apply.
        """
        return False

    @classmethod
    def _is_renewing(cls) -> bool:
        """Return whether the solver fires renewal laws."""
        return False

    @classmethod
    def _is_fractional(cls) -> bool:
        """Return whether the solver integrates fractional noise."""
        return False

    @classmethod
    def _reads_inputs(cls) -> bool:
        """Return whether the solver reads the inputs of other partitions."""
        return False

    def _prepare(self, context: P | None) -> None:
        """Prepare the solver for a problem.

        The random number generator comes from its random state.

        Args:
            context:
                The problem.

        Raises:
            ContextError:
                No problem is passed.

            SolverError:
                The problem has a form the solver does not solve.
        """
        if context is None:
            error_msg = f'{type(self).__name__} prepares on a compiled problem. Pass the problem to `prepare`.'
            raise ContextError(error_msg)
        problem = context
        form = self._get_form()
        if problem.form != form and problem.form not in self._get_forms():
            error_msg = f'{type(self).__name__} solves the {form} form, but the problem has the {problem.form} form.'
            raise SolverError(error_msg)
        self.problem_ = problem
        self.rng_ = self._get_generator()
        if isinstance(problem, ProblemSpec):
            problem.stream.bind(self.rng_)
        self.initial_state_ = problem.initial_state.copy()
        self.events_ = []
        self.stopped_at_ = None
        self.snapshot_ = None
        self.agents_ = {}
        self.draw_recorder_ = None

    def _set_agent_values(self, name: str, value: object) -> bool:
        """Set a value of every agent of a group, and return whether the solver has it.

        The value is named by its group, such as `savers.rate`. Solvers that keep no agents have no such value.
        """
        del name, value
        return False

    def _get_generator(self) -> np.random.Generator:
        """Return the generator of the random state.

        For a seed, it is spawned from its seed sequence.
        """
        if isinstance(self.random_state, np.random.Generator):
            return self.random_state
        return np.random.default_rng(np.random.SeedSequence(self.random_state).spawn(1)[0])

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Advance the state from time `t` to time `until`.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The time to advance to, later than `t`.

        Returns:
            state:
                The state vector at time `until`.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError

    def _collect(self) -> None:
        """Set the events, the stop time, the snapshot, and the agents after a run.

        The base keeps none.
        """
        self.events_ = []

    def _run(self, inputs: StepSpec | None) -> None:
        """Advance the state of the step to its end time and keep it in `state_`.

        What the run produced is collected too. A step that does not go forward in time keeps its state unchanged, so a
        final run of no length releases the solver.

        Args:
            inputs:
                The step.

        Raises:
            ValidationError:
                No step is passed.
        """
        if inputs is None:
            error_msg = f'{type(self).__name__} runs on a step. Pass the step to `run`.'
            raise ValidationError(error_msg)
        t, x, p, until = inputs.t, inputs.x, inputs.p, inputs.until
        self.state_ = self._advance(t, x, p, until) if until > t else x
        self._collect()

    @staticmethod
    def _is_hybrid(problem: ProblemSpec, t: float, until: float) -> bool:
        """Check whether a problem needs the hybrid path between two times.

        It needs it for delays, events, or breakpoints.

        Args:
            problem:
                The compiled problem.

            t:
                The start time.

            until:
                The end time.

        Returns:
            hybrid:
                Whether the problem has delays, events, or breakpoints up to and at the end.
        """
        breaks = problem.breakpoints.get_between(t, math.nextafter(until, math.inf))
        return bool(problem.delays or problem.events or breaks)

    @staticmethod
    def _reject_hybrid(problem: ProblemSpec, solver: str) -> None:
        """Raise an error when a solver without a hybrid path receives delays or events.

        Args:
            problem:
                The compiled problem.

            solver:
                The name of the solver.

        Raises:
            SolverError:
                The problem has delays or events.
        """
        if problem.delays or problem.events:
            error_msg = (
                f'{solver} does not integrate delays or events. Use ScipyODESolver or RK4Solver for ODEs and '
                'EulerMaruyamaSolver, MilsteinSolver, or HeunSolver for SDEs.'
            )
            raise SolverError(error_msg)

    @staticmethod
    def _advance_fixed_steps(
        t: float,
        x: Array,
        p: Array,
        until: float,
        *,
        dt: float,
        locator: EventLocator,
        history: History | None,
        bounded: BoundaryFunction,
        take: InterpolatingStepFunction,
    ) -> Array:
        """Integrate with fixed steps that stop at breakpoints.

        Every step is recorded for delays, and events are located in it.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The time to advance to.

            dt:
                The largest step.

            locator:
                The event locator of the run.

            history:
                The history that delayed laws read, or `None` without delays.

            bounded:
                The boundary laws `bounded(t, x, p)`.

            take:
                The step `take(t, x, h, ceiling)` of a scheme, which returns the state after a step of length `h` and
                its interpolant over the step, and reads inputs no later than `ceiling`.

        Returns:
            state:
                The state vector at time `until`, or at a terminal event.

        Raises:
            SolverError:
                The step exceeds the smallest delay.
        """
        problem = locator.problem
        smallest = EventLocator._find_smallest_delay(problem)
        if dt > smallest:
            error_msg = f'The step dt = {dt} of the solver exceeds the smallest delay {smallest}. Take a smaller step.'
            raise SolverError(error_msg)
        state, time = x.copy(), t
        for bound in EventLocator._find_bounds(problem, t, until):
            ceiling = EventLocator._find_left_limit(bound)
            while time < bound - RESTART * max(1.0, abs(bound)):
                step = min(dt, bound - time)
                following, interpolant = take(time, state, step, ceiling)
                if history is not None:
                    history.add(time, time + step, interpolant)
                hit = (
                    locator.get_crossing(
                        time,
                        time + step,
                        state,
                        following,
                        p=p,
                        interpolant=interpolant,
                        include_hidden=False,
                    )
                    if problem.events
                    else None
                )
                if hit is not None:
                    time, index = hit
                    if history is not None:
                        history.truncate(time)
                    state = bounded(time, locator.apply(time, index, interpolant(time), p), p)
                    if locator.stopped_at is not None:
                        return state
                    continue
                state, time = bounded(time + step, following, p), time + step
            time = bound
        return state
