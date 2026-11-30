"""Define the base of the solvers."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import bisect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq

from ..._tags import SystemTags, Tags, check_compatible
from ...base import BaseConfig
from ...errors import ContextError, SolverError, ValidationError
from ...types import Array, Indices
from ..problems import BaseProblem, BaseRecord, Problem, RunState
from ..problems._draw_recorder import DrawRecorder
from ..problems._event_kernel import EventKernel
from ..types import BoundaryFunction, Interpolant, InterpolatingStepFunction
from ._step import Step

RESTART = 1e-12
SEPARATION = 1e-10


@dataclass(frozen=True)
class _EventRecord(BaseRecord):
    """The record of an event that happened during a run.

    Args:
        label:
            The name of the event.

        time:
            The time of the crossing.

        before:
            The state vector at the crossing, before the reset.

        after:
            The state vector after the reset.

        member:
            The member of the group whose event it is, or `None` for an event of single elements.
    """

    label: str
    time: float
    before: Array
    after: Array
    member: int | None = None


class _EventLocator:
    """A locator of the events within a step, which applies their resets."""

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.records: list[BaseRecord] = []
        self.stopped_at: float | None = None
        self._last: dict[tuple[str, int | None], float] = {}
        self._tied: list[int] = []
        self._slots = [
            (index, member)
            for index, event in enumerate(problem.events)
            for member in (range(event.members) if event.members else (None,))
        ]
        self._slot_of = {slot: position for position, slot in enumerate(self._slots)}

    @staticmethod
    def _get_member_event(event: EventKernel, member: int) -> EventKernel:
        """Return the event of one member of a group.

        Its guard and reset are those of the member.
        """
        reset = event.reset

        def guard(t: float, x: Array, p: Array) -> float:
            return float(np.asarray(event.guard(t, x, p))[member])

        def apply(t: float, x: Array, p: Array) -> Array:
            return x.copy() if reset is None else reset(t, x, p, member)

        return EventKernel(event.label, guard, apply, event.direction, event.terminal).prepare()

    @staticmethod
    def _get_crossed(direction: int, g0: Array, g1: Array) -> Array:
        """Return whether guards cross zero in their direction between two values.

        There is one result per member.
        """
        upwards = (g0 < 0) & (g1 >= 0)
        downwards = (g0 > 0) & (g1 <= 0)
        return np.asarray((direction >= 0) & upwards | (direction <= 0) & downwards)

    def get_crossing(
        self,
        t0: float,
        t1: float,
        x0: Array,
        x1: Array,
        *,
        p: Array,
        interpolant: Interpolant,
        include_hidden: bool = True,
    ) -> tuple[float, int] | None:
        """Return the earliest event crossing in a step.

        It comes with its time and the index of its event. An event of the members of a group crosses once per member,
        and each member has its own index. The events that cross with the earliest one, within the minimum separation,
        are kept for `apply`, since their guards have changed sign by the time the run restarts.

        Args:
            t0:
                The start of the step.

            t1:
                The end of the step.

            x0:
                The state at the start.

            x1:
                The state at the end.

            p:
                The parameter vector.

            interpolant:
                The state as a function of time within the step.

            include_hidden:
                Whether to locate hidden events, which only restart adaptive integrators at switches of the drift.
                Fixed-step integrators step over those switches, so they leave them out.

        Returns:
            crossing:
                The time and the event index, or `None` when no guard crosses zero in its direction.
        """
        found: list[tuple[float, int]] = []
        for index, event in enumerate(self.problem.events):
            if event.hidden and not include_hidden:
                continue
            g0 = np.atleast_1d(np.asarray(event.guard(t0, x0, p), dtype=float))
            g1 = np.atleast_1d(np.asarray(event.guard(t1, x1, p), dtype=float))
            for member in np.flatnonzero(self._get_crossed(event.direction, g0, g1)):
                slot = int(member) if event.members else None
                single = event if slot is None else self._get_member_event(event, slot)
                time = (
                    t1
                    if g1[member] == 0
                    else self._get_past_root(single, float(g0[member]), t0, t1, p=p, interpolant=interpolant)
                )
                found.append((time, self._slot_of[(index, slot)]))
        if not found:
            return None
        earliest = min(found, key=lambda item: item[0])
        reach = earliest[0] + SEPARATION * max(1.0, abs(earliest[0]))
        self._tied = [slot for time, slot in found if time <= reach and slot != earliest[1]]
        return earliest

    @staticmethod
    def _get_past_root(
        event: EventKernel,
        g0: float,
        t0: float,
        t1: float,
        *,
        p: Array,
        interpolant: Interpolant,
    ) -> float:
        """Return the root of a guard in a step, moved just past it.

        The guard has already changed sign there.
        """

        def guard(s: float) -> float:
            return float(event.guard(s, interpolant(s), p))

        time = brentq(guard, t0, t1, xtol=1e-13, rtol=1e-12)
        nudge = 1e-15 * max(1.0, abs(time))
        while time < t1 and np.sign(guard(time)) == np.sign(g0):
            time, nudge = min(t1, time + nudge), 2 * nudge
        return time

    def _fire(self, time: float, index: int, state: Array, p: Array) -> Array:
        """Apply the reset of one event at its time and record it.

        A terminal event stops the run.
        """
        position, member = self._slots[index]
        event = self.problem.events[position]
        if event.hidden:
            return state.copy()
        last = self._last.get((event.label, member))
        if last is not None and time - last < SEPARATION * max(1.0, abs(time)):
            error_msg = (
                f'Event {event.label} fired again at t = {time} right after its previous firing, which signals '
                'chattering. Change the reset so that the guard leaves zero, or end the run with a terminal event.'
            )
            raise SolverError(error_msg)
        self._last[(event.label, member)] = time
        single = event if member is None else self._get_member_event(event, member)
        after = single.apply(RunState(time, state, p)).values_
        self.records.append(_EventRecord(event.label, time, state.copy(), after.copy(), member))
        if event.terminal:
            self.stopped_at = time
        return after

    def apply(self, time: float, index: int, state: Array, p: Array) -> Array:
        """Apply the resets of an event and the events tied with it.

        They apply in the order the system declares them. Every reset reads the state the one before it left. A terminal
        event stops the run after the resets of its step.

        Args:
            time:
                The time of the crossing.

            index:
                The index of the event, as the crossing returns it.

            state:
                The state at the crossing.

            p:
                The parameter vector.

        Returns:
            state:
                The state after the resets.

        Raises:
            SolverError:
                The event fires again within the minimum separation, which signals chattering.
        """
        after = state
        for slot in sorted((index, *self._tied)):
            after = self._fire(time, slot, after, p)
        self._tied = []
        return after

    @staticmethod
    def _find_bounds(problem: Problem, t: float, until: float) -> list[float]:
        """Return the breakpoints between two times followed by the end time.

        Args:
            problem:
                The compiled problem.

            t:
                The start time.

            until:
                The end time.

        Returns:
            bounds:
                The times a step must not cross, in increasing order.
        """
        return [*problem.breakpoints.get_between(t, until), until]

    @staticmethod
    def _find_left_limit(bound: float) -> float:
        """Return the last time before a bound.

        Inputs that jump at the bound still take their earlier value there.

        Args:
            bound:
                The bound.

        Returns:
            time:
                The largest float below the bound.
        """
        return float(np.nextafter(bound, -math.inf))

    @staticmethod
    def _find_smallest_delay(problem: Problem) -> float:
        """Return the smallest delay of a problem, or infinity without delays.

        Args:
            problem:
                The compiled problem.

        Returns:
            delay:
                The smallest delay.
        """
        return min((delay.minimum for delay in problem.delays), default=math.inf)


class _History:
    """A record of the past states of a run, and the history given before its start."""

    def __init__(self, problem: Problem, start: float, state: Array, *, extrapolate: bool = False) -> None:
        self.start = start
        self.extrapolate = extrapolate
        self.initial = state.copy()
        self.declared: dict[int, tuple[Callable[[float], object], int] | float] = {}
        for name, value in problem.history.items():
            entry = problem.states.get_entry(name)
            for offset in range(entry.size):
                if callable(value):
                    self.declared[entry.start + offset] = (value, offset)
                    continue
                values = np.ravel(np.asarray(value, dtype=float))
                self.declared[entry.start + offset] = float(values[offset % values.size])
        self.starts: list[float] = []
        self.segments: list[tuple[float, float, Interpolant]] = []
        self.span = max((delay.minimum for delay in problem.delays), default=0.0)

    def add(self, first: float, last: float, interpolant: Interpolant) -> None:
        """Add the states between two times.

        Segments older than any delay can reach are dropped.

        Args:
            first:
                The start of the segment.

            last:
                The end of the segment.

            interpolant:
                The function that returns the state vector at a time of the segment.
        """
        self.starts.append(first)
        self.segments.append((first, last, interpolant))

    def truncate(self, time: float) -> None:
        """End the last segment at a time.

        An example is the time of an event that changed the state.

        Args:
            time:
                The new end of the last segment.
        """
        if self.segments:
            first, _, interpolant = self.segments[-1]
            self.segments[-1] = (first, time, interpolant)

    def _get_declared(self, index: int, time: float) -> float:
        """Return a component of the declared history at a time before the start."""
        value = self.declared[index]
        if isinstance(value, tuple):
            function, offset = value
            values = np.ravel(np.asarray(function(time), dtype=float))
            return float(values[offset % values.size])
        return float(value)

    def get_value(self, time: float, indices: Indices) -> Array:
        """Return state components at a past time.

        They come from the run or from the declared history before the start.

        Args:
            time:
                The past time.

            indices:
                The flat state indices.

        Returns:
            values:
                The values of the components.

        Raises:
            SolverError:
                The time is after the last recorded segment, and the history does not extrapolate.
        """
        if time <= self.start:
            return np.asarray(
                [
                    self._get_declared(index, time) if index in self.declared else self.initial[index]
                    for index in map(int, indices)
                ],
                dtype=float,
            )
        position = bisect.bisect_right(self.starts, time) - 1
        if position < 0:
            return self.initial[indices]
        _, last, interpolant = self.segments[position]
        if self.extrapolate:
            return np.asarray(interpolant(time), dtype=float)[indices]
        if time > last + 1e-9 * max(1.0, abs(last)):
            error_msg = (
                f'A delay reads the state at t = {time}, after the last integrated time {last}. Keep solver steps '
                'below the smallest delay.'
            )
            raise SolverError(error_msg)
        return np.asarray(interpolant(min(time, last)), dtype=float)[indices]

    @staticmethod
    def _copy_with_delays(problem: Problem, history: '_History | None', t: float, x: Array, p: Array) -> Array:
        """Return the parameter vector with every delayed state read from the history.

        Args:
            problem:
                The compiled problem.

            history:
                The history of the run, or `None` without delays.

            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector.

        Returns:
            parameters:
                The parameters with the hidden parameters of delays filled.
        """
        if history is None or not problem.delays:
            return p
        filled = p.copy()
        for delay in problem.delays:
            filled[delay.parameters] = history.get_value(t - max(delay.tau(t, x, p), 0.0), delay.states)
        return filled

    @staticmethod
    def _open_history(problem: Problem, history: '_History | None', t: float, x: Array) -> '_History | None':
        """Return the history of a run.

        When the problem has delays and none is kept yet, it is started at a time and state.

        Args:
            problem:
                The compiled problem.

            history:
                The history kept so far, or `None`.

            t:
                The start time.

            x:
                The state at the start.

        Returns:
            history:
                The history, or `None` without delays.
        """
        if problem.delays and history is None:
            return _History(problem, t, x)
        return history


class BaseSolver[P: BaseProblem](BaseConfig[P, Step]):
    """An abstract solver, which moves a compiled problem forward in time.

    A system turns its laws into a problem of one form, such as ordinary differential equations, and a solver moves that
    problem from one time to the next, such as the `ScipyODESolver` that `LogisticGrowthSystem` picks.
    `prepare(problem)` readies it for a problem, and `apply(step)` moves the state of a `Step` from its time to its
    end time and keeps the state there in `state_`. The last call `apply(step, final=True)` frees what `prepare` took,
    such as an outside program. A subclass writes the private methods `_get_tags` and `_advance`,
    and checks its options in `_check`, which `prepare` and the `prepare` of a system that holds it call first. A
    solver with several schemes takes the scheme as `method`, with its settings in `method_params`, as scikit-learn
    pairs `metric` with `metric_params`, and lists them in the private class attribute `_methods`. A solver that draws
    random numbers whatever laws it solves, such as a Monte Carlo run of particles, states it through its tags, in
    `solver_tags.draws`. Solvers move the populations of an ecosystem, the spins of a magnet, and the prices of a
    market.

    Read more in the user guide, under Solvers.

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
        Step: The step a solver moves.

    Examples:
        >>> from skcomplex.core.engine.solvers import BaseSolver
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> solver = LogisticGrowthSystem().prepare().system_.solver_
        >>> isinstance(solver, BaseSolver), type(solver).__name__
        (True, 'ScipyODESolver')
    """

    problem_: P
    rng_: np.random.Generator
    initial_state_: Array
    events_: list[BaseRecord]
    stopped_at_: float | None
    snapshot_: object | None
    agents_: Mapping[str, list[object]]
    state_: Array
    draw_recorder_: DrawRecorder | None
    _methods: ClassVar[Mapping[str, Mapping[str, object]]] = {}

    def _get_method_params(self) -> dict[str, object]:
        """Return the settings of the method, the defaults updated by `method_params`."""
        method = str(getattr(self, 'method', ''))
        return {**self._methods.get(method, {}), **(getattr(self, 'method_params', None) or {})}

    def _check(self) -> None:
        """Raise an error for an unknown method or an unknown setting of the method.

        A solver with several methods lists each of them in `_methods` with the defaults of its settings. A solver
        without methods checks nothing here.

        Raises:
            ValidationError:
                The method is unknown, `method_params` is not a dict, or it has a key the method does not take.
        """
        super()._check()
        if not self._methods:
            return
        name, method = type(self).__name__, getattr(self, 'method', None)
        if method not in self._methods:
            error_msg = f'The method of {name} is {method!r}. Use one of {", ".join(map(repr, self._methods))}.'
            raise ValidationError(error_msg)
        params = getattr(self, 'method_params', None)
        if params is None:
            return
        if not isinstance(params, Mapping):
            error_msg = f'The method_params of {name} are {params!r}. Give a dict of the settings of the method.'
            raise ValidationError(error_msg)
        settings = self._methods[str(method)]
        unknown = [key for key in params if key not in settings]
        if unknown:
            takes = f'takes {", ".join(settings)}' if settings else 'takes no settings'
            error_msg = f'{name} has the unknown key {unknown[0]!r} in `method_params`. The method {method!r} {takes}.'
            raise ValidationError(error_msg)

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps.

        They are its form, and the times, spaces, laws, noise, and orders it runs.

        A subclass returns `Tags('solver', solver_tags=SolverTags(...))`.

        Returns:
            tags:
                The tags of the solver.

        Raises:
            NotImplementedError:
                The subclass does not implement the hook.
        """
        raise NotImplementedError

    def _prepare(self, context: P | None) -> None:
        """Prepare the solver for a problem.

        The random number generator comes from its random state.

        Args:
            context:
                The problem.

        Raises:
            ContextError:
                No problem is passed.

            TagError:
                The problem has a form the tags of the solver do not take.

        """
        if context is None:
            error_msg = f'{type(self).__name__} prepares on a compiled problem. Pass the problem to `prepare`.'
            raise ContextError(error_msg)
        problem = context
        form = SystemTags(form=str(problem.form), laws=None, law_forms=None, randomness=None)
        check_compatible(self, Tags('system', system_tags=form))
        self.problem_ = problem
        self.rng_ = self._get_generator(problem)
        if isinstance(problem, Problem):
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

    @staticmethod
    def _get_generator(problem: BaseProblem) -> np.random.Generator:
        """Return the generator of the random state of the run of a problem.

        For a seed, it is spawned from its seed sequence.
        """
        if isinstance(problem.random_state, np.random.Generator):
            return problem.random_state
        return np.random.default_rng(np.random.SeedSequence(problem.random_state).spawn(1)[0])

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

    def _apply(self, inputs: Step | None) -> None:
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
            error_msg = f'{type(self).__name__} runs on a step. Pass the step to `apply`.'
            raise ValidationError(error_msg)
        t, x, p, until = inputs.t, inputs.x, inputs.p, inputs.until
        self.state_ = self._advance(t, x, p, until) if until > t else x
        self._collect()

    @staticmethod
    def _is_hybrid(problem: Problem, t: float, until: float) -> bool:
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
    def _reject_hybrid(problem: Problem, solver: str) -> None:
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
                f'{solver} does not integrate delays or events. Use ScipyODESolver or RungeKuttaSolver for ODEs and '
                'SDESolver for SDEs.'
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
        locator: _EventLocator,
        history: _History | None,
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
        smallest = _EventLocator._find_smallest_delay(problem)
        if dt > smallest:
            error_msg = f'The step dt = {dt} of the solver exceeds the smallest delay {smallest}. Take a smaller step.'
            raise SolverError(error_msg)
        state, time = x.copy(), t
        for bound in _EventLocator._find_bounds(problem, t, until):
            ceiling = _EventLocator._find_left_limit(bound)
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
