"""Take sections of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.problems import Layout, Problem
from ..engine.problems._event_kernel import EventKernel
from ..engine.runtime._simulations import Simulation
from ..engine.solvers import Solver
from ..engine.solvers._event_locator import _EventRecord
from ..enums import FormKind
from ..errors import AnalysisError
from ..types import Array
from ._base import _check_choice, _check_settings, _composite, _read_system, _validate_source
from ._utils import get_general_problem
from .types import DataSource

KINDS = ('poincare', 'stroboscopic')
SETTINGS = {
    'poincare': {'variables', 'state', 'value', 'direction', 'until', 'transient', 'solver', 'random_state'},
    'stroboscopic': {'variables', 'period', 'n_points', 'transient', 'solver', 'random_state'},
}
DIRECTIONS = (-1, 0, 1)
SECTION = '__section'


@dataclass(frozen=True)
class SectionResult:
    """A result of `section`, the states of a flow at a crossing or at each period.

    It holds the time and the state of every point of the section and the values of the read states there, such as a
    unit spring that crosses `x = 0` upward every `2 pi` with the speed 1. It reports the crossings of the orbit of a
    planet, a forced pendulum, and a heart rhythm.

    Read more in the user guide, under Analyse.

    Args:
        problem:
            The compiled problem of a Poincaré or stroboscopic section.

        times:
            The time of every point of a section.

        states:
            One state vector per point of a section.

        values:
            A mapping from the name of every read state to its values at the points of a section, one row per point
            for a vector state. A derivative is named with a prime, such as `mass.x'`, as in trajectories.

    See Also:
        section: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import section
        >>> from skcomplex.systems.physics.mechanics import HarmonicOscillatorSystem
        >>> section(HarmonicOscillatorSystem(), state='mass.x', until=20.0).values["mass.x'"].round(3).tolist()
        [1.0, 1.0, 1.0]
    """

    problem: Problem
    times: Array
    states: Array
    values: dict[str, Array]


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('system', time=frozenset({'continuous'}))))
def section(
    source: DataSource,
    *,
    kind: str = 'poincare',
    variables: Sequence[str] | None = None,
    state: str | None = None,
    value: float = 0.0,
    direction: int = 1,
    until: float = 1000.0,
    transient: float | None = None,
    period: float | None = None,
    n_points: int = 1000,
    solver: Solver | None = None,
    random_state: int | None = None,
) -> SectionResult:
    """Return the states of a flow where it crosses a value or at each period.

    A section turns a flow into a map, by keeping only the states where one state crosses a value in one direction, or
    the states at every period of a forcing, such as a unit spring that crosses `x = 0` upward every `2 pi`. It runs
    the system. It turns a flow into a map of its crossings, as for the orbit of a planet, a forced pendulum, and a
    heart rhythm.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The system, its compiled problem, or a trajectory of it.

        kind:
            What to return. `'poincare'` gives the states where the scalar state `state` crosses `value` in a
            direction, located like an event. `'stroboscopic'` gives the states of a periodically forced flow at
            multiples of the forcing period.

        variables:
            The dotted names of the states whose values to read at the points of a section, or `None` for every state.

        state:
            The dotted name of the scalar state that defines a Poincaré section, such as `oscillator.x`.

        value:
            The value of the state on the Poincaré section.

        direction:
            `1` for crossings upward, `-1` for crossings downward, and `0` for both.

        until:
            The time a Poincaré section runs until.

        transient:
            The time before which crossings are discarded, or the number of periods discarded before the first
            stroboscopic point. `None` gives 0 and 100 periods.

        period:
            The period of the forcing, such as `2 * pi / omega`.

        n_points:
            The number of points of a stroboscopic section.

        solver:
            The solver, as in `simulate`.

        random_state:
            The seed of stochastic solvers.

    Returns:
        result:
            The times, the states, and the values of the read states at the points of the section.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is changed, a needed setting is missing, the system
            is not a flow in continuous time, or the state is not a scalar state.

        TagError:
            The system does not run in continuous time.

    See Also:
        lyapunov: Gives the rates at which nearby runs of a system separate.
        recurrence: Finds which states of a run come close to each other.

    Examples:
        >>> from skcomplex.core.analysis import section
        >>> from skcomplex.systems.physics.mechanics import HarmonicOscillatorSystem
        >>> len(section(HarmonicOscillatorSystem(), state='mass.x', until=20.0).times) > 2
        True
    """
    _validate_source(section, source, kind)
    source = _composite(source)
    _check_choice('section', 'kind', kind, KINDS)
    _check_settings(
        section,
        'kind',
        SETTINGS[kind],
        kind=kind,
        variables=variables,
        state=state,
        value=value,
        direction=direction,
        until=until,
        transient=transient,
        period=period,
        n_points=n_points,
        solver=solver,
        random_state=random_state,
    )
    needed: dict[str, object] = {'state': state} if kind == 'poincare' else {'period': period}
    missing = [name for name, item in needed.items() if item is None]
    if missing:
        error_msg = f'section of kind {kind!r} needs {", ".join(missing)}. Give them.'
        raise AnalysisError(error_msg)
    if direction not in DIRECTIONS:
        error_msg = f'section has direction={direction!r}. Use one of -1, 0, or 1.'
        raise AnalysisError(error_msg)
    problem = get_general_problem(_read_system(source), 'A section')
    if problem.form not in {FormKind.ODE, FormKind.SDE}:
        error_msg = f'Sections are taken of flows in continuous time, but the system is a {problem.form}.'
        raise AnalysisError(error_msg)
    scalar = state is not None and problem.states.has(state) and problem.states.get_entry(state).size == 1
    if kind == 'poincare' and not scalar:
        error_msg = f'{state!r} is not a scalar state. Available states are: {", ".join(problem.states.names)}.'
        raise AnalysisError(error_msg)
    if kind == 'poincare':
        times, states = _crossings(
            problem,
            state,
            value=value,
            direction=direction,
            until=until,
            transient=transient,
            solver=solver,
            random_state=random_state,
        )
    else:
        times, states = _samples(
            problem,
            period,
            n_points=n_points,
            transient=transient,
            solver=solver,
            random_state=random_state,
        )
    names = list(problem.states.names) if variables is None else variables
    values = {}
    for name in names:
        read = np.asarray([problem.states.read(row, name) for row in states], dtype=float)
        size = problem.states.get_entry(name).size
        values[Layout._get_display_name(name)] = read.reshape(len(times), -1) if size > 1 else read.reshape(-1)
    return SectionResult(problem, times, states, values)


def _crossings(
    problem: Problem,
    state: str | None,
    *,
    value: float,
    direction: int,
    until: float,
    transient: float | None,
    solver: Solver | None,
    random_state: int | None,
) -> tuple[Array, Array]:
    """Return the times and the states where the state crosses the section value.

    The section is the Poincaré section.
    """
    if state is None:
        error_msg = 'A Poincaré section needs a state. Give one.'
        raise AnalysisError(error_msg)
    index = problem.states.get_entry(state).start

    def guard(t: float, x: Array, p: Array) -> float:
        return float(x[index] - value)

    start = transient if transient is not None else 0.0
    event = EventKernel(SECTION, guard, None, int(direction), False).prepare()
    sectioned = dataclasses.replace(problem, events=(*problem.events, event))
    simulation = Simulation(sectioned, solver=solver, dt=until / 100, random_state=random_state)
    trajectory = simulation.prepare().run(until).trajectory_
    crossings = [
        record
        for record in trajectory.events
        if isinstance(record, _EventRecord) and record.label == SECTION and record.time >= start
    ]
    states = np.zeros((len(crossings), problem.states.size))
    for row, record in enumerate(crossings):
        states[row] = record.before
    return np.asarray([record.time for record in crossings], dtype=np.float64), states


def _samples(
    problem: Problem,
    period: float | None,
    *,
    n_points: int,
    transient: float | None,
    solver: Solver | None,
    random_state: int | None,
) -> tuple[Array, Array]:
    """Return the times and the states at multiples of the forcing period."""
    if period is None:
        error_msg = 'A stroboscopic section needs a period. Give one.'
        raise AnalysisError(error_msg)
    step = float(period)
    skipped = int(transient if transient is not None else 100)
    until = step * (skipped + n_points - 1)
    simulation = Simulation(problem, solver=solver, dt=step, random_state=random_state)
    trajectory = simulation.prepare().run(until).trajectory_
    return trajectory.times[skipped:], trajectory.states[skipped:]
