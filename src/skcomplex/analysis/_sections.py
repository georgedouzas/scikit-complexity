"""Take sections of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.problems import EventRecord, Layout, Problem
from ..engine.problems._event_kernel import EventKernel
from ..engine.runtime._simulations import Simulation
from ..engine.solvers import Solver
from ..enums import FormKind
from ..errors import AnalysisError
from ..types import Array
from ._base import _composite, _get_kind_params, _read_system, _validate_source
from ._utils import get_general_problem
from .types import DataSource

KINDS: dict[str, dict[str, object]] = {
    'poincare': {'state': None, 'value': 0.0, 'direction': 1, 'until': 1000.0, 'transient': 0.0},
    'stroboscopic': {'period': None, 'n_points': 1000, 'n_transient': 100},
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
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> crossings = section(system, kind_params={'state': 'mass.x', 'until': 20.0})
        >>> crossings.values["mass.x'"].round(3).tolist()
        [1.0, 1.0, 1.0]
    """

    times: Array
    states: Array
    values: dict[str, Array]


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('system', time=frozenset({'continuous'}))))
def section(
    source: DataSource,
    *,
    kind: str = 'poincare',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
    solver: Solver | None = None,
    random_state: int | np.random.Generator | None = None,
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

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. A Poincaré
            section reads `state`, the dotted name of the scalar state that defines it such as `oscillator.x`, which
            it needs, `value`, the value of the state on the section, `direction`, `1` for crossings upward, `-1` for
            crossings downward, and `0` for both, `until`, the time it runs until, and `transient`, the time before
            which crossings are discarded. A stroboscopic section reads `period`, the period of the forcing such as
            `2 * pi / omega`, which it needs, `n_points`, the number of its points, and `n_transient`, the number of
            periods discarded before its first point.

        variables:
            The dotted names of the states whose values to read at the points of a section, or `None` for every state.

        solver:
            The solver, as in `simulate`.

        random_state:
            The seed or the generator of stochastic solvers.

    Returns:
        result:
            The times, the states, and the values of the read states at the points of the section.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, a needed setting is missing, the system
            is not a flow in continuous time, or the state is not a scalar state.

        TagError:
            The system does not run in continuous time.

    See Also:
        lyapunov: Gives the rates at which nearby runs of a system separate.
        recurrence: Finds which states of a run come close to each other.

    Examples:
        >>> from skcomplex.core.analysis import section
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> len(section(system, kind_params={'state': 'mass.x', 'until': 20.0}).times) > 2
        True
    """
    _validate_source(section, source)
    source = _composite(source)
    params = _get_kind_params('section', kind, kind_params, KINDS)
    needed = 'state' if kind == 'poincare' else 'period'
    if params[needed] is None:
        error_msg = f"section of kind {kind!r} needs {needed}. Give it in kind_params, such as {{'{needed}': ...}}."
        raise AnalysisError(error_msg)
    if params.get('direction', 1) not in DIRECTIONS:
        error_msg = f'section has direction={params["direction"]!r}. Use one of -1, 0, or 1.'
        raise AnalysisError(error_msg)
    state = params.get('state')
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
            value=params['value'],
            direction=params['direction'],
            until=params['until'],
            transient=params['transient'],
            solver=solver,
            random_state=random_state,
        )
    else:
        times, states = _samples(
            problem,
            params['period'],
            n_points=params['n_points'],
            n_transient=params['n_transient'],
            solver=solver,
            random_state=random_state,
        )
    names = list(problem.states.names) if variables is None else variables
    values = {}
    for name in names:
        read = np.asarray([problem.states.read(row, name) for row in states], dtype=float)
        size = problem.states.get_entry(name).size
        values[Layout.get_display_name(name)] = read.reshape(len(times), -1) if size > 1 else read.reshape(-1)
    return SectionResult(times, states, values)


def _crossings(
    problem: Problem,
    state: str | None,
    *,
    value: float,
    direction: int,
    until: float,
    transient: float,
    solver: Solver | None,
    random_state: int | np.random.Generator | None,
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

    start = float(transient)
    event = EventKernel(SECTION, guard, None, int(direction), False).prepare()
    sectioned = dataclasses.replace(problem, events=(*problem.events, event))
    simulation = Simulation(sectioned, solver=solver, random_state=random_state)
    trajectory = simulation.prepare().apply(np.arange(101) * (until / 100)).trajectory_
    crossings = [
        record
        for record in trajectory.events
        if isinstance(record, EventRecord) and record.label == SECTION and record.time >= start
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
    n_transient: int,
    solver: Solver | None,
    random_state: int | np.random.Generator | None,
) -> tuple[Array, Array]:
    """Return the times and the states at multiples of the forcing period."""
    if period is None:
        error_msg = 'A stroboscopic section needs a period. Give one.'
        raise AnalysisError(error_msg)
    step = float(period)
    skipped = int(n_transient)
    simulation = Simulation(problem, solver=solver, random_state=random_state)
    trajectory = simulation.prepare().apply(np.arange(skipped + n_points) * step).trajectory_
    return trajectory.times[skipped:], trajectory.states[skipped:]
