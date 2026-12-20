"""Measure the mean rotation frequency and the winding number of phases."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.runtime import TrajectoryResult
from ..errors import AnalysisError
from ..types import Array
from ._base import _get_kind_params, _get_phase_states, _read_series, _validate_source
from .types import DataSource

KINDS: dict[str, dict[str, object]] = {
    'phase': {'transient': 0.0, 'dt': 1.0, 'reference': None, 'period': None, 'expected_step': 0.0},
    'plane': {'transient': 0.0, 'dt': 1.0, 'reference': None, 'center': None},
}
TURN = 2 * np.pi
PLANE_SERIES = 2
MIN_FRAMES = 2


def _get_phase_names(trajectory: TrajectoryResult) -> list[str]:
    """Return the phase states of a trajectory, or else its periodic states."""
    phases = _get_phase_states(trajectory.problem)
    if phases:
        return phases
    periodic = [entry.name for entry in trajectory.problem.states.entries if entry.period is not None]
    if periodic:
        return periodic
    states = ', '.join(trajectory.problem.states.names) or 'none'
    error_msg = f'The trajectory has no phase state. Give the phases with `variables`. Its states are: {states}.'
    raise AnalysisError(error_msg)


def _get_period(source: DataSource, label: str) -> float:
    """Return the period a series wraps around, that of its state or else a full turn."""
    if not isinstance(source, TrajectoryResult):
        return TURN
    name = label.partition('[')[0]
    states = source.problem.states
    period = states.get_entry(name).period if states.has(name) else None
    return TURN if period is None else float(period)


def _unwrap(phases: Array, periods: Array, expected_step: float) -> Array:
    """Return the phases with every step within half a period of the expected step."""
    steps = np.diff(phases, axis=0)
    steps -= periods * np.round((steps - expected_step) / periods)
    return np.concatenate([phases[:1], phases[:1] + np.cumsum(steps, axis=0)])


def _read_plane(
    source: DataSource,
    variables: Sequence[str] | None,
    center: Sequence[float] | None,
) -> tuple[Array, Array, list[str]]:
    """Return the times, the clockwise angle of a pair around a centre, and its label."""
    names = list(variables) if variables is not None else None
    if isinstance(source, TrajectoryResult) and names is not None and len(names) == 1:
        derivative = f"{names[0]}'"
        if source.problem.states.has(derivative):
            names.append(derivative)
    series = _read_series(source, names)
    if series.values.shape[1] != PLANE_SERIES:
        error_msg = (
            f'rotation_number of kind plane reads a pair (x, v) or one state with a derivative, but the source has '
            f'{series.values.shape[1]} series: {", ".join(series.labels)}. Pick two with `variables`.'
        )
        raise AnalysisError(error_msg)
    values = np.asarray(series.values, dtype=float)
    x0, v0 = values.mean(axis=0) if center is None else np.asarray(center, dtype=float)
    angle = np.arctan2(-(values[:, 1] - v0), values[:, 0] - x0)
    return series.times, angle[:, None], [', '.join(series.labels)]


def _fit_frequencies(times: Array, phases: Array, transient: float) -> Array:
    """Return the least-squares slope of every phase against time after a transient."""
    kept = times >= times[0] + transient
    if np.count_nonzero(kept) < MIN_FRAMES:
        error_msg = f'rotation_number has transient={transient!r}, which leaves fewer than two frames. Shorten it.'
        raise AnalysisError(error_msg)
    return np.atleast_1d(np.polyfit(times[kept], phases[kept], 1)[0])


@dataclass(frozen=True)
class RotationNumberResult:
    """A result of `rotation_number`, the mean rotation frequency of phases.

    It holds the mean frequency and the winding number of every phase, such as the winding number 0.3 of the circle
    map without nonlinearity and a bare rotation of 0.3. It reports which oscillators of a population lock, the
    plateaus of the devil's staircase of a forced oscillator, and the slips of a phase against its drive.

    Read more in the user guide, under Analyse.

    Args:
        frequencies:
            The mean frequency of every series, in the units of the phase per unit time or per iteration.

        winding_numbers:
            The mean frequency of every series divided by its period, in turns per unit time or per iteration, or
            divided by the reference frequency when one is given.

        labels:
            The label of every series, `name[i]` for the members of a group, and the pair for `'plane'`.

    See Also:
        rotation_number: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import rotation_number
        >>> phases = np.mod(0.3 * np.arange(100), 1.0)
        >>> float(rotation_number(phases, kind_params={'period': 1.0}).winding_numbers[0].round(6))
        0.3
    """

    frequencies: Array
    winding_numbers: Array
    labels: list[str]


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('series')))
def rotation_number(
    source: DataSource,
    *,
    kind: str = 'phase',
    kind_params: Mapping[str, object] | None = None,
    variables: Sequence[str] | None = None,
) -> RotationNumberResult:
    """Return the mean rotation frequency and the winding number of phases.

    The phase is unwrapped, every step brought within half a period of an expected step, and the mean frequency is the
    slope of the unwrapped phase against time, fitted by least squares after a transient. The winding number is the
    mean frequency over the period, such as 0.3 turns per iteration for the circle map without nonlinearity and a bare
    rotation of 0.3. A flow sampled at more than half a turn per frame is unwrapped to the wrong turn unless its
    expected step is given. It reads the frequencies of the oscillators of a population, the Arnold tongues and the
    devil's staircase of a forced oscillator, and the slips of a phase against its drive.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array with one row per frame and one column per series.

        kind:
            `'phase'` reads phase series, each wrapping around its period. `'plane'` reads a pair `(x, v)`, such as
            a state and its derivative, and measures the angle `atan2(-(v - v0), x - x0)` around a centre `(x0, v0)`,
            so the clockwise turn of an oscillator in its phase plane, such as `x = cos ω t`, has the frequency `ω`.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `transient` is
            the time left out at the start, `dt` the time between the rows of an array, and `reference` a frequency
            the winding number is divided by, such as that of a drive, or `None` for the period. `period` of
            `'phase'` is the period of the phases, or `None` for the period of the state or else `2π`, and
            `expected_step` the phase advance per frame that unwrapping centres on, such as the bare rotation of a
            map. `center` of `'plane'` is the centre `(x0, v0)`, or `None` for the time mean of the pair.

        variables:
            The phases of a trajectory for `'phase'`, or `None` for its phase states or else its periodic states, and
            the pair `(x, v)` or one state with a derivative `name'` for `'plane'`.

    Returns:
        result:
            The mean frequency and the winding number of every series.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, the period or `dt` is not positive, the
            trajectory has no phase state and no variables are given, `'plane'` gets other than a pair, or the
            transient leaves fewer than two frames.

    See Also:
        section: Takes the Poincare or stroboscopic section of a flow.
        spectrum: Gives the power spectrum of series.

    Examples:
        >>> from skcomplex.core.analysis import rotation_number
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.systems import System
        >>> rotation = Interaction('rotation', roles={'target': 'map'}, params={'Omega': 0.3},
        ...     laws=lambda s: [UpdateLaw(s.target.theta, s.target.theta + s.Omega)])
        >>> system = System(elements=[Element('map', values={'theta': 0.0})], interactions=[rotation])
        >>> trajectory = system.prepare().simulate(horizon=1000)
        >>> result = rotation_number(trajectory, variables=['map.theta'], kind_params={'period': 1.0})
        >>> float(result.winding_numbers[0].round(6))
        0.3
    """
    _validate_source(rotation_number, source)
    params: dict[str, Any] = _get_kind_params('rotation_number', kind, kind_params, KINDS)
    period, dt = params.get('period'), params['dt']
    if (period is not None and period <= 0) or dt <= 0:
        error_msg = f'rotation_number has period={period!r} and dt={dt!r}. Use positive values.'
        raise AnalysisError(error_msg)
    if kind == 'plane':
        times, angles, labels = _read_plane(source, variables, params['center'])
        periods = np.full(1, TURN)
        expected_step = 0.0
    else:
        names = variables
        if names is None and isinstance(source, TrajectoryResult):
            names = _get_phase_names(source)
        series = _read_series(source, names)
        times, angles, labels = series.times, np.asarray(series.values, dtype=float), series.labels
        periods = np.asarray([period or _get_period(source, label) for label in labels], dtype=float)
        expected_step = params['expected_step']
    if not isinstance(source, TrajectoryResult):
        times = times * dt
    frequencies = _fit_frequencies(times, _unwrap(angles, periods, expected_step), params['transient'])
    reference = params['reference']
    winding_numbers = frequencies / (periods if reference is None else reference)
    return RotationNumberResult(frequencies, winding_numbers, labels)
