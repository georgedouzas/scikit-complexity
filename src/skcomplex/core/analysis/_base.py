"""Define the base of the analyses."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import inspect
from collections.abc import Callable, Collection, Mapping, Sequence, Set
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt
from sklearn.base import clone

from .. import systems
from .._tags import Tags, check_compatible, get_tags
from ..components.spaces import ContinuousSpace, LatticeSpace, NetworkSpace
from ..engine.problems import BaseProblem, CompiledElement, CompositeSystem, NetworkSnapshotResult
from ..engine.problems._layout import Layout
from ..engine.runtime import TrajectoryResult
from ..engine.runtime._utils import compile_problem
from ..enums import DataKind, DomainKind, FormKind
from ..errors import AnalysisError, ValidationError
from ..types import Array
from .types import DataSource, Run, Runs

SERIES_DIMENSIONS = 1
SNAPSHOT_DIMENSIONS = 2
RUNS_DIMENSIONS = 3
STEP_TOLERANCE = 1e-6
KIND_ORDER = (DataKind.AGENTS, DataKind.FIELD, DataKind.NETWORK, DataKind.PATH, DataKind.SERIES)


@dataclass(frozen=True)
class _Series:
    """Named series on common times.

    Args:
        times:
            The time of every frame.

        values:
            One row per frame and one column per series.

        labels:
            The name of every column.
    """

    times: Array
    values: Array
    labels: list[str]


@dataclass(frozen=True)
class _Samples:
    """Uniformly sampled series that a surrogate is fitted to.

    Args:
        series:
            The values of every series, one row per sample and one column per variable.

        labels:
            The name of every variable.

        dt:
            The time between consecutive samples.
    """

    series: list[Array]
    labels: list[str]
    dt: float


@dataclass(frozen=True)
class _JumpPath:
    """Path of a discrete state with the time of every jump.

    Args:
        times:
            The first time, then the time of every frame at which the state changed.

        states:
            The state at the first time and after every jump, one row per jump for vector states.

        label:
            The name of the state.
    """

    times: Array
    states: Array
    label: str


@dataclass(frozen=True)
class _Snapshots:
    """Agents of one group at every frame.

    They are aligned on the agents present in every frame.

    Args:
        times:
            The time of every frame.

        ids:
            The id of every agent, in column order.

        positions:
            The unwrapped positions, frames by agents by dimensions, or `None` without a space with coordinates.

        velocities:
            The velocities, shaped like the positions, or `None` without them.

        directions:
            The direction angles, frames by agents, or `None` without them.

        states:
            Every other state of the agents, frames by agents.

        box:
            The sides of the space, or `None` for an unbounded space.

        periodic:
            Whether opposite sides of the box are joined.

        phases:
            The phase angles, frames by agents, or `None` without them.
    """

    times: Array
    ids: npt.NDArray[np.int64]
    positions: Array | None
    velocities: Array | None
    directions: Array | None
    states: dict[str, npt.NDArray[np.generic]] = field(default_factory=dict)
    box: Array | None = None
    periodic: bool = False
    phases: Array | None = None


def bind_analysis[ResultT](analysis: Callable[..., ResultT], **settings: object) -> partial[ResultT]:
    """Return an analysis with fixed settings, in the role of `make_scorer`.

    It fixes the settings of an analysis so the result takes the source alone, such as
    `bind_analysis(rolling, kind='variance', window=3)`, which an experiment applies to every run and names after the
    function. The bound analysis keeps the function in `func` and the settings in `keywords`, so it travels to other
    processes. It measures the variance before the collapse of a fishery, the entropy of every run of a market, and the
    peak of every run of an epidemic.

    Read more in the user guide, under Analyse.

    Args:
        analysis:
            The analysis function, such as `entropy`.

        **settings:
            The settings of the analysis by name, as its keyword arguments take them.

    Returns:
        bound:
            The callable that applies the analysis with the settings to a source and returns its result.

    Raises:
        AnalysisError:
            The analysis is not callable, or it takes no setting of a given name.

    See Also:
        sweep: Runs a system over values and applies bound analyses to every run.

    Examples:
        >>> from skcomplex.core.analysis import bind_analysis, rolling
        >>> variance = bind_analysis(rolling, kind='variance', window=3)
        >>> variance([0.0, 1.0, 0.0, 1.0]).statistic.round(2).tolist()
        [[nan, nan, 0.22, 0.22]]
    """
    if not callable(analysis):
        error_msg = f'An analysis is a function of a source, not {analysis!r}.'
        raise AnalysisError(error_msg)
    try:
        inspect.signature(analysis).bind_partial(None, **settings)
    except TypeError as error:
        error_msg = f'{getattr(analysis, "__name__", analysis)!r} does not take these settings: {error}.'
        raise AnalysisError(error_msg) from error
    return partial(analysis, **settings)


def _get_source_tags(source: object) -> Tags | None:
    """Return the tags of a system, or of the system behind a trajectory or a problem.

    The result is `None` for other sources.

    Args:
        source:
            The source of an analysis.

    Returns:
        tags:
            The tags of the system, or `None` when the source carries none.
    """
    if isinstance(source, TrajectoryResult):
        source = source.problem
    if isinstance(source, BaseProblem):
        source = source.system
    return source.get_tags() if isinstance(source, systems.BaseSystem | CompositeSystem) else None


def _check_choice(analysis: str, name: str, value: object, choices: Collection[object]) -> None:
    """Raise an error for a setting of an analysis that is not one of its choices."""
    if value not in choices:
        error_msg = f'{analysis} has {name}={value!r}. Use one of {", ".join(map(str, choices))}.'
        raise AnalysisError(error_msg)


def _get_kind_params(
    analysis: str,
    kind: str,
    kind_params: Mapping[str, object] | None,
    kinds: Mapping[str, Mapping[str, object]],
) -> dict[str, Any]:
    """Return the settings of the kind of an analysis, from `kind_params` or else their defaults.

    The kinds map every kind to the defaults of the settings it reads, as `metric_params` holds the settings of a
    metric in scikit-learn.

    Args:
        analysis:
            The name of the analysis, such as `'entropy'`.

        kind:
            The kind of the call.

        kind_params:
            The settings of the kind given by the user, or `None` for the defaults.

        kinds:
            The defaults of the settings of every kind.

    Returns:
        params:
            Every setting of the kind, the given ones over the defaults.

    Raises:
        AnalysisError:
            The kind is unknown, `kind_params` is no mapping, or it holds a setting the kind does not read.
    """
    _check_choice(analysis, 'kind', kind, kinds)
    if kind_params is not None and not isinstance(kind_params, Mapping):
        error_msg = f'{analysis} has kind_params={kind_params!r}. Give a dict of the settings of the kind or None.'
        raise AnalysisError(error_msg)
    given = dict(kind_params or {})
    defaults = kinds[kind]
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        error_msg = (
            f'{analysis} of kind {kind!r} does not read {", ".join(map(repr, unknown))} in kind_params. It reads '
            f'{", ".join(map(repr, defaults)) or "no setting"}.'
        )
        raise AnalysisError(error_msg)
    return {**defaults, **given}


def _check_settings(analysis: Callable[..., object], name: str, read: Set[str], **settings: object) -> None:
    """Raise an error for a changed setting that the choice of `name` ignores.

    A changed setting differs from its default, and the choice of `name` does not read it.

    Args:
        analysis:
            The analysis function, whose signature gives the defaults.

        name:
            The setting of the choice, such as `'kind'`.

        read:
            The settings the choice reads, besides `name`.

        **settings:
            Every setting of the call by name, `name` included.

    Raises:
        AnalysisError:
            A setting differs from its default, and the choice does not read it.
    """
    defaults = inspect.signature(analysis).parameters
    ignored = [
        key
        for key, value in settings.items()
        if key != name and key not in read and _is_changed(value, defaults[key].default)
    ]
    if ignored:
        error_msg = (
            f'{analysis.__name__} of {name} {settings[name]!r} does not read {", ".join(ignored)}. It reads '
            f'{", ".join(sorted(read)) or "no other setting"}.'
        )
        raise AnalysisError(error_msg)


def _is_changed(value: object, default: object) -> bool:
    """Return whether a setting differs from its default.

    Arrays and sequences are compared by their items.
    """
    if value is None or default is None:
        return value is not default
    try:
        return not np.array_equal(np.asarray(value, dtype=object), np.asarray(default, dtype=object))
    except (TypeError, ValueError):
        return value is not default


def _get_system(source: DataSource) -> DataSource:
    """Return the `System` a ready-made system builds, or another source as is.

    A copy of the ready-made system builds it, so the source is left unprepared.

    Args:
        source:
            The source of an analysis.

    Returns:
        source:
            The `System` of the components of a ready-made system, or the source itself.
    """
    if isinstance(source, systems.BaseSystem) and not isinstance(source, systems.System):
        built = clone(source)
        built._prepare(None)
        return built.system_
    return source


def _composite(source: DataSource) -> DataSource:
    """Return the composite of a system class, or another source as is.

    An example of a system class is a ready-made system.

    Args:
        source:
            The source of an analysis.

    Returns:
        source:
            The prepared system tree of a ready-made system, or the source itself.
    """
    if isinstance(source, systems.BaseSystem):
        return source._get_composite()
    return source


def _get_problem(source: TrajectoryResult | CompositeSystem | BaseProblem) -> BaseProblem:
    """Return the compiled problem of a trajectory or a system."""
    if isinstance(source, TrajectoryResult):
        return source.problem
    if isinstance(source, CompositeSystem):
        return compile_problem(source)[0]
    return source


def _get_lattice_names(problem: BaseProblem) -> list[str]:
    """Return the states of a problem that live on lattices or grids."""
    return [name for name in problem.states.names if problem.get_lattice_shape(name) is not None]


def _get_path_names(problem: BaseProblem) -> list[str]:
    """Return the discrete states that are not lattice states.

    For a jump process, every state is returned.
    """
    lattice = set(_get_lattice_names(problem))
    names = [name for name in problem.states.names if name not in lattice]
    if problem.form == FormKind.JUMP:
        return names
    if problem.form == FormKind.DISCRETE:
        discrete = {DomainKind.CATEGORICAL, DomainKind.BOOLEAN, DomainKind.INTEGER}
        return [name for name in names if problem.states.get_entry(name).kind in discrete]
    return []


def _get_particle_groups(problem: BaseProblem) -> list[str]:
    """Return the groups with a state of the role `'position'`."""
    return [
        element.path
        for element in problem.elements
        if element.members is not None and 'position' in element.roles.values()
    ]


def _get_network_space(problem: BaseProblem) -> NetworkSpace | None:
    """Return the network space of the agents or of a field of a problem, or `None`."""
    if isinstance(problem.agent_space, NetworkSpace):
        return problem.agent_space
    for element in problem.elements:
        space = getattr(element.element, 'space', None)
        if isinstance(space, NetworkSpace):
            return space
    return None


def _get_graph_observables(trajectory: TrajectoryResult) -> list[str]:
    """Return the observables whose value is a graph."""
    first = trajectory.observables[0] if trajectory.observables else {}
    return [name for name, value in first.items() if isinstance(value, nx.Graph)]


def _get_series_states(problem: BaseProblem) -> list[str]:
    """Return the states that count as series.

    They are the scalars of single elements and of the members of groups. A scalar state of a group is one series per
    member, unless the group is read as particles, the state as a jump path, or the group is variable, whose rows hold
    no fixed member. A state of a lattice is read as a field instead.

    Args:
        problem:
            The compiled problem.

    Returns:
        names:
            The dotted names of the states.
    """
    lattice = set(_get_lattice_names(problem))
    particle_groups = set(_get_particle_groups(problem))
    particles = {
        name for element in problem.elements if element.path in particle_groups for name in element.states.values()
    }
    variable = problem.topology.variable_names if problem.topology is not None else frozenset()
    apart = particles.union(_get_path_names(problem), variable)
    return [
        entry.name
        for entry in problem.states.entries
        if entry.name not in lattice
        and (entry.shape == () or (entry.shape == (entry.members,) and entry.name not in apart))
    ]


def _get_phase_states(problem: BaseProblem) -> list[str]:
    """Return the dotted names of the states with the role `'phase'`."""
    return [element.states[name] for element in problem.elements for name in _get_role_states(element, 'phase')]


def _get_scalar_series(trajectory: TrajectoryResult) -> list[str]:
    """Return the scalar observables and reporters.

    Without them, the states that count as series are returned.
    """
    first = trajectory.observables[0] if trajectory.observables else {}
    observed = [
        name for name, value in first.items() if not isinstance(value, nx.Graph) and np.ndim(np.asarray(value)) == 0
    ]
    reported = list(trajectory.reporters[0]) if trajectory.reporters else []
    return observed + reported or _get_series_states(trajectory.problem)


def _has_series(source: TrajectoryResult | CompositeSystem | BaseProblem, problem: BaseProblem) -> bool:
    """Check whether a source records scalar series.

    The series are observables, reporters, or states that count as series.
    """
    if isinstance(source, TrajectoryResult):
        return bool(_get_scalar_series(source))
    return bool(problem.observables or _get_series_states(problem))


def _get_data_kinds(source: DataSource | BaseProblem) -> list[DataKind]:
    """Return the kinds of data a trajectory, a system, a graph, or an array holds.

    An array of one dimension is a series, and an array of more dimensions is a field and a set of series.

    Args:
        source:
            The trajectory, the system, the graph, or the array.

    Returns:
        kinds:
            The data kinds present, in the order agents, field, network, path, series.
    """
    source = _composite(source) if not isinstance(source, BaseProblem) else source
    if isinstance(source, nx.Graph | NetworkSnapshotResult):
        return [DataKind.NETWORK]
    if not isinstance(source, TrajectoryResult | CompositeSystem | BaseProblem):
        dimensions = np.ndim(source)
        return [DataKind.SERIES] if dimensions <= SERIES_DIMENSIONS else [DataKind.FIELD, DataKind.SERIES]
    problem = _get_problem(source)
    agent_groups = [agents.path for agents in problem.agents] + _get_particle_groups(problem)
    recorded = isinstance(source, TrajectoryResult) and bool(_get_graph_observables(source))
    present = {
        DataKind.AGENTS: bool(agent_groups),
        DataKind.FIELD: bool(_get_lattice_names(problem)),
        DataKind.NETWORK: _get_network_space(problem) is not None or recorded,
        DataKind.PATH: bool(_get_path_names(problem)),
        DataKind.SERIES: _has_series(source, problem),
    }
    return [kind for kind in KIND_ORDER if present[kind]]


def _validate_source(analysis: Callable[..., object], source: object) -> None:
    """Raise an error for a source that does not fit the tags an analysis carries.

    It checks as `validate_data` of scikit-learn does.

    The system behind the source must have the times, spaces, and randomness the analysis needs. The kind of data
    the analysis, or its kind, reads is read by its readers, which name a missing kind, and by `applicable_analyses`.

    Args:
        analysis:
            The analysis function, which carries its tags.

        source:
            The source of the analysis.

    Raises:
        TagError:
            The system of the source does not fit, named in the message.
    """
    needs = get_tags(analysis).analysis_tags
    if needs is None:
        return
    system = _get_source_tags(source)
    if system is not None:
        check_compatible(analysis, system)


def _get_missing_error(trajectory: TrajectoryResult, wanted: str) -> AnalysisError:
    """Return the error that a trajectory lacks a kind of data.

    The error lists the kinds it has.
    """
    kinds = ', '.join(kind.value for kind in _get_data_kinds(trajectory)) or 'none'
    error_msg = f'The trajectory has no {wanted}. Its data kinds are: {kinds}.'
    return AnalysisError(error_msg)


def _unwrap(positions: Array, box: Array | None, *, periodic: bool) -> Array:
    """Return positions unwrapped across periodic sides.

    The positions are unwrapped by accumulating minimum-image steps.
    """
    if box is None or not periodic:
        return positions
    steps = np.diff(positions, axis=0)
    steps -= box * np.round(steps / box)
    return np.concatenate([positions[:1], positions[:1] + np.cumsum(steps, axis=0)])


def _get_space_box(space: object) -> tuple[Array | None, bool]:
    """Return the sides of a continuous or grid space and whether it is periodic."""
    if isinstance(space, ContinuousSpace):
        return np.asarray(space.extent_, dtype=float), space.periodic_
    if isinstance(space, LatticeSpace):
        return np.asarray(space.shape_[:2], dtype=float), space.periodic_
    return None, False


def _get_columns(ids: npt.NDArray[np.int64], wanted: npt.NDArray[np.int64]) -> npt.NDArray[np.intp]:
    """Return the index of every wanted id among the ids of a frame."""
    if np.all(np.diff(ids) > 0):
        return np.searchsorted(ids, wanted)
    lookup = {int(item): index for index, item in enumerate(ids.tolist())}
    return np.asarray([lookup[int(item)] for item in wanted], dtype=np.intp)


def _refuse_objects(trajectory: TrajectoryResult, group: str, names: Sequence[str]) -> None:
    """Raise an error for a state of objects of an agent group read as numbers.

    An analysis reads the state as numbers.
    """
    for spec in trajectory.problem.agents:
        found = [name for name in names if spec.path == group and name in spec.objects]
        if found:
            error_msg = (
                f'The state {found[0]} of the agents of {group} holds objects, and this analysis needs numbers. '
                'Read a numeric state, or give it a numeric domain.'
            )
            raise ValidationError(error_msg)


def _read_agent_snapshots(trajectory: TrajectoryResult, group: str) -> _Snapshots:
    """Return the snapshots of an agent group.

    The snapshots are aligned on the agents present in every frame.
    """
    frames = [trajectory.get_agents(group, frame) for frame in range(len(trajectory.times))]
    common = set(frames[0].ids.tolist()).intersection(*(set(frame.ids.tolist()) for frame in frames[1:]))
    ids = np.asarray(sorted(common), dtype=np.int64)
    columns = [_get_columns(frame.ids, ids) for frame in frames]
    states = {
        name: np.asarray([frame.values[name][column] for frame, column in zip(frames, columns, strict=True)])
        for name in frames[0].values
    }
    box, periodic = _get_space_box(trajectory.problem.agent_space)
    positions = None
    located = not isinstance(trajectory.problem.agent_space, NetworkSpace)
    if located and frames[0].locations is not None and np.asarray(frames[0].locations).dtype != object:
        raw = np.asarray(
            [np.asarray(frame.locations, dtype=float)[column] for frame, column in zip(frames, columns, strict=True)],
        )
        positions = _unwrap(raw.reshape(len(frames), ids.size, -1), box, periodic=periodic)
    roles = frames[0].roles
    velocity_names = [name for name in frames[0].values if roles.get(name) == 'velocity']
    _refuse_objects(trajectory, group, [name for name in roles if name in states])
    velocities = (
        np.stack([states.pop(name) for name in velocity_names], axis=-1).astype(float) if velocity_names else None
    )
    direction = next((name for name in frames[0].values if roles.get(name) == 'direction'), None)
    directions = np.asarray(states.pop(direction), dtype=float) if direction is not None else None
    phase = next((name for name in frames[0].values if roles.get(name) == 'phase'), None)
    phases = np.asarray(states.pop(phase), dtype=float) if phase is not None else None
    times = np.asarray(trajectory.times, dtype=float)
    return _Snapshots(times, ids, positions, velocities, directions, states, box, periodic, phases)


def _get_role_states(element: CompiledElement, role: str) -> list[str]:
    """Return the names of the states of an element with a role."""
    return [name for name, item in element.roles.items() if item == role]


def _read_axes(trajectory: TrajectoryResult, states: Sequence[str]) -> Array:
    """Return states as frames by members by dimensions.

    A scalar state is one dimension.
    """
    values = [np.asarray(trajectory.get_values(name), dtype=float) for name in states]
    return np.concatenate(
        [item[..., None] if item.ndim == SNAPSHOT_DIMENSIONS else item for item in values],
        axis=-1,
    )


def _read_particle_snapshots(trajectory: TrajectoryResult, group: str) -> _Snapshots:
    """Return the snapshots of a particle group from the roles of its states.

    They are unwrapped in a periodic box, the space of the group or else of its system.
    """
    element = next(item for item in trajectory.problem.elements if item.path == group)
    system = trajectory.problem.system
    space = getattr(element.element, 'space', None) or (system.space if system is not None else None)
    periodic = isinstance(space, ContinuousSpace) and space.periodic_
    box = np.asarray(space.extent_, dtype=np.float64) if isinstance(space, ContinuousSpace) and periodic else None
    located = _get_role_states(element, 'position')
    positions = _unwrap(
        _read_axes(trajectory, [element.states[name] for name in located]),
        box,
        periodic=periodic,
    )
    derivatives = [
        velocity for name in located if (velocity := Layout._get_internal_name(f"{name}'")) in element.states
    ]
    moving = derivatives or _get_role_states(element, 'velocity')
    velocities = _read_axes(trajectory, [element.states[name] for name in moving]) if moving else None
    others = {
        name: np.asarray(trajectory.get_values(dotted)).reshape(len(trajectory.times), -1)
        for name, dotted in element.states.items()
        if name not in {*located, *moving}
    }
    direction = next(iter(_get_role_states(element, 'direction')), None)
    directions = np.asarray(others.pop(direction), dtype=float) if direction is not None else None
    phase = next(iter(_get_role_states(element, 'phase')), None)
    phases = np.asarray(others.pop(phase), dtype=float) if phase is not None else None
    ids = np.arange(positions.shape[1], dtype=np.int64)
    times = np.asarray(trajectory.times, dtype=float)
    return _Snapshots(times, ids, positions, velocities, directions, others, box, periodic, phases)


def _read_series(source: DataSource, names: Sequence[str] | None = None) -> _Series:
    """Return named series of a trajectory, or the columns of an array.

    An array gives one series per column. A trajectory gives its states, parameters, reporters, or observables, and a
    vector or group variable gives one column per component, labelled `name[i]`. Without names, a trajectory gives its
    scalar observables and reporters, or else the scalar states of its elements and of its groups, one column per
    member, leaving out the states of lattices, of particle groups, of variable groups, and of groups of jump paths. A
    variable group read by name has NaN in the rows that hold no member at a frame.

    Args:
        source:
            A trajectory, a series, or an array with one row per time and one column per series.

        names:
            The variables of a trajectory, or `None` for every scalar series.

    Returns:
        series:
            The times, the columns, and their labels.

    Raises:
        AnalysisError:
            The trajectory has no scalar series and no names are given.
    """
    if not isinstance(source, TrajectoryResult):
        array = np.asarray(source)
        values = array.reshape(-1, 1) if array.ndim <= 1 else array.reshape(array.shape[0], -1)
        labels = list(names) if names is not None else [str(index) for index in range(values.shape[1])]
        return _Series(np.arange(values.shape[0], dtype=float), values, labels)
    chosen = list(names) if names is not None else _get_scalar_series(source)
    if not chosen:
        raise _get_missing_error(source, 'scalar series')
    columns, labels = [], []
    reported = source.reporters[0] if source.reporters else {}
    for name in chosen:
        for spec in source.problem.agents:
            if name.rpartition('.')[0] == spec.path:
                _refuse_objects(source, spec.path, [name.rpartition('.')[2]])
        series = [frame[name] for frame in source.reporters] if name in reported else source.get_values(name)
        values = np.asarray(series, dtype=float).reshape(len(source.times), -1)
        columns.append(values)
        labels.extend([name] if values.shape[1] == 1 else [f'{name}[{index}]' for index in range(values.shape[1])])
    return _Series(np.asarray(source.times, dtype=float), np.concatenate(columns, axis=1), labels)


def _read_path(source: DataSource, name: str | None = None) -> _JumpPath:
    """Return the jump path of a discrete state of a trajectory or of a state series.

    The frames where the state did not change are dropped.

    Args:
        source:
            The trajectory of a jump process or of a map with discrete states, or a series of states.

        name:
            The dotted name of the state, or `None` for the first discrete state.

    Returns:
        path:
            The jump times and the state after every jump.

    Raises:
        AnalysisError:
            The trajectory has no discrete state, or the array is not one series.
    """
    if not isinstance(source, TrajectoryResult):
        values = np.asarray(source)
        if values.ndim != 1:
            error_msg = f'A jump path is one series of states, but the array has shape {values.shape}.'
            raise AnalysisError(error_msg)
        changed = np.concatenate([[True], values[1:] != values[:-1]])
        return _JumpPath(np.flatnonzero(changed).astype(float), values[changed], name or 'state')
    names = _get_path_names(source.problem)
    chosen = names[0] if name is None and names else name
    if chosen is None:
        raise _get_missing_error(source, 'discrete state')
    values = np.asarray(source.get_values(chosen), dtype=float).reshape(len(source.times), -1)
    changed = np.concatenate([[True], np.any(values[1:] != values[:-1], axis=1)])
    states = values[changed]
    times = np.asarray(source.times, dtype=float)[changed]
    return _JumpPath(times, states[:, 0] if values.shape[1] == 1 else states, chosen)


def _read_fields(source: DataSource, name: str | None = None) -> Array:
    """Return the frames of a lattice or grid state of a trajectory.

    An array of frames is returned as it is.

    Args:
        source:
            The trajectory, or a grid or frames of grids.

        name:
            The dotted name of the state, or `None` for the first lattice state.

    Returns:
        frames:
            One array of the grid shape per frame, or the array.

    Raises:
        AnalysisError:
            The trajectory has no lattice or grid state.
    """
    if not isinstance(source, TrajectoryResult):
        return np.asarray(source, dtype=float)
    names = _get_lattice_names(source.problem)
    chosen = names[0] if name is None and names else name
    if chosen is None:
        raise _get_missing_error(source, 'lattice or grid state')
    return np.asarray(source.get_lattice(chosen), dtype=float)


def _read_snapshots(source: DataSource, group: str | None = None) -> _Snapshots:
    """Return the agents of a group of a trajectory at every frame.

    Agent groups give their positions unwrapped across periodic sides, and velocities and directions from the states
    the compiler reads as velocities or directions. Particle groups give their positions, the values named after the
    axes of their space, the first derivatives of those positions or else their velocities, and their directions.
    Either kind of group gives its periodic values as its phases.

    Args:
        source:
            The trajectory.

        group:
            The path of the agent or particle group, or `None` for the first one.

    Returns:
        snapshots:
            The aligned snapshots.

    Raises:
        AnalysisError:
            The source is not a trajectory, or it has no agent or particle group of that path.
    """
    if not isinstance(source, TrajectoryResult):
        error_msg = f'Agent snapshots are read from a trajectory, not from {type(source).__name__}.'
        raise AnalysisError(error_msg)
    agent_paths = [agents.path for agents in source.problem.agents]
    particle_paths = _get_particle_groups(source.problem)
    chosen = group if group is not None else next(iter(agent_paths + particle_paths), None)
    if chosen in particle_paths:
        return _read_particle_snapshots(source, chosen)
    if chosen is None or chosen not in agent_paths:
        raise _get_missing_error(source, f'agent group {chosen!r}' if chosen else 'agent group')
    return _read_agent_snapshots(source, chosen)


def _read_samples_of(source: DataSource, names: Sequence[str] | None, group: str | None) -> _Series:
    """Return samples as columns.

    They are the series of a source, or the speeds of agents with one column per frame. A trajectory gives the speeds of
    the agents of a group when `group` is set, or when no names are given and it has agents but no scalar series. Any
    other source gives its series.

    Args:
        source:
            A trajectory, a series, or an array with one column per sample.

        names:
            The variables of a trajectory, or `None` for every scalar series.

        group:
            The path of the agent or particle group, or `None` for the first one when the trajectory has no series.

    Returns:
        series:
            The samples, one per column, and their labels.

    Raises:
        AnalysisError:
            The agents of the group have no velocities.
    """
    if not isinstance(source, TrajectoryResult):
        return _read_series(source, names)
    reads_agents = group is not None or (
        names is None and not _get_scalar_series(source) and DataKind.AGENTS in _get_data_kinds(source)
    )
    if not reads_agents:
        return _read_series(source, names)
    speeds = np.linalg.norm(_read_velocities(source, group), axis=-1)
    labels = [f'speed at {time:g}' for time in source.times]
    return _Series(np.arange(speeds.shape[1], dtype=float), speeds.T, labels)


def _read_velocities(source: DataSource, group: str | None = None) -> Array:
    """Return the velocities of the agents of a group.

    An array of one snapshot or of frames is also accepted.

    Args:
        source:
            The trajectory, or the velocities of one snapshot, one row per agent, or of one snapshot per frame along
            the first axis.

        group:
            The path of the agent or particle group of a trajectory, or `None` for the first one.

    Returns:
        velocities:
            The velocities, frames by agents by dimensions.

    Raises:
        AnalysisError:
            The agents of the group have no velocities.
    """
    if not isinstance(source, TrajectoryResult):
        array = np.asarray(source, dtype=float)
        return array[None] if array.ndim == SNAPSHOT_DIMENSIONS else array
    velocities = _read_snapshots(source, group).velocities
    if velocities is None:
        error_msg = f'The agents of {group or "the first group"} have no velocities. Use moving agents.'
        raise AnalysisError(error_msg)
    return velocities


def _read_networks(source: DataSource) -> list[nx.Graph]:
    """Return the network of every frame of a trajectory.

    A graph or a network snapshot is the only frame. A trajectory gives the graphs it records as observables, the
    network of every frame when its topology changes, or else the network space of its problem at every frame.

    Args:
        source:
            The trajectory, the graph, or the network snapshot.

    Returns:
        graphs:
            One NetworkX graph per frame.

    Raises:
        AnalysisError:
            The source is none of these, or the trajectory has no network.
    """
    if isinstance(source, nx.Graph):
        return [source]
    if isinstance(source, NetworkSnapshotResult):
        return [source.get_graph()]
    if not isinstance(source, TrajectoryResult):
        error_msg = f'Networks are read from a trajectory or a graph, not from {type(source).__name__}.'
        raise AnalysisError(error_msg)
    trajectory: TrajectoryResult = source
    recorded = _get_graph_observables(trajectory)
    if recorded:
        return [frame[recorded[0]] for frame in trajectory.observables]
    if trajectory.problem.topology is not None:
        return [trajectory.get_network(frame).get_graph() for frame in range(len(trajectory.times))]
    space = _get_network_space(trajectory.problem)
    if space is None:
        raise _get_missing_error(trajectory, 'network')
    return [space.graph] * len(trajectory.times)


def _read_system(source: object) -> CompositeSystem | BaseProblem:
    """Return the system or the problem of a source.

    It is the problem of a trajectory, or a system or problem as it is.

    Args:
        source:
            A system, a problem compiled from one, or a trajectory.

    Returns:
        system:
            The system, or the problem.

    Raises:
        AnalysisError:
            The source is not a system, a problem, or a trajectory.
    """
    if isinstance(source, TrajectoryResult):
        return source.problem
    if isinstance(source, systems.BaseSystem):
        return source._get_composite()
    if isinstance(source, CompositeSystem | BaseProblem):
        return source
    error_msg = (
        f'The analysis reads a system, a problem, or a trajectory, not {type(source).__name__}. Pass one of them.'
    )
    raise AnalysisError(error_msg)


def _read_real(values: npt.ArrayLike, argument: str) -> npt.NDArray[np.float64]:
    """Return values as a float array after rejecting complex values.

    A cast would drop their imaginary part.

    Args:
        values:
            The values an analysis function receives.

        argument:
            The name of the argument that holds the values, used in the error message.

    Returns:
        array:
            The values as floats.

    Raises:
        ValidationError:
            The values are complex.
    """
    array = np.asarray(values)
    if np.iscomplexobj(array):
        error_msg = (
            f'The {argument} are complex, and the analysis takes real values. Pass one real view of them: the real '
            'part `values.real`, the imaginary part `values.imag`, the modulus `np.abs(values)`, or the argument '
            '`np.angle(values)`.'
        )
        raise ValidationError(error_msg)
    return np.asarray(array, dtype=float)


def _runs_of(source: Runs) -> list[Run]:
    """Return the runs of a source.

    They are a list of trajectories or arrays, the first axis of a 3-D array, or the source itself.

    Args:
        source:
            A trajectory, an array with one row per sample, or several runs as a list or a 3-D array.

    Returns:
        runs:
            The runs.

    Raises:
        AnalysisError:
            The source is a system, a graph, or a network snapshot, which have no samples.
    """
    if isinstance(source, TrajectoryResult):
        return [source]
    if isinstance(source, CompositeSystem | NetworkSnapshotResult | nx.Graph):
        error_msg = f'Runs are read from trajectories or arrays, not from {type(source).__name__}.'
        raise AnalysisError(error_msg)
    if isinstance(source, list):
        if all(isinstance(item, TrajectoryResult | np.ndarray) for item in source):
            return list(source)
        if any(isinstance(item, TrajectoryResult) for item in source):
            error_msg = 'A list of runs holds trajectories or arrays, not nested lists beside trajectories.'
            raise AnalysisError(error_msg)
        array = np.asarray([np.asarray(item) for item in source if not isinstance(item, TrajectoryResult)])
    else:
        array = np.asarray(source)
    return list(np.asarray(array, dtype=np.float64)) if array.ndim == RUNS_DIMENSIONS else [array]


def _step_of(series: _Series) -> float:
    """Return the time between the samples of a series.

    It is checked to be uniform.
    """
    steps = np.diff(np.asarray(series.times, dtype=float))
    if steps.size == 0 or not np.allclose(steps, steps[0], rtol=STEP_TOLERANCE, atol=0.0):
        error_msg = (
            f'The series of {series.labels} are not sampled at a uniform step with at least two samples. Record '
            'them at a fixed interval, such as with the `dt` of the simulation.'
        )
        raise AnalysisError(error_msg)
    return float(steps[0])


def _read_samples(
    source: Runs,
    variables: Sequence[str] | None,
    dt: float,
) -> _Samples:
    """Return the uniformly sampled series of the runs of a source.

    The series have common variables and step.

    Args:
        source:
            A trajectory, an array with one row per sample, or several runs as a list or a 3-D array.

        variables:
            The variables of trajectories, or `None` for every scalar state or observable.

        dt:
            The time between the rows of an array.

    Returns:
        samples:
            The values of every series, the names of the variables, and the step.

    Raises:
        AnalysisError:
            No run is given, or the runs differ in variables or step, or are not uniformly sampled.
    """
    found = []
    for run in _runs_of(source):
        series = _read_series(run, variables)
        found.append(
            series if isinstance(run, TrajectoryResult) else _Series(series.times * dt, series.values, series.labels),
        )
    if not found:
        error_msg = 'No series is given. Pass a trajectory, an array, or a list of them.'
        raise AnalysisError(error_msg)
    steps = [_step_of(series) for series in found]
    labels = found[0].labels
    if any(series.labels != labels for series in found) or not np.allclose(steps, steps[0], rtol=STEP_TOLERANCE):
        error_msg = (
            f'The series have the variables {[series.labels for series in found]} and the steps {steps}. Give '
            'series of the same variables sampled at the same step.'
        )
        raise AnalysisError(error_msg)
    return _Samples([np.asarray(series.values, dtype=float) for series in found], list(labels), steps[0])
