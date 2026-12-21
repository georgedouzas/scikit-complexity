"""Compute one default analysis per kind of data of a trajectory."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.runtime import TrajectoryResult
from ..enums import DataKind, FormKind
from ..errors import AnalysisError
from ..types import Array
from ._alignment import _mean_rotation, _mean_vector_length
from ._base import (
    _composite,
    _get_data_kinds,
    _JumpPath,
    _read_fields,
    _read_networks,
    _read_path,
    _read_series,
    _read_snapshots,
    _Series,
    _Snapshots,
    _validate_source,
)
from ._correlation import _autocorrelation_time, _correlation_length
from ._distribution import _ccdf, _dispersion_index
from ._neighbors import _nearest_neighbor_distances
from ._networks import _degrees, _summary
from ._spectrum import _power_spectrum, _structure_factor
from .types import DataSource

SERIES_COLUMNS = 3
PLANE = 2


@dataclass(frozen=True)
class SignatureResult:
    """A result of the default analysis of one kind of data, ready to plot.

    It holds the title, the labels and scales of the axes, the curves, and the values worth stating of one figure,
    such as the power spectrum of the prey and the predators of a Lotka-Volterra run on log axes. It gives the first
    look at the series of an ecosystem, the jumps of a market, or the field of a chemical pattern.

    Read more in the user guide, under Analyse.

    Args:
        kind:
            The kind of data analysed.

        title:
            The title of the figure.

        xlabel:
            The label of the horizontal axis.

        ylabel:
            The label of the vertical axis.

        curves:
            A mapping from label to the abscissas and ordinates of every curve.

        values:
            The measured values worth stating, by name.

        xscale:
            `'linear'` or `'log'`.

        yscale:
            `'linear'` or `'log'`.

        scatter:
            Whether the curves are drawn as markers rather than lines.

    See Also:
        signatures: Returns one result per kind of data of a trajectory.

    Examples:
        >>> from skcomplex.core.analysis import signatures
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> trajectory = system.prepare().simulate(horizon=20.0)
        >>> signatures(trajectory).signatures[0].xlabel
        'frequency'
    """

    kind: DataKind
    title: str
    xlabel: str
    ylabel: str
    curves: dict[str, tuple[Array, Array]]
    values: dict[str, float] = field(default_factory=dict)
    xscale: str = 'linear'
    yscale: str = 'linear'
    scatter: bool = False


@dataclass(frozen=True)
class SignaturesResult:
    """A result of `signatures`, one default analysis per kind of data.

    It holds the kinds of data of the trajectory and one figure per kind with its curves, axis labels, title, and
    values, such as the power spectrum of the series of a Lotka-Volterra run. It gives the
    first look at the series of an ecosystem, the jumps of a market, or the field of a chemical pattern.

    Read more in the user guide, under Analyse.

    Args:
        kinds:
            The data kinds of the trajectory, in the order agents, field, network, path, series.

        discrete:
            Whether the trajectory is that of a map, whose series give a return map.

        signatures:
            One signature per data kind, in the order of `kinds`, each with its kind, title, axis labels and scales,
            curves, and stated values.

    See Also:
        signatures: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import signatures
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> trajectory = system.prepare().simulate(horizon=20.0)
        >>> [kind.value for kind in signatures(trajectory).kinds]
        ['series']
    """

    kinds: list[DataKind]
    discrete: bool
    signatures: list[SignatureResult]


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('system')))
def signatures(source: DataSource) -> SignaturesResult:
    """Return the default analysis of every kind of data of a trajectory.

    Every kind of data gets one figure with its curves, axis labels, and values. A series gives its power spectrum with
    the autocorrelation time, or its return map for a map, a jump path the survival function of its waiting times with
    the dispersion index of jumps per frame, and a field the structure factor of its last frame with the peak
    wavelength or the correlation length. Agents give their polar and milling orders over time, or their nearest
    neighbour distances against the Poisson law, and a network its degree distribution. It gives the first look at a
    run of an ecosystem, a market, or a chemical pattern.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory.

    Returns:
        result:
            The kinds of data and one signature per kind.

    Raises:
        AnalysisError:
            The source is not a trajectory.

    See Also:
        spectrum: Gives the spectrum of every series of a source, or of a field.
        network_measures: Gives measures of a graph or of the network of every frame.

    Examples:
        >>> from skcomplex.core.analysis import signatures
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> spring = Interaction('spring', roles={'target': 'mass'}, params={'k': 1.0},
        ...     laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -s.k * s.target.x)])
        >>> system = System(elements=[Element('mass', values={'x': 1.0, "x'": 0.0})], interactions=[spring])
        >>> trajectory = system.prepare().simulate(horizon=20.0)
        >>> [signature.title for signature in signatures(trajectory).signatures]
        ['Power spectrum']
    """
    _validate_source(signatures, source)
    source = _composite(source)
    if not isinstance(source, TrajectoryResult):
        error_msg = f'signatures reads a trajectory, not {type(source).__name__}.'
        raise AnalysisError(error_msg)
    kinds = _get_data_kinds(source)
    discrete = source.problem.form == FormKind.DISCRETE
    snapshots = _read_snapshots(source) if DataKind.AGENTS in kinds else None
    frames = _read_fields(source) if DataKind.FIELD in kinds else None
    graphs = _read_networks(source) if DataKind.NETWORK in kinds else None
    path = jumps = None
    if DataKind.PATH in kinds:
        path = _read_path(source)
        values = _read_series(source, [path.label]).values
        jumps = np.abs(np.diff(values, axis=0)).sum(axis=1)
    series = _read_series(source) if DataKind.SERIES in kinds else None
    found = []
    for kind in kinds:
        if kind == DataKind.AGENTS and snapshots is not None:
            found.append(_get_agents_signature(snapshots))
        elif kind == DataKind.FIELD and frames is not None:
            found.append(_get_field_signature(frames))
        elif kind == DataKind.NETWORK and graphs is not None:
            found.append(_get_network_signature(graphs))
        elif kind == DataKind.PATH and path is not None and jumps is not None:
            found.append(_get_path_signature(path, jumps))
        elif series is not None:
            found.append(_get_series_signature(series, discrete=discrete))
    return SignaturesResult(kinds, discrete, found)


def _get_series_signature(series: _Series, *, discrete: bool) -> SignatureResult:
    """Return the power spectra of the series and the autocorrelation time.

    For a map, the return map is returned instead.
    """
    columns = series.values[:, :SERIES_COLUMNS]
    labels = series.labels[:SERIES_COLUMNS]
    times = series.times
    dt = float(np.median(np.diff(times))) if times.size > 1 else 1.0
    if discrete:
        curves = {label: (column[:-1], column[1:]) for label, column in zip(labels, columns.T, strict=True)}
        return SignatureResult(DataKind.SERIES, 'Return map', 'x(t)', 'x(t + 1)', curves, scatter=True)
    curves = {}
    for label, column in zip(labels, columns.T, strict=True):
        frequencies, density = _power_spectrum(column, dt)
        keep = (frequencies > 0) & (density > 0)
        curves[label] = (frequencies[keep], density[keep])
    values = {f'autocorrelation time of {labels[0]}': _autocorrelation_time(columns[:, 0], dt)}
    return SignatureResult(
        DataKind.SERIES,
        'Power spectrum',
        'frequency',
        'power spectral density',
        curves,
        values,
        xscale='log',
        yscale='log',
    )


def _get_path_signature(path: _JumpPath, jumps: Array) -> SignatureResult:
    """Return the survival function of waiting times and the dispersion of jump counts.

    The waiting times are those between jumps, and the dispersion is the dispersion index.
    """
    waiting = np.diff(path.times)
    values = {'dispersion index of jumps per frame': _dispersion_index(jumps)} if jumps.mean() > 0 else {}
    values['jumps'] = float(path.times.size - 1)
    curves = {'P(waiting time >= t)': _ccdf(waiting)} if waiting.size else {}
    return SignatureResult(
        DataKind.PATH,
        'Waiting times between jumps',
        'waiting time',
        'survival',
        curves,
        values,
        yscale='log',
    )


def _get_field_signature(frames: Array) -> SignatureResult:
    """Return the structure factor of the last frame.

    It comes with its peak wavelength or its correlation length.
    """
    last = frames[-1]
    wavenumbers, power = _structure_factor(last[None])
    peak = int(np.argmax(power))
    values = (
        {'peak wavelength': float(2 * np.pi / wavenumbers[peak])}
        if 0 < peak < power.size - 1
        else {'correlation length': _correlation_length(last[None], 'moment', 1.0)}
    )
    return SignatureResult(
        DataKind.FIELD,
        'Structure factor of the last frame',
        'wavenumber',
        'S(k)',
        {'S(k)': (wavenumbers, power)},
        values,
        xscale='log',
        yscale='log',
    )


def _get_order_signature(snapshots: _Snapshots) -> SignatureResult:
    """Return the polar order over time and the milling order of agents.

    The milling order is for agents with velocities in a plane.
    """
    if snapshots.velocities is not None:
        polar = _mean_vector_length(snapshots.velocities, vectors=True)
    else:
        angles = snapshots.directions if snapshots.directions is not None else snapshots.phases
        polar = _mean_vector_length(np.asarray(angles))
    curves = {'polar order': (snapshots.times, polar)}
    planar = snapshots.positions is not None and snapshots.positions.shape[-1] == PLANE
    if snapshots.velocities is not None and snapshots.positions is not None and planar:
        milling = _mean_rotation(snapshots.positions, snapshots.velocities)
        curves['milling order'] = (snapshots.times, milling)
    values = {name: float(curve[1][-1]) for name, curve in curves.items()}
    return SignatureResult(DataKind.AGENTS, 'Order over time', 'time', 'order', curves, values)


def _get_neighbor_signature(positions: Array, box: Array | None) -> SignatureResult:
    """Return the survival function of nearest-neighbour distances.

    It comes with the Poisson law of a plane in a box.
    """
    distances = _nearest_neighbor_distances(positions, None if box is None else box.tolist())
    observed = _ccdf(distances)
    curves = {'agents': observed}
    if box is not None and box.size == PLANE:
        density = positions.shape[0] / np.prod(box)
        curves['Poisson'] = (observed[0], np.exp(-density * np.pi * observed[0] ** 2))
    values = {'mean nearest-neighbour distance': float(distances.mean())}
    return SignatureResult(
        DataKind.AGENTS,
        'Nearest-neighbour distances',
        'distance',
        'P(distance >= r)',
        curves,
        values,
    )


def _get_agents_signature(snapshots: _Snapshots) -> SignatureResult:
    """Return the polar and milling orders, or the nearest-neighbour distances.

    The orders are over time, and the distances are compared with the Poisson law.
    """
    if snapshots.velocities is not None or snapshots.directions is not None or snapshots.phases is not None:
        return _get_order_signature(snapshots)
    if snapshots.positions is None:
        counts = np.full(snapshots.times.size, float(snapshots.ids.size))
        return SignatureResult(
            DataKind.AGENTS,
            'Agents present',
            'time',
            'agents',
            {'agents': (snapshots.times, counts)},
        )
    last = snapshots.positions[-1]
    if snapshots.box is not None and snapshots.periodic:
        return _get_neighbor_signature(np.mod(last, snapshots.box), snapshots.box)
    return _get_neighbor_signature(last, None)


def _get_network_signature(graphs: list[nx.Graph]) -> SignatureResult:
    """Return the degree distribution of the last network.

    It comes with its moments, clustering, and path length.
    """
    graph = graphs[-1]
    values = _degrees(graph).astype(float)
    summary = _summary(graph)
    stated = {
        'mean degree': float(values.mean()),
        'second moment': float(np.mean(values**2)),
        'clustering': float(np.mean(summary['clustering'])),
        'mean path length': float(np.mean(summary['path_length'])),
    }
    positive = values[values > 0]
    curves = {'P(degree >= k)': _ccdf(positive)} if positive.size else {}
    return SignatureResult(
        DataKind.NETWORK,
        'Degree distribution',
        'degree',
        'P(degree >= k)',
        curves,
        stated,
        xscale='log',
        yscale='log',
    )
