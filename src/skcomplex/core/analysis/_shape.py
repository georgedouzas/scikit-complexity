"""Measure the geometry of chains of points."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.runtime import TrajectoryResult
from ..errors import AnalysisError
from ..types import Array
from ._base import _get_kind_params, _read_snapshots, _validate_source
from .types import DataSource

KINDS: dict[str, dict[str, object]] = {'gyration': {}, 'end-to-end': {}, 'rmsd': {'reference': None}}
FRAME_DIMENSIONS = 3


@dataclass(frozen=True)
class ChainShapeResult:
    """A result of `chain_shape`, the geometry of a chain of points per frame.

    It holds one value per frame, the radius of gyration, the distance between the ends, or the
    deviation from a reference shape, such as the radius 1 of two points 2 apart. It reports the size of a polymer, the
    stretch of a strand of DNA, and how far a folding protein lies from its native shape.

    Read more in the user guide, under Analyse.

    Args:
        values:
            The value per frame.

    See Also:
        chain_shape: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import chain_shape
        >>> chain_shape(np.array([[[0.0, 0.0], [2.0, 0.0]]])).values.tolist()
        [1.0]
    """

    values: Array


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('agents')))
def chain_shape(
    source: DataSource,
    *,
    kind: str = 'gyration',
    kind_params: Mapping[str, object] | None = None,
    group: str | None = None,
) -> ChainShapeResult:
    """Return the geometry of a chain of points per frame.

    The chain is made of the positions of the members of a group in member order, and every frame gives one value of
    its size or shape, such as the distance 5 between the ends of a chain from `(0, 0)` to `(3, 4)`. It measures the
    size of a polymer, the end to end distance of a strand of DNA, and how far a folding protein lies from its native
    shape.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array of frames by points by dimensions.

        kind:
            `'gyration'` for the radius of gyration, `'end-to-end'` for the distance between the first and the last
            point, or `'rmsd'` for the root mean square deviation from `reference` after optimal superposition.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `reference`
            holds the positions the deviation of `'rmsd'` compares with, points by dimensions.

        group:
            The path of an agent or particle group of a trajectory, or the dotted name of a lattice state whose last
            axis holds the coordinates of a point, or `None` for the first agent or particle group.

    Returns:
        result:
            The value of every frame.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is given, the kind `'rmsd'` has no reference, or
            the positions are not frames by points by dimensions.

    See Also:
        displacement: Gives the mean squared distance particles travel over every lag.
        neighbors: Gives the neighbours of agents, grid cells, or network nodes.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import chain_shape
        >>> chain = np.array([[[0.0, 0.0], [3.0, 4.0]]])
        >>> chain_shape(chain, kind='end-to-end').values.tolist()
        [5.0]
    """
    _validate_source(chain_shape, source)
    params = _get_kind_params('chain_shape', kind, kind_params, KINDS)
    if kind == 'rmsd' and params['reference'] is None:
        error_msg = "chain_shape(kind='rmsd') compares with a reference. Pass kind_params={'reference': ...}."
        raise AnalysisError(error_msg)
    read = _read_positions(source, group) if isinstance(source, TrajectoryResult) else source
    positions: Array = np.asarray(read, dtype=float)
    if positions.ndim != FRAME_DIMENSIONS:
        error_msg = f'chain_shape reads frames by points by dimensions, not the shape {positions.shape}.'
        raise AnalysisError(error_msg)
    centred = positions - positions.mean(axis=1, keepdims=True)
    if kind == 'gyration':
        values = np.sqrt(np.mean(np.sum(centred**2, axis=2), axis=1))
    elif kind == 'end-to-end':
        values = np.linalg.norm(positions[:, -1] - positions[:, 0], axis=1)
    else:
        target = np.asarray(params['reference'], dtype=float)
        target = target - target.mean(axis=0)
        values = np.array([_deviation(frame, target) for frame in centred])
    return ChainShapeResult(values)


def _read_positions(source: TrajectoryResult, group: str | None) -> npt.ArrayLike:
    """Return the positions of a lattice state or of a group of a trajectory."""
    if group is not None and source.problem.states.has(group):
        return source.get_lattice(group)
    positions = _read_snapshots(source, group).positions
    if positions is None:
        error_msg = f'The members of {group or "the first group"} have no positions.'
        raise AnalysisError(error_msg)
    return positions


def _deviation(frame: Array, reference: Array) -> float:
    """Return the root mean square deviation of centred points from a reference.

    The reference is centred too. It is taken after superposition.
    """
    rotation, _ = Rotation.align_vectors(reference, frame)
    return float(np.sqrt(np.mean(np.sum((rotation.apply(frame) - reference) ** 2, axis=1))))
