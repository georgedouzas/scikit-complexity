"""Find the point defects of a field of angles, and its winding along a ring."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.runtime import TrajectoryResult
from ..errors import AnalysisError
from ..types import Array
from ._base import _get_kind_params, _get_lattice_names, _read_fields, _validate_source
from .types import DataSource

FIELD_RANK = 2
RING_RANK = 1
MIN_RING_SIZE = 2
CHARGE_TOLERANCE = 1e-6
KINDS: dict[str, dict[str, object]] = {
    'points': {'periodic': True},
    'winding': {},
}


@dataclass(frozen=True)
class DefectsResult:
    """A result of `defects`, the point defects or the winding of a field of angles.

    It holds, for every frame, the positions of the defects and their charges, the number of whole turns the angle
    makes around each, such as one defect of charge 1 at the centre of a vortex, or else the number of whole turns the
    angle makes along a closed ring. It reports the vortices of a superfluid, the defects of a liquid crystal, the
    swirls of a swarm of bacteria, and the twist of phase oscillators on a ring.

    Read more in the user guide, under Analyse.

    Args:
        positions:
            The centres of the plaquettes with a defect at every frame, each an array of defects by dimensions, or an
            empty list for the kind `'winding'`.

        charges:
            The charges of the defects at every frame, each an array in the order of `positions`, or an empty list for
            the kind `'winding'`.

        windings:
            The winding of the angles along the ring at every frame, in whole turns, or an empty array for the kind
            `'points'`.

    See Also:
        defects: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import defects
        >>> rows, columns = np.meshgrid(np.arange(8.0), np.arange(8.0), indexing='ij')
        >>> result = defects(np.arctan2(rows - 3.5, columns - 3.5), period=2 * np.pi, kind_params={'periodic': False})
        >>> result.positions[0].tolist(), result.charges[0].tolist(), result.windings.tolist()
        ([[3.5, 3.5]], [1.0], [])
    """

    positions: list[Array]
    charges: list[Array]
    windings: Array = field(default_factory=lambda: np.empty(0))


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('field')))
def defects(
    source: DataSource,
    *,
    kind: str = 'points',
    kind_params: Mapping[str, object] | None = None,
    period: float = np.pi,
    variables: Sequence[str] | None = None,
) -> DefectsResult:
    """Return the point defects of a field of angles, or its winding along a ring.

    Around every square of four neighbouring sites it adds the changes of the angle along the sides, each wrapped to
    within half a turn, and divides by a whole turn, so a square the angle winds around once holds a defect of charge 1.
    The change along every edge is wrapped once, so the charges of a periodic grid always sum to 0, even where a change
    is exactly half a turn. Along a closed ring it adds the wrapped changes from every angle to the next, the last angle
    followed by the first, and divides by a whole turn, so the winding has the unit of the charges. It finds the
    vortices of a superfluid, the defects of a liquid crystal, the swirls of a swarm of bacteria, and the twist of a
    wave on a ring.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array of angles. For `'points'` an array of two dimensions is one field and one of
            three dimensions one field per frame. For `'winding'` an array of one dimension is one ring and one of two
            dimensions one ring per row, a frame.

        kind:
            What to return. `'points'` gives the point defects of a two-dimensional field, their positions and charges.
            `'winding'` gives the winding of the angles along a closed ring at every frame, such as `q` for a twisted
            state `2 pi q k / N` of phase oscillators on a ring. The winding is a whole number for vectors and a
            multiple of `1/2` for axes. It counts the turns of the field only when neighbouring angles of the ring
            differ by less than half a period.

        kind_params:
            The settings of the kind, or `None` for their defaults, which `KINDS` lists for every kind. `periodic` is
            whether the lattice of `'points'` joins its opposite edges, or has plaquettes only between its sites.
            `'winding'` takes no setting, since a ring is always closed.

        period:
            The period of the angles, `np.pi` for axes without head and tail and `2 * np.pi` for vectors.

        variables:
            The state of a trajectory to read, or `None` for its first lattice state. For `'winding'` it may name the
            state of a group, read as a ring of its members in their order.

    Returns:
        result:
            The positions and the charges of the defects of every frame, or the winding of every frame.

    Raises:
        AnalysisError:
            The kind or its settings are unknown, the period is not positive, the field is not two-dimensional, the
            ring has more than one dimension or fewer than two angles, or the members of the group change.

    See Also:
        alignment: Measures how well the members line up.
        domains: Finds the regions of a field.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import defects
        >>> alpha = -2 * np.pi * np.arange(64) / 64
        >>> defects(alpha, period=2 * np.pi, kind='winding').windings.tolist()
        [-1.0]
    """
    _validate_source(defects, source)
    params = _get_kind_params('defects', kind, kind_params, KINDS)
    if not period > 0:
        error_msg = f'The period of the angles is {period!r}. Give a positive number.'
        raise AnalysisError(error_msg)
    name = variables[0] if variables else None
    if kind == 'winding':
        return DefectsResult([], [], _ring_windings(_read_rings(source, name), period))
    frames = _read_fields(source, name)
    if frames.ndim not in {FIELD_RANK, FIELD_RANK + 1}:
        error_msg = f'defects reads a two-dimensional field, but got the shape {frames.shape}.'
        raise AnalysisError(error_msg)
    angles = frames[None] if frames.ndim == FIELD_RANK else frames
    positions, charges = [], []
    for frame in angles:
        windings = _windings(frame, period, periodic=params['periodic'])
        found = np.argwhere(np.abs(windings) > CHARGE_TOLERANCE)
        positions.append(np.asarray(found + 0.5, dtype=float))
        charges.append(np.round(windings[tuple(found.T)], 6))
    return DefectsResult(positions, charges)


def _wrapped(differences: Array, period: float) -> Array:
    """Return differences of angles in one period around 0."""
    half = period / 2
    return np.mod(differences + half, period) - half


def _windings(angles: Array, period: float, *, periodic: bool) -> Array:
    """Return the winding around every plaquette of a frame, in units of a full turn.

    The change along every edge is wrapped once, from a site to its right or lower neighbour, and a plaquette that walks
    the edge the other way takes its negative, so a change of exactly half a turn cancels between two plaquettes.
    """
    across = _wrapped(np.roll(angles, -1, axis=1) - angles, period)
    down = _wrapped(np.roll(angles, -1, axis=0) - angles, period)
    windings = (across + np.roll(down, -1, axis=1) - np.roll(across, -1, axis=0) - down) / (2 * np.pi)
    return np.asarray(windings) if periodic else np.asarray(windings)[:-1, :-1]


def _read_rings(source: DataSource, name: str | None) -> Array:
    """Return the angles of a ring at every frame, one row per frame.

    A trajectory gives its lattice state, or the state of a group that `name` names, one member per site in member
    order.
    """
    if isinstance(source, TrajectoryResult) and name is not None and name not in _get_lattice_names(source.problem):
        values = source.get_values(name)
        if isinstance(values, list):
            error_msg = f'defects reads the state {name!r} as a ring, but the members of its group change over time.'
            raise AnalysisError(error_msg)
        rings = np.asarray(values, dtype=float).reshape(len(source.times), -1)
    else:
        rings = _read_fields(source, name)
    if rings.ndim not in {RING_RANK, RING_RANK + 1}:
        error_msg = f'defects of kind winding reads a ring of angles or one per frame, but got the shape {rings.shape}.'
        raise AnalysisError(error_msg)
    rings = rings[None] if rings.ndim == RING_RANK else rings
    if rings.shape[-1] < MIN_RING_SIZE:
        error_msg = f'defects of kind winding needs at least two angles per ring, but got the shape {rings.shape}.'
        raise AnalysisError(error_msg)
    return rings


def _ring_windings(frames: Array, period: float) -> Array:
    """Return the winding of the angles along a closed ring at every frame, in turns.

    The change from every angle to the next is wrapped to within half a period, and the last angle is followed by the
    first.
    """
    changes = _wrapped(np.roll(frames, -1, axis=-1) - frames, period)
    return np.round(np.sum(changes, axis=-1) / (2 * np.pi), 6)
