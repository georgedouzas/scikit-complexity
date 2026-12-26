"""Test the defects of a field of axes or vectors."""

import math
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest

from skcomplex.analysis import defects
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.errors import AnalysisError
from skcomplex.systems import System
from skcomplex.types import Period

from ..conftest import _horizon


class PhaseOscillatorElement(Element):
    """Phase oscillators, phases `theta` on the circle."""

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.theta = theta


def _rotation_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rotation of the phase at its natural frequency, `theta' = omega`."""
    return [DynamicLaw(target=s.target.theta.diff(s.t), rate=s.omega)]


def _defect_pair(size):
    """Return a periodic nematic field with a +1/2 defect at a plaquette and a -1/2 defect at another one."""
    rows, columns = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    images = range(-2, 3)
    angle = np.zeros((size, size))
    for shift_row in images:
        for shift_column in images:
            for centre, charge in ((size / 4 - 0.5, 0.5), (3 * size / 4 - 0.5, -0.5)):
                row = rows - (centre + shift_row * size)
                column = columns - (size / 2 - 0.5 + shift_column * size)
                angle += charge * np.arctan2(row, column)
    return angle


def test_run_finds_a_pair_of_nematic_defects():
    """A periodic nematic field holds one +1/2 and one -1/2 defect within one spacing of their sites."""
    size = 32
    found = defects(_defect_pair(size), period=np.pi)
    charges = found.charges[0]
    assert sorted(charges.tolist()) == [-0.5, 0.5]
    plus = found.positions[0][charges > 0][0]
    minus = found.positions[0][charges < 0][0]
    assert np.max(np.abs(plus - [size / 4 - 0.5, size / 2 - 0.5])) <= 1.0
    assert np.max(np.abs(minus - [3 * size / 4 - 0.5, size / 2 - 0.5])) <= 1.0


def test_run_finds_one_vortex_of_a_vector_field():
    """A vector field with one vortex holds one defect of charge 1."""
    rows, columns = np.meshgrid(np.arange(16.0), np.arange(16.0), indexing='ij')
    found = defects(np.arctan2(rows - 7.5, columns - 7.5), period=2 * np.pi, kind_params={'periodic': False})
    assert found.charges[0].tolist() == [1.0]


def test_run_reads_every_frame():
    """An array of three dimensions holds one list of defects per frame."""
    frames = np.stack([np.zeros((6, 6)), _defect_pair(6)])
    found = defects(frames)
    assert [len(item) for item in found.charges] == [0, 2]


def test_check_rejects_a_period_that_is_not_positive():
    """A period of 0 raises an error."""
    with pytest.raises(AnalysisError, match='period'):
        defects(np.zeros((3, 3)), period=0.0)


def test_prepare_rejects_a_field_of_another_rank():
    """A field of one dimension raises an error."""
    with pytest.raises(AnalysisError, match='two-dimensional'):
        defects(np.zeros(4))


def test_defect_charges_of_a_periodic_grid_sum_to_zero_at_half_turn_ties():
    """Test that 100 levels mapped to phases, with changes of exactly half a turn, give charges that sum to 0."""
    levels = np.random.default_rng(0).integers(0, 100, size=(32, 32))
    result = defects(2 * np.pi * levels / 100, period=2 * np.pi)
    assert float(np.sum(result.charges[0])) == 0.0
    assert len(result.charges[0]) > 0


def _vortex_pair(size):
    """Return a periodic vector field with a +1 vortex in its upper half and a -1 vortex in its lower half."""
    rows, columns = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    images = range(-2, 3)
    angle = np.zeros((size, size))
    for shift_row in images:
        for shift_column in images:
            for centre, charge in ((size / 4 - 0.5, 1.0), (3 * size / 4 - 0.5, -1.0)):
                row = rows - (centre + shift_row * size)
                column = columns - (size / 2 - 0.5 + shift_column * size)
                angle += charge * np.arctan2(row, column)
    return angle


def _border(field, first, last):
    """Return the angles of a field along the border of the square of sites from `first` to `last`, in order.

    The border runs right along the top row, down the right column, left along the bottom row, and up the left column,
    the way a plaquette of `defects` is walked.
    """
    top, left = first
    bottom, right = last
    return np.concatenate(
        [
            field[top, left:right],
            field[top:bottom, right],
            field[bottom, right:left:-1],
            field[bottom:top:-1, left],
        ],
    )


def test_points_take_periodic_in_kind_params():
    """A field read with periodic=False in kind_params has only the plaquettes between its sites."""
    size = 8
    found = defects(_defect_pair(size), kind_params={'periodic': False})
    every = defects(_defect_pair(size))
    assert all(np.all(item < size - 1) for item in found.positions[0])
    assert len(every.charges[0]) == 2


def test_points_kind_is_the_default_and_leaves_windings_empty():
    """Without kind, defects gives the same charges as kind='points' and empty windings."""
    field = _defect_pair(16)
    default, points = defects(field), defects(field, kind='points')
    assert default.charges[0].tolist() == points.charges[0].tolist()
    assert default.positions[0].tolist() == points.positions[0].tolist()
    assert default.windings.shape == (0,)


def test_winding_rejects_the_periodic_setting():
    """The winding kind reads no setting, so periodic in kind_params raises an error naming it."""
    with pytest.raises(AnalysisError, match='periodic'):
        defects(np.zeros(8), kind='winding', kind_params={'periodic': False})


def test_winding_of_one_full_turn_is_minus_one():
    """A phase that falls by one full turn around a ring of 64 sites winds -1, as in issue #127."""
    alpha = -2 * np.pi * np.arange(64) / 64
    found = defects(alpha, period=2 * np.pi, kind='winding')
    assert found.windings.tolist() == [-1.0]
    assert found.positions == []
    assert found.charges == []


def test_winding_of_opposite_pulses_is_zero():
    """A ring of 128 angles with one pulse of winding +1 and one of winding -1 winds 0."""
    sites = np.arange(128)
    rise = np.clip((sites - 16) / 32, 0, 1)
    fall = np.clip((sites - 80) / 32, 0, 1)
    alpha = 2 * np.pi * (rise - fall)
    assert defects(alpha, period=2 * np.pi, kind='winding').windings.tolist() == [0.0]


def test_winding_of_a_constant_field_is_zero():
    """A ring of 64 equal angles winds 0."""
    assert defects(np.full(64, 1.3), period=2 * np.pi, kind='winding').windings.tolist() == [0.0]


def test_winding_reads_one_ring_per_frame():
    """The rows of twisted states 2 pi q k / 50 for q of 0, 2, and -3 wind 0, 2, and -3."""
    sites = np.arange(50)
    frames = np.stack([np.mod(2 * np.pi * q * sites / 50, 2 * np.pi) for q in (0, 2, -3)])
    assert defects(frames, period=2 * np.pi, kind='winding').windings.tolist() == [0.0, 2.0, -3.0]


def test_winding_of_axes_is_half_a_turn():
    """A ring of axes that turn by half a turn winds 1/2, the charge of a +1/2 defect."""
    alpha = np.pi * np.arange(40) / 40
    assert defects(alpha, period=np.pi, kind='winding').windings.tolist() == [0.5]


@pytest.mark.parametrize(
    ('angles', 'period', 'match'),
    [
        (np.zeros((2, 3, 4)), np.pi, r'\(2, 3, 4\)'),
        (np.zeros(1), np.pi, r'\(1, 1\)'),
        (np.zeros(8), 0.0, 'period'),
    ],
)
def test_winding_rejects_invalid_input(angles, period, match):
    """Arrays of three dimensions, rings of one angle, and periods that are not positive raise an error."""
    with pytest.raises(AnalysisError, match=match):
        defects(angles, period=period, kind='winding')


def test_winding_reads_the_state_of_a_group_on_a_ring():
    """A run of phase oscillators on a ring started in the twisted state q = 2 winds 2 at every frame."""
    size = 20
    theta = np.mod(2 * np.pi * 2 * np.arange(size) / size, 2 * np.pi)
    ring = PhaseOscillatorElement('ring', theta=theta.tolist(), n_members=size)
    turn = Interaction('turn', roles={'target': 'ring'}, constants={'omega': 1.0}, laws=_rotation_laws)
    trajectory = System(elements=[ring], interactions=[turn]).prepare().simulate(horizon=_horizon(2, 0.5))
    found = defects(trajectory, period=2 * np.pi, kind='winding', variables=['ring.theta'])
    assert found.windings.tolist() == [2.0] * len(trajectory.times)


@pytest.mark.parametrize(('last', 'expected'), [((14, 25), 1.0), ((28, 25), 0.0)])
def test_winding_along_a_contour_matches_the_enclosed_charges(last, expected):
    """The winding along the border of a square equals the sum of the charges defects finds inside it."""
    size = 32
    field = _vortex_pair(size)
    first = (3, 6)
    winding = defects(_border(field, first, last), period=2 * np.pi, kind='winding').windings[0]
    found = defects(field, period=2 * np.pi)
    inside = np.all((found.positions[0] > first) & (found.positions[0] < last), axis=1)
    assert winding == pytest.approx(expected)
    assert winding == pytest.approx(float(np.sum(found.charges[0][inside])))
