"""Test the `_continuous` module of `skcomplex.core.components.spaces`."""

import numpy as np
import pytest
from shapely import Point, Polygon, box
from sklearn.base import clone

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.solvers import RungeKuttaSolver, ScipyODESolver
from skcomplex.core.errors import SpaceError, ValidationError
from skcomplex.core.systems import System

from ....conftest import _horizon


def _ball(x: float, velocity: float, boundary: str, solver: object = 'auto') -> System:
    """Return one point `p` of a box of side 1 at a position, which moves at a starting velocity with no law."""
    box = ContinuousSpace(extent=(1.0,), boundary=boundary)
    ball = Element('p', values={'x': [[x]], "x'": [[velocity]]}, n_members=1, space=box)
    return System(elements=[ball], solver=solver)


@pytest.mark.parametrize(
    ('space', 'message'),
    [
        (ContinuousSpace(extent=(1.0, -1.0)), 'positive side'),
        (ContinuousSpace(extent=(1.0, 1.0), n_dim=3), 'positive side'),
        (ContinuousSpace(), 'number of dimensions'),
        (ContinuousSpace(extent=(1.0,), boundary='sticky'), 'boundary of ContinuousSpace'),
        (ContinuousSpace(n_dim=2, boundary='periodic'), 'no walls'),
    ],
)
def test_continuous_space_constructor_only_stores_its_arguments(space, message):
    """Test that an invalid space is built without error and rejected by its check."""
    with pytest.raises(ValidationError, match=message):
        space.prepare()


def test_continuous_space_prepares_its_box():
    """Test that a prepared box has its extent, its dimension, its boundary, and no sites."""
    space = ContinuousSpace(extent=(10.0, 5.0), boundary='periodic').prepare()
    assert space.extent_ == (10.0, 5.0)
    assert (space.size_, space.n_dim_, space.shape_, space.periodic_) == (None, 2, (), True)
    assert space.positions_.shape == (0, 2)
    assert space.default_visual_ is None


def test_unbounded_continuous_space_takes_its_dimension():
    """Test that an unbounded space has the given dimension and no extent."""
    space = ContinuousSpace(n_dim=3).prepare()
    assert (space.extent_, space.n_dim_, space.periodic_) == ((), 3, False)


def test_continuous_space_has_no_neighbours_of_a_site():
    """Test that a site of a continuous space has no neighbours, since positions are states of the members."""
    assert ContinuousSpace(extent=(1.0, 1.0)).prepare()._get_neighbors(0).tolist() == []


def test_continuous_space_clones_from_its_arguments():
    """Test that a clone of a box has the same extent and boundary."""
    space = clone(ContinuousSpace(extent=(2.0, 3.0), boundary='reflecting')).prepare()
    assert space.extent_ == (2.0, 3.0)
    assert space.boundary == 'reflecting'
    assert np.array_equal(space.positions_, np.zeros((0, 2)))


def test_continuous_space_indexes_its_regions():
    """Test that the derived index of a layer of three regions answers which of them contains a point."""
    regions = [box(0.0, 0.0, 1.0, 1.0), box(2.0, 0.0, 3.0, 1.0), box(0.0, 2.0, 1.0, 3.0)]
    space = ContinuousSpace(extent=(4.0, 4.0), regions={'census': regions}).prepare()
    assert space.regions['census'] is regions
    assert space.regions_['census'].query(Point(2.5, 0.5), predicate='intersects').tolist() == [1]
    assert space.regions_['census'].query(Point(3.5, 3.5), predicate='intersects').tolist() == []
    assert ContinuousSpace(extent=(4.0, 4.0)).prepare().regions_ == {}


def test_continuous_space_indexes_a_named_region_as_a_layer_of_one_polygon():
    """Test that a region named by itself, beside a layer, is indexed as a layer that holds its one polygon."""
    tract = box(0.0, 0.0, 1.0, 1.0)
    space = ContinuousSpace(extent=(4.0, 4.0), regions={'tract_1': tract, 'parks': [box(2.0, 2.0, 3.0, 3.0)]})
    index = space.prepare().regions_['tract_1']
    assert index.query(Point(0.5, 0.5), predicate='intersects').tolist() == [0]
    assert index.geometries.tolist() == [tract]


def test_continuous_space_clones_with_its_regions():
    """Test that a clone of a space keeps its layers and indexes them."""
    space = clone(ContinuousSpace(extent=(4.0, 4.0), regions={'parks': [box(0.0, 0.0, 1.0, 1.0)]}))
    assert list(space.prepare().regions_) == ['parks']


@pytest.mark.parametrize(
    ('region', 'message'),
    [
        (Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]), "of ContinuousSpace 'space' is not a valid polygon"),
        (Polygon(), "of ContinuousSpace 'space' is not a valid polygon"),
        (Point(0.0, 0.0), "of ContinuousSpace 'space' is <POINT"),
        (Polygon([(0, 0, 1), (1, 0, 1), (1, 1, 1)]), "of ContinuousSpace 'space' is <POLYGON Z"),
    ],
)
def test_continuous_space_rejects_invalid_regions(region, message):
    """Test that preparing a space with an invalid region raises an error that names the layer and the region."""
    space = ContinuousSpace(extent=(4.0, 4.0), regions={'places': [box(0.0, 0.0, 1.0, 1.0), region]})
    with pytest.raises(SpaceError, match=message):
        space.prepare()


def test_continuous_space_keeps_regions_in_two_dimensions():
    """Test that a space with regions and three sides raises an error that names the layer and the dimension."""
    space = ContinuousSpace(extent=(4.0, 4.0, 4.0), regions={'places': [box(0.0, 0.0, 1.0, 1.0)]})
    with pytest.raises(SpaceError, match=r'places.*3 dimensions'):
        space.prepare()


def test_reflecting_box_reverses_crossing_particle():
    """Test that a particle crossing a wall comes back into the box with its velocity reversed."""
    trajectory = _ball(0.9, 1.0, 'reflecting').prepare().simulate(horizon=_horizon(0.2, 0.2))
    assert trajectory.get_values('p.x')[-1, 0, 0] == pytest.approx(0.9)
    assert trajectory.get_values("p.x'")[-1, 0, 0] == pytest.approx(-1.0)


def test_periodic_box_wraps_leaving_particle():
    """Test that a particle leaving through one side enters through the opposite side."""
    trajectory = _ball(0.9, 1.0, 'periodic').prepare().simulate(horizon=_horizon(0.2, 0.2))
    assert trajectory.get_values('p.x')[-1, 0, 0] == pytest.approx(0.1)
    assert trajectory.get_values("p.x'")[-1, 0, 0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    'solver',
    [pytest.param(RungeKuttaSolver(), marks=pytest.mark.slow), ScipyODESolver()],
    ids=['rk4', 'scipy'],
)
def test_long_frame_keeps_particle_in_reflecting_box(solver):
    """Test that a frame of duration 5 reflects a particle four times and ends at 0.5 with velocity -1."""
    trajectory = _ball(0.5, 1.0, 'reflecting', solver).prepare().simulate(horizon=_horizon(5, 5))
    assert trajectory.get_values('p.x')[-1, 0, 0] == pytest.approx(0.5, abs=1e-6)
    assert trajectory.get_values("p.x'")[-1, 0, 0] == pytest.approx(-1.0, abs=1e-6)
