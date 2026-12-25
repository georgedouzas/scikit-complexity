"""Test the `_neighborhood` module of `skcomplex.components.spaces`."""

import math

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.errors import BackendError, SpaceError, ValidationError
from skcomplex.systems import System

SQUARE = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
CROSS = ((-1, 0), (0, -1), (0, 1), (1, 0))
HEXAGON = ((0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1))


def test_radius_neighbourhood_needs_a_positive_radius():
    """Test that a radius neighbourhood takes a positive radius and rejects zero."""
    assert Neighborhood('radius', {'radius': 1.5}).prepare()._get_number('radius') == 1.5
    with pytest.raises(ValidationError, match='positive radius'):
        Neighborhood('radius', {'radius': 0.0}).prepare()


@pytest.mark.parametrize(
    ('radius', 'angle', 'message'),
    [(0.0, 1.0, 'positive radius'), (1.0, 0.0, 'half-angle'), (1.0, 4.0, 'half-angle')],
)
def test_radius_neighbourhood_checks_its_radius_and_angle(radius, angle, message):
    """Test that a cone needs a positive radius and a half-angle in (0, pi]."""
    with pytest.raises(ValidationError, match=message):
        Neighborhood('radius', {'radius': radius, 'angle': angle}).prepare()


def test_radius_neighbourhood_takes_the_whole_disk_by_default():
    """Test that a cone of half-angle pi is accepted, and that it is the default angle."""
    assert Neighborhood('radius', {'radius': 1.0, 'angle': math.pi}).prepare()._is_cone() is False
    assert Neighborhood('radius', {'radius': 1.0})._get_number('angle') == math.pi


@pytest.mark.parametrize(
    ('neighborhood', 'n_dim', 'offsets'),
    [
        (Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}), 2, SQUARE),
        (Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev', 'center': True}), 2, ((0, 0), *SQUARE)),
        (Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'}), 2, CROSS),
        (Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True}), 2, ((0, 0), *CROSS)),
        (Neighborhood('radius', {'radius': 1}), 2, CROSS),
        (Neighborhood('radius', {'radius': 1.5}), 2, SQUARE),
        (
            Neighborhood('radius', {'radius': 2, 'metric': 'chebyshev', 'center': True}),
            1,
            ((0,), (-2,), (-1,), (1,), (2,)),
        ),
        (Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'}), 2, HEXAGON),
        (Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal', 'center': True}), 2, ((0, 0), *HEXAGON)),
    ],
)
def test_radius_neighbourhood_lists_its_lattice_offsets_in_order(neighborhood, n_dim, offsets):
    """Test that every metric and centre gives the lattice offsets in their order."""
    assert neighborhood._get_offsets(n_dim) == offsets


@pytest.mark.parametrize(
    ('neighborhood', 'n_dim', 'size'),
    [
        (Neighborhood('radius', {'radius': 2, 'metric': 'chebyshev'}), 2, 24),
        (Neighborhood('radius', {'radius': 2, 'metric': 'chebyshev', 'center': True}), 3, 125),
        (Neighborhood('radius', {'radius': 2, 'metric': 'manhattan', 'center': True}), 2, 13),
        (Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}), 3, 26),
        (Neighborhood('radius', {'radius': 0.5, 'center': True}), 2, 1),
    ],
)
def test_radius_neighbourhood_counts_the_offsets_within_its_radius(neighborhood, n_dim, size):
    """Test that a lattice reads every offset within the radius under the metric."""
    assert len(neighborhood._get_offsets(n_dim)) == size


def test_radius_neighbourhood_needs_a_lattice_for_its_offsets():
    """Test that the offsets wait for the dimensions of a lattice, which the hexagonal metric fixes to two."""
    assert Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})._get_offsets() is None
    assert Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'})._get_offsets() == HEXAGON


def test_hexagonal_neighbourhood_of_radius_two_walks_its_rings():
    """Test that the hexagonal neighbourhood of radius 2 lists the inner ring, then the outer ring counterclockwise."""
    offsets = Neighborhood('radius', {'radius': 2, 'metric': 'hexagonal'})._get_offsets(2)
    assert offsets[:6] == HEXAGON
    assert offsets[6:] == (
        (0, 2),
        (1, 1),
        (2, 0),
        (2, -1),
        (2, -2),
        (1, -2),
        (0, -2),
        (-1, -1),
        (-2, 0),
        (-2, 1),
        (-2, 2),
        (-1, 2),
    )
    assert all(max(abs(a), abs(b), abs(a + b)) == 2 for a, b in offsets[6:])


def test_hexagonal_neighbourhood_puts_opposite_directions_three_apart():
    """Test that direction `k + 3` modulo 6 of the hexagonal neighbourhood is opposite to direction `k`."""
    offsets = Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'})._get_offsets(2)
    assert all(offsets[(k + 3) % 6] == (-offsets[k][0], -offsets[k][1]) for k in range(6))


@pytest.mark.parametrize(
    ('neighborhood', 'match'),
    [
        (Neighborhood('radius', {'radius': 1, 'metric': 'taxicab'}), 'metric'),
        (Neighborhood('radius', {'radius': 1, 'center': 'first'}), 'center of Neighborhood'),
    ],
)
def test_radius_neighbourhood_rejects_invalid_settings(neighborhood, match):
    """Test that an unknown metric and a centre that is not a boolean are rejected."""
    with pytest.raises(ValidationError, match=match):
        neighborhood.prepare()


@pytest.mark.parametrize(
    ('neighborhood', 'n_dim', 'match'),
    [
        (Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'}), 3, 'two dimensions'),
        (Neighborhood('radius', {'radius': 1, 'angle': math.pi / 2}), 2, 'cone'),
    ],
)
def test_radius_neighbourhood_rejects_lattices_it_cannot_cover(neighborhood, n_dim, match):
    """Test that a hexagonal neighbourhood outside two dimensions and a cone give no lattice offsets."""
    with pytest.raises(ValidationError, match=match):
        neighborhood._get_offsets(n_dim)


@pytest.mark.parametrize('k', [0, 2.5])
def test_nearest_neighbourhood_needs_a_whole_number_of_neighbours(k):
    """Test that a nearest neighbourhood rejects no neighbours and a fractional number of neighbours."""
    with pytest.raises(ValidationError, match='whole number'):
        Neighborhood('nearest', {'k': k}).prepare()


def _count(s):
    """Return the sum of the tags of the Delaunay neighbours, powers of two that name them, as the value `out`."""
    return [
        DynamicLaw(
            target=s.target.out,
            update=neighbors(s.target.other.tag, kind='sum', neighborhood=Neighborhood('delaunay')),
        ),
    ]


def _system(positions, side, boundary, backend='auto', tags=None):
    """Return members at positions in a square, tagged by ones or by given tags, that count their neighbours."""
    size = len(positions)
    values = {'out': np.zeros(size), 'tag': np.ones(size) if tags is None else tags, 'x': positions}
    cells = Element(
        'cells',
        values=values,
        n_members=size,
        space=ContinuousSpace(extent=(side, side), boundary=boundary),
    )
    counting = Interaction('counting', roles={'target': 'cells'}, laws=_count)
    return System(elements=[cells], interactions=[counting], backend=backend)


def _problem(positions, side, boundary, backend=None, tags=None):
    """Return the problem of members at positions in a square, tagged by ones or by given tags."""
    return _system(positions, side, boundary, backend or NumpyBackend(), tags).prepare()._problem


def _counts(problem, state=None):
    """Return the neighbour counts of every member after one update."""
    state = problem.initial_state if state is None else state
    return problem.states.read(problem.update(0.0, state, problem.initial_parameters), 'cells.out')


def test_delaunay_neighbours_of_a_square_and_its_centre():
    """Test that the centre of a square has four neighbours and every corner three."""
    positions = np.array([[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5], [1.0, 1.0]])
    counts = _counts(_problem(positions, 2.0, 'open'))
    assert counts.tolist() == [3.0, 3.0, 3.0, 3.0, 4.0]


def test_delaunay_neighbours_cross_a_periodic_boundary():
    """Test that members near opposite edges of a periodic square are neighbours, unlike in an open square."""
    positions = np.array([[0.1, 2.5], [4.9, 2.5], [2.5, 2.5], [2.0, 1.0], [3.0, 4.0], [2.5, 0.2], [2.6, 4.7]])
    tags = 2.0 ** np.arange(len(positions))

    def neighbours_of_first(boundary):
        total = int(_counts(_problem(positions, 5.0, boundary, tags=tags))[0])
        return {index for index in range(len(positions)) if total >> index & 1}

    assert 1 in neighbours_of_first('periodic')
    assert 1 not in neighbours_of_first('open')


def test_delaunay_neighbours_follow_moving_members():
    """Test that the neighbours of a member at a new position are those of the new position."""
    positions = np.array([[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0], [2.0, 2.0], [0.2, 2.0]])
    problem = _problem(positions, 4.0, 'open')
    moved = problem.initial_state.copy()
    _, indices = problem.states.locate('cells.x')
    values = moved[indices].reshape(-1, 2)
    values[5] = [3.8, 2.0]
    moved[indices] = values.ravel()
    fresh = _problem(values, 4.0, 'open')
    np.testing.assert_array_equal(_counts(problem, moved), _counts(fresh))


def test_delaunay_neighbourhood_does_not_run_on_numba():
    """Test that the Numba backend names the NumPy backend for Delaunay neighbourhoods."""
    positions = np.array([[0.5, 0.5], [1.5, 0.5], [1.0, 1.5]])
    with pytest.raises(BackendError, match='NumPy backend'):
        _problem(positions, 2.0, 'open', NumbaBackend())


def test_delaunay_neighbourhood_of_a_large_group_runs_on_numpy():
    """Test that a group of 1000 members, which defaults to Numba, runs Delaunay neighbourhoods on NumPy."""
    rng = np.random.default_rng(0)
    problem = _system(rng.uniform(0.0, 10.0, (1000, 2)), 10.0, 'open').prepare()._problem
    assert problem.backend == 'numpy'
    assert np.all(_counts(problem) >= 2)


def test_adjacency_neighbourhood_puts_the_node_first_when_it_is_included():
    """Test that an adjacency neighbourhood with its centre reads the node before its neighbours."""
    space = NetworkSpace(nx.star_graph(3)).prepare()
    assert space._get_neighbors(2, Neighborhood('adjacency', {'center': True})).tolist() == [2, 0]
    assert space._get_index_table(Neighborhood('adjacency', {'center': True})).shape == (4, 4)


def test_adjacency_neighbourhood_of_a_missing_layer_lists_the_layers():
    """Test that a neighbourhood that names a missing layer raises a space error that lists the layers."""
    space = NetworkSpace(nx.path_graph(5))
    people = Element('people', values={'x': [1.0, 0.0, 0.0, 0.0, 0.0]}, space=space)
    spread = Interaction(
        'spread',
        roles={'target': 'people'},
        laws=lambda s: [
            DynamicLaw(
                target=s.target.x,
                update=lambda infected, *contacts, **kwargs: np.maximum(infected, sum(contacts) > 0),
                update_params={'neighborhood': Neighborhood('adjacency', {'layer': 'work'})},
            ),
        ],
    )
    with pytest.raises(SpaceError, match=r"NetworkSpace 'space' has no layer 'work'\. Its layers are None\."):
        System(elements=[people], interactions=[spread]).prepare().simulate(horizon=2)
    with pytest.raises(SpaceError, match=r"no layer 'work'"):
        NetworkSpace(nx.path_graph(5)).prepare()._get_neighbor_pairs('work')


def test_coface_neighborhood_prepares_with_its_label():
    """Test that a coface neighbourhood keeps the label it is given."""
    assert Neighborhood('coface', label='faces').prepare().label == 'faces'


def test_lattice_neighbourhood_keeps_the_order_of_its_offsets():
    """Test that a lattice neighbourhood prepares its offsets as tuples of integers in the given order."""
    assert Neighborhood('lattice', {'offsets': [(1, 0), [0, -1]]}).prepare().offsets_ == ((1, 0), (0, -1))


def test_lattice_neighbourhood_rejects_offsets_of_different_dimensions():
    """Test that offsets of different numbers of dimensions are rejected by the check."""
    with pytest.raises(ValidationError, match='different numbers of dimensions'):
        Neighborhood('lattice', {'offsets': [(1, 0), (1,)]}).prepare()


def test_neighbourhood_rejects_an_unknown_kind_or_setting():
    """Test that a neighbourhood names an unknown kind, and a setting its kind does not take."""
    with pytest.raises(ValidationError, match="kind of Neighborhood 'neighborhood' is 'ring'"):
        Neighborhood('ring').prepare()
    with pytest.raises(ValidationError, match="hold 'k', which the kind 'radius' does not take"):
        Neighborhood('radius', {'k': 3}).prepare()


def test_neighbourhood_takes_the_defaults_of_its_kind():
    """Test that a setting left out of `kind_params` takes the default of its kind."""
    assert Neighborhood('radius')._get_number('radius') == 1.0
    assert Neighborhood('nearest')._get_number('k') == 5
    assert not Neighborhood('adjacency')._get_center()
