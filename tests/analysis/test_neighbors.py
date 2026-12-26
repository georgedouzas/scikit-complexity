"""Test nearest-neighbour distances, Clark-Evans ratios, radial distributions, and like-neighbour shares."""

import math
from functools import partial
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, sqrt

from skcomplex.analysis import NeighborsResult, neighbors
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import neighbors as neighbor_sum
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.solvers import SymplecticSolver
from skcomplex.errors import AnalysisError
from skcomplex.systems import System
from skcomplex.types import check_random_state

from ..conftest import _boids, _ising, _schelling, _vicsek

EMPTY = -1.0


def _lennard_jones_laws(cutoff: float, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Lennard-Jones force of the particles within the cutoff on every particle, over its mass."""
    x = s.target.x
    separation = x - s.target.other.x
    r = sqrt(separation.dot_product(separation))
    distance = SR.var('r', domain='positive')
    energy = 4 * s.epsilon * ((s.sigma / distance) ** 12 - (s.sigma / distance) ** 6)
    slope = energy.diff(distance).subs({distance: r})
    force = neighbor_sum(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': cutoff}))
    return [DynamicLaw(target=x.diff(s.t, 2), rate=force / s.inertia.mass)]


def _lennard_jones_fluid(
    *,
    n_particles: int = 400,
    density: float = 0.5,
    cutoff: float = 2.5,
    random_state: int | None = None,
) -> System:
    """Return the particles `fluid` of a Lennard-Jones fluid in a periodic box, started near a square lattice."""
    rng = check_random_state(random_state)
    size = float(np.sqrt(n_particles / density))
    side = int(np.ceil(np.sqrt(n_particles)))
    spacing = size / side
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)[:n_particles]
    positions = np.mod((grid + 0.5) * spacing + rng.normal(0, 0.02 * spacing, (n_particles, 2)), size)
    velocities = rng.normal(0, 1.0, (n_particles, 2))
    velocities -= velocities.mean(axis=0)
    box = ContinuousSpace(extent=(size, size), boundary='periodic')
    fluid = Element('fluid', values={'x': positions, "x'": velocities}, n_members=n_particles, space=box)
    inertia = Interaction(
        'inertia',
        roles={'target': 'fluid'},
        constants={'mass': 1.0},
        per_member={'mass': 'target'},
        laws=[],
    )
    lj = Interaction(
        'lj',
        roles={'target': 'fluid'},
        constants={'epsilon': 1.0, 'sigma': 1.0},
        laws=partial(_lennard_jones_laws, cutoff),
    )
    return System(
        'system',
        elements=[fluid],
        interactions=[inertia, lj],
        space=box,
        solver=SymplecticSolver(),
        random_state=random_state,
    )


def _neighbors(kind: str, source: object, **settings: object) -> NeighborsResult:
    """Return the neighbour analysis of a source for one kind, run."""
    return neighbors(source, kind=kind, kind_params=settings)


def _schelling_grid(side: int) -> np.ndarray:
    """Return the groups of a relaxed Schelling system with tolerance 0.5 on a grid, `EMPTY` for empty cells."""
    system = _schelling(shape=(side, side), threshold=0.5, random_state=0)
    trajectory = system.prepare().simulate(horizon=100)
    residents = trajectory.get_agents('residents', -1)
    group = np.asarray(system.get_params()['relocation__kind'])[residents.members]
    grid = np.full((side, side), EMPTY)
    places = np.asarray(residents.locations).astype(int)
    grid[places[:, 0], places[:, 1]] = group
    return grid


def _global_like_share(occupied: np.ndarray) -> float:
    """Return the share of like pairs expected when the states of occupied cells are arranged at random."""
    _, counts = np.unique(occupied, return_counts=True)
    return float(np.sum(counts * (counts - 1)) / (occupied.size * (occupied.size - 1)))


def test_clark_evans_ratio_random_and_ordered_positions():
    """Test that random points give 1 and a triangular lattice gives above 2."""
    points = np.random.default_rng(4).random((2000, 2))
    assert _neighbors('clark-evans', points, box=[1.0, 1.0]).ratio[0] == pytest.approx(1, abs=0.05)
    rows, columns = np.meshgrid(np.arange(40), np.arange(46), indexing='ij')
    lattice = np.column_stack([(columns + 0.5 * (rows % 2)).ravel(), (rows * math.sqrt(3) / 2).ravel()])
    assert _neighbors('clark-evans', lattice, box=[46.0, 40 * math.sqrt(3) / 2]).ratio[0] > 2
    assert _neighbors('distances', lattice[:3]).distances[0].tolist() == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.slow
def test_radial_distribution_of_a_gas_and_a_fluid():
    """Test that an ideal gas gives g = 1 and a dense Lennard-Jones fluid peaks at 2^(1/6) sigma."""
    rng = np.random.default_rng(5)
    gas = rng.random((20, 4000, 2)) * 20
    density = _neighbors('radial-distribution', gas, box=[20.0, 20.0], bins=20).distribution
    assert np.all(np.abs(density - 1) < 0.05)
    trajectory = _lennard_jones_fluid(random_state=0).prepare().simulate(horizon=np.arange(101) * 0.005)
    box = np.asarray(trajectory.problem.system.space.extent_, dtype=float)
    positions = np.mod(np.asarray(trajectory.get_values('fluid.x'), dtype=float)[-10:], box)
    fluid = _neighbors('radial-distribution', positions, box=box, bins=150, r_max=3.0)
    assert fluid.radii[fluid.distribution.argmax()] == pytest.approx(2 ** (1 / 6), rel=0.05)


def test_neighbor_distances_of_every_frame_of_a_trajectory():
    """Test that a flock in a periodic box gives one distance per agent and frame and one ratio per frame."""
    trajectory = _boids(random_state=0).prepare().simulate(horizon=3)
    distances = _neighbors('distances', trajectory).distances
    assert distances.shape == (len(trajectory.times), trajectory.get_agents('flock', 0).ids.size)
    assert np.all(distances > 0)
    if trajectory.problem.agent_space.periodic_:
        assert _neighbors('clark-evans', trajectory).ratio.shape == (len(trajectory.times),)


@pytest.mark.slow
def test_like_neighbor_share_same_index_on_two_domains():
    """Test that a relaxed Schelling system and a quenched Ising lattice exceed 0.75, unlike random arrangements."""
    rng = np.random.default_rng(0)
    schelling = _schelling_grid(40)
    quench = _ising(shape=64, temperature=1.0, random_state=0).prepare().simulate(horizon=np.arange(201.0))
    ising = quench.get_lattice('spins.spin')[-1]
    for grid, empty in ((schelling, EMPTY), (ising, None)):
        assert _neighbors('like-share', grid, empty=empty).share[0] > 0.75
        occupied = grid != EMPTY if empty is not None else np.ones(grid.shape, dtype=bool)
        shares = []
        for _ in range(20):
            shuffled = grid.copy()
            shuffled[occupied] = rng.permutation(grid[occupied])
            shares.append(_neighbors('like-share', shuffled, empty=empty).share[0])
        assert np.mean(shares) == pytest.approx(_global_like_share(grid[occupied]), abs=0.02)


def test_like_neighbor_share_on_a_grid_with_fixed_edges():
    """Test that fixed edges count only the cells inside the grid, while the grid wraps by default."""
    grid = [[1, 1, 2, 2]] * 4
    fixed = _neighbors('like-share', grid, periodic=False).share[0]
    assert fixed == pytest.approx((8 * 1 + 4 * 5 / 8 + 4 * 3 / 5) / 16, abs=1e-12)
    assert fixed == pytest.approx(0.80625, abs=1e-12)
    assert _neighbors('like-share', grid).share[0] == pytest.approx(0.625, abs=1e-12)


def test_like_neighbor_share_on_networks():
    """Test the like share along the edges of a network, and the error of a node without a state."""
    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, {0: 0, 1: 0, 2: 1, 3: 1}, 'state')
    assert _neighbors('like-share', graph).share[0] == pytest.approx(2 / 3)
    with pytest.raises(AnalysisError, match='no attribute'):
        _neighbors('like-share', nx.path_graph(3))


def test_neighbor_analysis_checks_its_settings():
    """Test the errors of an unknown kind, an ignored setting, and a Clark-Evans ratio without a box."""
    with pytest.raises(AnalysisError, match='Use one of distances'):
        neighbors(np.zeros(10), kind='voronoi')
    with pytest.raises(AnalysisError, match="does not read 'bins'"):
        neighbors(np.zeros(10), kind='distances', kind_params={'bins': 10})
    with pytest.raises(AnalysisError, match='needs a periodic box'):
        _neighbors('clark-evans', np.random.default_rng(0).random((10, 2)))


def test_radius_pairs_cross_a_periodic_edge():
    """Test that two agents at 0.1 and 9.9 of a periodic box of side 10 form one pair of degree 1 each."""
    result = _neighbors('radius', [[0.1, 5.0], [9.9, 5.0], [5.0, 5.0]], box=[10.0, 10.0], r_max=0.5)
    assert [pairs.tolist() for pairs in result.pairs] == [[[0, 1]]]
    assert result.degrees.tolist() == [[1, 1, 0]]


def test_radius_pairs_of_every_frame_of_a_flock():
    """Test that the pairs of a Vicsek flock are the agents within the radius at every frame, as its network."""
    trajectory = _vicsek(n_particles=80, size=5.0, random_state=0).prepare().simulate(horizon=2)
    result = _neighbors('radius', trajectory, r_max=1.0)
    assert len(result.pairs) == trajectory.times.size
    assert result.degrees.shape == (trajectory.times.size, 80)
    for frame, pairs in enumerate(result.pairs):
        network = trajectory.get_network(frame)
        assert pairs.tolist() == np.column_stack([network.sources, network.targets]).tolist()
        assert result.degrees[frame].sum() == 2 * len(pairs)


def test_radius_pairs_need_a_positive_radius():
    """Test that the radius kind raises an error without a positive radius."""
    with pytest.raises(AnalysisError, match='Use a positive radius'):
        _neighbors('radius', np.zeros((3, 2)))
