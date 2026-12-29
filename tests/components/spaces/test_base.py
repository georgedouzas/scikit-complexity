"""Test the `_base` module of `skcomplex.components.spaces`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.components.spaces import (
    BaseNeighborhood,
    BaseSpace,
    CellComplexSpace,
    ContinuousSpace,
    LatticeSpace,
    Neighborhood,
    NetworkSpace,
    PhaseSpace,
)
from skcomplex.errors import SpaceError
from skcomplex.systems import Element, Interaction, System


class SidesNeighborhood(BaseNeighborhood):
    """Neighbourhood of the sites on either side of a site of a ring."""

    def __init__(self, steps=(-1, 1), *, label='neighborhood'):
        super().__init__(label)
        self.steps = steps


class RingSpace(BaseSpace):
    """Ring of sites whose neighbours are the sites on either side."""

    def __init__(self, n=4, *, label='space'):
        super().__init__(label)
        self.n = n

    def _prepare(self, context=None):
        """Set the facts of the ring."""
        self.size_, self.n_dim_, self.shape_ = self.n, 1, (self.n,)
        self.positions_ = np.arange(self.n, dtype=float)[:, None]
        self.periodic_, self.default_visual_ = True, 'sites'

    def _get_default_neighborhood(self):
        """Return the two sides."""
        return SidesNeighborhood()

    def _get_index_table(self, neighborhood):
        """Return the site at every step of every site."""
        return np.array([[(site + step) % self.n for step in neighborhood.steps] for site in range(self.n)])


class EmptySpace(BaseSpace):
    """Space without sites that implements none of the neighbourhood hooks."""

    def __init__(self, *, label='space'):
        super().__init__(label)

    def _prepare(self, context=None):
        """Set no sites."""
        self.size_ = None


def test_space_reads_the_neighbours_of_a_site_through_its_hooks():
    """Test that a space written with the table hooks gives the neighbours of the default or a given neighbourhood."""
    space = RingSpace().prepare()
    assert (space.size_, space.n_dim_, space.periodic_) == (4, 1, True)
    assert space._get_neighbors(0).tolist() == [3, 1]
    assert space._get_neighbors(1, SidesNeighborhood((2,))).tolist() == [3]


def test_space_counts_its_sites_only():
    """Test that a space counts its sites as parts, and has no edges."""
    space = RingSpace().prepare()
    assert space._count_parts('sites') == 4
    with pytest.raises(SpaceError, match='no edges'):
        space._count_parts('edges')


def test_space_contributes_no_laws_and_lacks_nothing():
    """Test that a prepared space contributes no laws and lacks no option of lattices by default."""
    space = RingSpace().prepare()
    assert not hasattr(space, 'laws_')
    assert space._get_lacks() == frozenset()


@pytest.mark.parametrize(
    ('hook', 'arguments'),
    [
        ('_get_default_neighborhood', ()),
        ('_get_index_table', (None,)),
        ('_get_ball', (1,)),
        ('_get_neighbor_pairs', ()),
    ],
)
def test_space_without_sites_answers_no_neighbourhood_hook(hook, arguments):
    """Test that a space without sites raises a space error for every neighbourhood hook."""
    with pytest.raises(SpaceError, match='no sites'):
        getattr(EmptySpace().prepare(), hook)(*arguments)


def test_space_without_sites_has_no_parts():
    """Test that a space without sites has no sites to count."""
    with pytest.raises(SpaceError, match='no sites'):
        EmptySpace().prepare()._count_parts('sites')


def test_neighbourhood_contributes_no_laws():
    """Test that a neighbourhood checks and prepares, contributing no laws."""
    assert not hasattr(SidesNeighborhood().prepare(), 'laws_')


def test_spaces_give_their_tags():
    """Test that a space gives its space tag, and a network with hyperedges is a hypergraph."""
    ring = nx.cycle_graph(4)
    assert LatticeSpace((3,)).get_tags().system_tags.space == {'lattice'}
    assert NetworkSpace(ring).get_tags().system_tags.space == {'network'}
    assert NetworkSpace(ring, hyperedges=[[0, 1, 2]]).get_tags().system_tags.space == {'hypergraph'}
    assert CellComplexSpace(NetworkSpace(ring)).get_tags().system_tags.space == {'cell complex'}
    assert PhaseSpace(LatticeSpace(4), [('v', 2, -1.0, 1.0, False)]).get_tags().system_tags.space == {'phase space'}


def _get_people(n_members: int = 6) -> Element:
    """Return a group of people with one value `x` each, the first at 1 and the others at 0."""
    return Element('people', states={'x': [1.0] + [0.0] * (n_members - 1)}, constants={'n_members': n_members})


def _diffuse(system):
    """Return the laws of a flow of `x` between the two ends of every edge."""
    source, target = system.get_value('people.x', at='source'), system.get_value('people.x', at='target')
    return [
        DynamicLaw(target=system.get_value('people.x', at='source', order=1), rate=target - source),
        DynamicLaw(target=system.get_value('people.x', at='target', order=1), rate=source - target),
    ]


def test_get_cells_of_a_lattice_have_no_edges():
    """Test that a group on the edges of a lattice raises a `SpaceError` that asks for a network space."""
    cells = Element('links', constants={'w': 1.0}, space=LatticeSpace((3, 3)).get_cells('edges'))
    with pytest.raises(SpaceError, match='need a network space'):
        System(components=[cells]).prepare()


def test_get_cells_of_hyperedges_need_a_network_that_has_them():
    """Test that an interaction on the hyperedges of a network without them raises a `SpaceError`."""
    network = NetworkSpace(nx.cycle_graph(6))
    spread = Interaction('spread', space=network.get_cells('hyperedges'), laws=_diffuse)
    with pytest.raises(SpaceError, match='with hyperedges'):
        System(components=[_get_people(), spread], space=network).prepare()


def test_get_cells_of_edges_hold_one_member_per_edge():
    """Test that a group on the edges of a network holds one member per edge."""
    network = NetworkSpace(nx.cycle_graph(6))
    links = Element('links', states={'w': 1.0}, space=network.get_cells('edges'))
    grow = Interaction('grow', laws=lambda system: [DynamicLaw(target=system.get_value('links.w', order=1), rate=1.0)])
    run = System(components=[links, _get_people(), grow], space=network).prepare().simulate(horizon=1.0)
    assert np.asarray(run.get_values('links.w')[-1]).tolist() == pytest.approx([2.0] * 6)


def test_get_cells_of_edges_hold_one_member_per_edge_in_the_order_of_the_graph():
    """Test that a group on the 30 edges of a network holds 30 members, one per edge in the order of its edges."""
    graph = nx.gnm_random_graph(15, 30, seed=0)
    network = NetworkSpace(graph)
    nodes = Element('nodes', constants={'index': np.arange(15.0)}, space=network)
    links = Element('links', states={'w': np.zeros(30)}, space=network.get_cells('edges'))

    def mark(system):
        ends = 100 * system.get_value('nodes.index', at='source') + system.get_value('nodes.index', at='target')
        return [DynamicLaw(target=system.get_value('links.w', at='edge', order=1), rate=ends)]

    mark_ends = Interaction('mark', space=network.get_cells('edges'), laws=mark)
    run = System(components=[nodes, links, mark_ends]).prepare().simulate(horizon=1.0)
    expected = [100 * min(edge) + max(edge) for edge in graph.edges()]
    assert np.asarray(run.get_values('links.w')[-1]).tolist() == pytest.approx(expected)


@pytest.mark.parametrize('cells', [{'kind': 'edges', 'layer': 'contacts'}, {'kind': 'contacts'}])
def test_get_cells_of_a_layer_run_the_laws_along_its_edges(cells):
    """Test that laws on the edges of a layer, named by `layer` or by the layer, run along the edges of the layer."""
    network = NetworkSpace(nx.cycle_graph(6), layers={'contacts': nx.path_graph(6)})
    flow = Interaction('flow', space=network.get_cells(**cells), laws=_diffuse)
    run = System(components=[_get_people(), flow], space=network).prepare().simulate(horizon=1.0)
    assert np.asarray(run.get_values('people.x')[-1])[-1] < 0.01


def test_get_cells_of_neighborhoods_run_the_laws_once_per_site_with_the_sites_around_it():
    """Test that laws on the neighbourhoods of a lattice read the members around each member."""
    lattice = LatticeSpace((6,))

    def smooth(system):
        around = system.get_value('people', at='members')
        mean = reduction(system.get_value('people.x', at='members'), kind='mean', over=around)
        return [DynamicLaw(target=system.get_value('people.x', at='member'), update=mean)]

    coupling = Interaction('coupling', space=lattice.get_cells('neighborhoods'), laws=smooth)
    run = System(components=[_get_people(), coupling], space=lattice).prepare().simulate(horizon=1)
    assert np.asarray(run.get_values('people.x')[-1])[1] > 0.0


def test_get_cells_of_a_partition_are_drawn_again_at_every_step():
    """Test that laws on a partition run for groups of the size it sets, drawn again at every step."""

    def share(system):
        members = system.get_value('voters', at='members')
        mean = reduction(system.get_value('voters.x', at='members'), kind='mean', over=members)
        return [DynamicLaw(target=system.get_value('voters.x', at='member'), update=mean)]

    lattice = LatticeSpace((12,))
    voters = Element('voters', states={'x': list(np.arange(12.0))}, constants={'n_members': 12})
    talk = Interaction('talk', space=lattice.get_cells('partition', size=3), laws=share)
    run = System(components=[voters, talk], space=lattice, random_state=0).prepare().simulate(horizon=2)
    first, second = (np.asarray(values) for values in run.get_values('voters.x')[1:])
    assert len(set(np.round(first, 6))) == 4
    assert first.sum() == pytest.approx(66.0)
    assert not np.allclose(second, first)


def test_neighborhood_as_space_runs_the_laws_for_pairs_within_its_radius():
    """Test that a radius neighbourhood as the space runs the laws for every pair of members closer than the radius."""
    space = ContinuousSpace(n_dim=1)
    gas = Element(
        'gas',
        states={'x': np.array([[0.0], [1.0], [4.0]]), "x'": np.zeros((3, 1))},
        constants={'n_members': 3},
        space=space,
    )

    def push(system):
        first, second = system.get_value('gas.x', at='first'), system.get_value('gas.x', at='second')
        return [
            DynamicLaw(target=system.get_value('gas.x', at='first', order=2), rate=first - second),
            DynamicLaw(target=system.get_value('gas.x', at='second', order=2), rate=second - first),
        ]

    pairs = Interaction('push', space=Neighborhood('radius', {'radius': 2.5}), laws=push)
    run = System(components=[gas, pairs], space=space).prepare().simulate(horizon=0.5)
    assert np.ravel(run.get_values('gas.x')[-1]).tolist() == pytest.approx([-0.128, 1.128, 4.0], abs=1e-2)
