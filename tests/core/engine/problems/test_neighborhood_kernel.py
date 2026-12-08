"""Test the `neighborhood_kernel` module."""

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_gap import libgap

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw, UpdateLaw
from skcomplex.core.components.laws.utils import neighbors
from skcomplex.core.components.spaces import ContinuousSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.core.engine._utils import declarations_of
from skcomplex.core.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.problems._neighborhood_kernel import NeighborhoodKernel
from skcomplex.core.enums import VariableKind
from skcomplex.core.systems import System
from skcomplex.systems.computer_science.common.automata import CayleySpace


def test_neighborhood_kernel_get_neighbor_sets():
    """Test `NeighborhoodKernel._get_neighbor_sets` on a small case."""
    indptr, others = np.array([0, 3, 4]), np.array([1, 2, 3, 0])
    indptr, sets = NeighborhoodKernel._get_neighbor_sets(indptr, others, 2)
    assert (indptr.tolist(), sets.tolist()) == ([0, 3, 3], [[1, 2], [1, 3], [2, 3]])


def test_neighborhood_kernel_get_paths_of():
    """Test `NeighborhoodKernel._get_paths_of` on a small case."""
    readers, others = np.array([0, 1, 2]), np.array([1, 2, 3])
    assert NeighborhoodKernel._get_paths_of('path-betweenness', readers, others, 5).tolist() == [
        0.0,
        2.0,
        2.0,
        0.0,
        0.0,
    ]


def test_neighborhood_kernel_get_components_of():
    """Test `NeighborhoodKernel._get_components_of` on a small case."""
    readers, others = np.array([1, 3, 4]), np.array([2, 4, 5])
    assert NeighborhoodKernel._get_components_of('component-label', readers, others, 6).tolist() == [
        0.0,
        1.0,
        1.0,
        3.0,
        3.0,
        3.0,
    ]
    assert NeighborhoodKernel._get_components_of('component-size', readers, others, 6).tolist() == [
        1.0,
        2.0,
        2.0,
        3.0,
        3.0,
        3.0,
    ]
    assert NeighborhoodKernel._get_components_of('component-giant', readers, others, 6).tolist() == [
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
    ]


def test_neighborhood_kernel_reduce_pairs():
    """Test `NeighborhoodKernel._reduce_pairs` on a small case."""
    readers, counts = np.array([0, 0, 2]), np.array([2, 0, 1])
    values = np.array([1.0, 3.0, 5.0])
    assert NeighborhoodKernel._reduce_pairs('mean', readers, np.ones(3), values, counts).tolist() == [2.0, 0.0, 5.0]
    assert NeighborhoodKernel._reduce_pairs('argmax', readers, np.array([0.5, 2.0, 1.0]), values, counts).tolist() == [
        3.0,
        0.0,
        5.0,
    ]


def test_neighborhood_kernel_get_network_rows():
    """Test `NeighborhoodKernel._get_network_rows` on a small case."""
    space = NetworkSpace(nx.path_graph(3)).prepare()
    assert [item.tolist() for item in NeighborhoodKernel._get_network_rows(space, Neighborhood('adjacency'))] == [
        [0, 1, 3, 4],
        [1, 0, 2, 1],
        [0, 0, 1, 1],
    ]


def test_neighborhood_kernel_get_lattice_rows():
    """Test `NeighborhoodKernel._get_lattice_rows` on a small case."""
    space = LatticeSpace(3, boundary='fixed').prepare()
    rows = NeighborhoodKernel._get_lattice_rows(space, Neighborhood('lattice', {'offsets': ((-1,), (1,))}))
    assert [item.tolist() for item in rows] == [[0, 1, 3, 4], [1, 0, 2, 1]]


def test_neighborhood_kernel_get_default_neighborhood():
    """Test `NeighborhoodKernel._get_default_neighborhood` on a small case."""
    lattice = LatticeSpace((4, 4)).prepare()
    assert len(NeighborhoodKernel._get_default_neighborhood(lattice)._get_offsets(2)) == 8
    cayley = CayleySpace(libgap.FreeGroup(['a', 'b']), ball=1).prepare()
    assert NeighborhoodKernel._get_default_neighborhood(cayley).elements == ('a', 'a^-1', 'b', 'b^-1')


def test_neighborhood_kernel_get_cone_direction():
    """Test `NeighborhoodKernel._get_cone_direction` on the states compiled for walkers that turn in the plane."""
    space = ContinuousSpace(n_dim=2)
    walkers = Element('walkers', values={'x': np.zeros((2, 2)), 'theta': [0.0, 1.0]}, n_members=2, space=space)
    turn = Interaction('turn', roles={'target': 'walkers'}, laws=lambda s: [RateLaw(s.target.theta, 1.0)])
    system = System(elements=[walkers], interactions=[turn], space=space)
    (node,) = [node for node in PassCompiler().prepare(system).compilation_.nodes if node.path == 'walkers']
    states = declarations_of(node.component_type, VariableKind.STATE)
    assert (
        NeighborhoodKernel._get_cone_direction(
            Neighborhood('radius', {'radius': 1.0, 'angle': 1.0, 'direction': 'theta'}),
            states,
            2,
        )
        == 'theta'
    )


def test_neighborhood_kernel_get_spaces_of():
    """Test `NeighborhoodKernel._get_spaces_of` on a small case."""
    assert (
        str(NeighborhoodKernel._get_spaces_of(Neighborhood('radius', {'radius': 1.0})))
        == "(<class 'skcomplex.core.components.spaces._continuous.ContinuousSpace'>, "
        "<class 'skcomplex.core.components.spaces._lattice.LatticeSpace'>)"
    )


@pytest.mark.parametrize('backend', [NumpyBackend(), NumbaBackend()])
@pytest.mark.parametrize(
    ('boundary', 'counts', 'shifts'),
    [('open', [1.0, 1.0, 0.0], [1.0, -1.0, 0.0]), ('periodic', [2.0, 1.0, 1.0], [0.0, -1.0, 1.0])],
)
def test_radius_reductions_read_the_values_on_the_axes_as_positions(backend, boundary, counts, shifts):
    """Test that reductions over a radius find the neighbours of walkers placed by their values `x` and `y`."""
    space = ContinuousSpace(extent=[10.0, 10.0], boundary=boundary)
    walkers = Element(
        'walkers',
        values={'x': [0.5, 1.5, 9.5], 'y': [0.5, 0.5, 0.5], 'count': 0.0, 'shift': 0.0},
        n_members=3,
        space=space,
    )
    near = Neighborhood('radius', {'radius': 1.5})
    tally = Interaction(
        'tally',
        roles={'target': 'walkers'},
        laws=lambda s: [
            UpdateLaw(s.target.count, neighbors(1, neighborhood=near)),
            UpdateLaw(s.target.shift, neighbors(s.target.other.x - s.target.x, neighborhood=near)),
        ],
    )
    system = System(elements=[walkers], interactions=[tally], space=space, backend=backend, random_state=0)
    trajectory = system.prepare().simulate(horizon=1)
    assert trajectory.get_values('walkers.count')[-1].tolist() == counts
    assert trajectory.get_values('walkers.shift')[-1] == pytest.approx(shifts)


def test_neighborhood_kernel_get_cone_direction_reads_a_parameter():
    """Test that a cone takes its direction from a parameter, such as a heading that no law changes."""
    cone = Neighborhood('radius', {'radius': 1.0, 'angle': 1.0, 'direction': 'heading'})
    assert NeighborhoodKernel._get_cone_direction(cone, {}, 2, ('heading',)) == 'heading'
