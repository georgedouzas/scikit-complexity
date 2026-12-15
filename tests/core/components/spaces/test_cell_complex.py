"""Test the `_cell_complex` module of `skcomplex.core.components.spaces`."""

import importlib
import itertools

import networkx as nx
import numpy as np
import pytest
import xgi

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import CellComplexSpace, LatticeSpace, NetworkSpace
from skcomplex.core.errors import SpaceError, ValidationError
from skcomplex.core.systems import System

GRID_POINTS = np.array([[0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], [0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0]])
GRID_CELLS = np.array([[0, 1, 3, 4, 0, 1, 3, 4], [1, 2, 4, 5, 3, 4, 6, 7], [4, 5, 7, 8, 4, 5, 7, 8]], dtype=np.int32)


def _is_zero(product):
    """Return whether a sparse product has no entry other than zero."""
    return product.count_nonzero() == 0


def _sizes(space):
    """Return the number of cells of every degree of a prepared complex."""
    return [space.incidences_[0].shape[1], *(matrix.shape[0] for matrix in space.incidences_)]


def _aligned(matrix, rows, columns):
    """Return a matrix with its rows and columns moved to the positions given by the matching of the cells."""
    aligned = np.zeros((len(rows), len(columns)))
    aligned[np.ix_(rows, columns)] = matrix
    return aligned


def _reference_signs(cells):
    """Return the sign of the order TopoNetX lists every cell in against its sorted order."""
    return np.array(
        [(-1.0) ** sum(a > b for a, b in itertools.combinations(tuple(cell), 2)) for cell in cells],
    )


def test_periodic_square_lattice_has_every_cell_and_vanishing_products():
    """Test the numbers of sites, links, and plaquettes of a periodic 8 by 8 lattice and its zero product."""
    space = CellComplexSpace(LatticeSpace((8, 8))).prepare()
    assert _sizes(space) == [64, 128, 64]
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])


def test_periodic_links_point_along_the_positive_axis():
    """Test that the links that wrap around a periodic lattice run from the last site to the first."""
    space = CellComplexSpace(LatticeSpace((3, 3))).prepare()
    sources, targets = space.edges_[None]
    assert (sources[6], targets[6]) == (6, 0)
    assert space.hyperedges_[0] == (0, 3, 4, 1)


def test_periodic_lattice_of_two_sites_keeps_its_parallel_links():
    """Test that a lattice with two sites along an axis keeps both links between them."""
    space = CellComplexSpace(LatticeSpace((2, 2))).prepare()
    assert _sizes(space) == [4, 8, 4]
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])
    assert space.graph.number_of_edges() == 8


@pytest.mark.parametrize('boundary', ['fixed', 'reflecting'])
def test_closed_edges_drop_the_cells_that_leave_the_box(boundary):
    """Test the numbers of cells of a 4 by 4 lattice with edges that close it, with no cell outside the box."""
    space = CellComplexSpace(LatticeSpace((4, 4), boundary=boundary)).prepare()
    assert _sizes(space) == [16, 24, 9]
    sources, targets = space.edges_[None]
    assert np.all(targets > sources)
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])


def test_three_dimensional_lattice_holds_cubes():
    """Test that a periodic 3 by 3 by 3 lattice of dimension 3 holds its cubes, with zero consecutive products."""
    space = CellComplexSpace(LatticeSpace((3, 3, 3)), dimension=3).prepare()
    assert _sizes(space) == [27, 81, 81, 27]
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])
    assert _is_zero(space.incidences_[2] @ space.incidences_[1])


def test_fixed_cubes_stay_in_the_box():
    """Test that a fixed 3 by 3 by 3 lattice holds only the cubes inside it."""
    space = CellComplexSpace(LatticeSpace((3, 3, 3), boundary='fixed'), dimension=3).prepare()
    assert _sizes(space) == [27, 54, 36, 8]
    assert _is_zero(space.incidences_[2] @ space.incidences_[1])


def test_lattice_stars_are_ratios_of_dual_to_primal_volumes():
    """Test the Hodge star of a lattice with different spacings along its axes."""
    space = CellComplexSpace(LatticeSpace((3, 3), spacing=(2.0, 0.5))).prepare()
    assert space.stars_[0][0] == 1.0
    assert (space.stars_[1][0], space.stars_[1][-1]) == (0.25, 4.0)
    assert space.stars_[2][0] == 1.0


def test_faces_of_a_network_come_from_a_minimum_cycle_basis():
    """Test that a 4-node cycle graph with a chord has 5 edges and 2 faces, each oriented by its node cycle."""
    graph = nx.cycle_graph(4)
    graph.add_edge(0, 2)
    space = CellComplexSpace(NetworkSpace(graph)).prepare()
    assert _sizes(space) == [4, 5, 2]
    assert space.hyperedges_ == ((0, 1, 2), (0, 2, 3))
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])
    sources, targets = space.edges_[None]
    edges = list(zip(sources.tolist(), targets.tolist(), strict=True))
    first = space.incidences_[1][[0], :].toarray().ravel()
    assert first[edges.index((0, 1))] == 1.0
    assert first[edges.index((1, 2))] == 1.0
    assert first[edges.index((0, 2))] == -1.0


def test_given_node_cycles_are_the_faces():
    """Test that a node cycle longer than a triangle is a face oriented by its given order."""
    space = CellComplexSpace(NetworkSpace(nx.cycle_graph(5)), faces=[(0, 4, 3, 2, 1)]).prepare()
    assert _sizes(space) == [5, 5, 1]
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])
    assert space.incidences_[1].toarray()[0].tolist().count(-1.0) == 4


def test_clique_complex_of_the_complete_graph_holds_a_tetrahedron():
    """Test the cells of the clique complex of the complete graph on four nodes up to dimension 3."""
    space = CellComplexSpace(NetworkSpace(nx.complete_graph(4)), faces='cliques', dimension=3).prepare()
    assert _sizes(space) == [4, 6, 4, 1]
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])
    assert _is_zero(space.incidences_[2] @ space.incidences_[1])


def test_simplicial_hyperedges_follow_the_boundary_matrix_of_xgi():
    """Test that a reversed triangle flips its column of the boundary matrix of XGI, with zero products."""
    graph = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)])
    network = NetworkSpace(graph, hyperedges=[(0, 1, 2), (3, 2, 1)])
    space = CellComplexSpace(network, faces='hyperedges').prepare()
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])
    sources, targets = space.edges_[None]
    edges = [frozenset(item) for item in zip(sources.tolist(), targets.tolist(), strict=True)]
    simplices = xgi.SimplicialComplex()
    simplices.add_simplices_from([[0, 1, 2], [1, 2, 3]])
    boundary, rows, columns = xgi.linalg.hodge_matrix.boundary_matrix(simplices, 2, index=True)
    expected = np.zeros((len(edges), 2))
    for row, column in itertools.product(range(boundary.shape[0]), range(boundary.shape[1])):
        members = frozenset(simplices.edges.members(columns[column]))
        place = 0 if members == frozenset({0, 1, 2}) else 1
        flip = -1.0 if place == 1 else 1.0
        expected[edges.index(frozenset(simplices.edges.members(rows[row]))), place] = flip * boundary[row, column]
    assert np.array_equal(space.incidences_[1].T.toarray(), expected)


def test_cycle_tables_agree_with_the_boundary_matrices_of_xgi():
    """Test that faces given as cycles, which the tables sum, give the incidence that XGI gives their cliques."""
    graph = nx.gnp_random_graph(9, 0.5, seed=3)
    cliques = CellComplexSpace(NetworkSpace(graph), faces='cliques').prepare()
    cycles = CellComplexSpace(NetworkSpace(graph), faces=list(cliques.hyperedges_)).prepare()
    assert (cliques.incidences_[1] != cycles.incidences_[1]).nnz == 0
    assert (cliques.incidences_[0] != cycles.incidences_[0]).nnz == 0


@pytest.mark.slow
def test_incidence_parity_with_xgi_and_toponetx():
    """Test the clique complex of a random graph on 12 nodes entry by entry against XGI and TopoNetX."""
    toponetx = pytest.importorskip('toponetx')
    graph = nx.gnp_random_graph(12, 0.6, seed=7)
    space = CellComplexSpace(NetworkSpace(graph), faces='cliques').prepare()
    sources, targets = space.edges_[None]
    edges = list(zip(sources.tolist(), targets.tolist(), strict=True))
    triangles = list(space.hyperedges_)
    numbering = [
        {frozenset(cell): number for number, cell in enumerate(cells)}
        for cells in ([(node,) for node in range(12)], edges, triangles)
    ]
    simplices = xgi.SimplicialComplex()
    simplices.add_nodes_from(range(12))
    simplices.add_simplices_from([list(item) for item in [*edges, *triangles]])
    complex_ = toponetx.SimplicialComplex([list(item) for item in [*edges, *triangles]])
    for order in (1, 2):
        ours = space.incidences_[order - 1].T.toarray()
        boundary, rows, columns = xgi.linalg.hodge_matrix.boundary_matrix(simplices, order, index=True)
        lows = [
            numbering[order - 1][frozenset([rows[row]] if order == 1 else simplices.edges.members(rows[row]))]
            for row in range(boundary.shape[0])
        ]
        highs = [
            numbering[order][frozenset(simplices.edges.members(columns[column]))] for column in range(boundary.shape[1])
        ]
        assert np.array_equal(ours, _aligned(boundary, lows, highs))
        lower, upper, matrix = complex_.incidence_matrix(order, index=True)
        lows = [numbering[order - 1][frozenset(item)] for item in lower]
        highs = [numbering[order][frozenset(item)] for item in upper]
        signs = _reference_signs(lower)[:, None] * _reference_signs(upper)
        assert np.array_equal(ours[np.ix_(lows, highs)], signs * matrix.toarray())


def test_invalid_face_names_the_face_and_the_missing_edge():
    """Test that a face over a pair the graph does not join raises an error naming both."""
    space = CellComplexSpace(NetworkSpace(nx.cycle_graph(5)), faces=[(0, 1, 3)])
    with pytest.raises(SpaceError, match=r'\(0, 1, 3\).*\(1, 3\)'):
        space.prepare()


def test_invalid_hyperedge_raises_a_space_error():
    """Test that a hyperedge over a pair the graph does not join raises an error."""
    network = NetworkSpace(nx.path_graph(3), hyperedges=[(0, 1, 2)])
    with pytest.raises(SpaceError, match=r'\(2, 0\)'):
        CellComplexSpace(network, faces='hyperedges').prepare()


def test_face_of_two_nodes_raises_a_space_error():
    """Test that a face needs at least three nodes."""
    with pytest.raises(SpaceError, match='at least 3'):
        CellComplexSpace(NetworkSpace(nx.path_graph(3)), faces=[(0, 1)]).prepare()


def test_loop_of_a_network_raises_a_space_error():
    """Test that a network with a loop has no cell complex."""
    graph = nx.path_graph(3)
    graph.add_edge(1, 1)
    with pytest.raises(SpaceError, match='loops'):
        CellComplexSpace(NetworkSpace(graph)).prepare()


@pytest.mark.parametrize(
    ('arguments', 'error'),
    [
        ({'space': 'nowhere'}, SpaceError),
        ({'space': LatticeSpace((3, 3), geometry='triangular')}, SpaceError),
        ({'space': LatticeSpace((3, 3)), 'faces': [(0, 1, 2)]}, SpaceError),
        ({'space': LatticeSpace((3, 3)), 'dimension': 1}, ValidationError),
        ({'space': NetworkSpace(nx.cycle_graph(3)), 'faces': 'simplices'}, ValidationError),
        ({}, ValidationError),
        ({'points': GRID_POINTS}, ValidationError),
        ({'space': LatticeSpace((3, 3)), 'points': GRID_POINTS, 'cells': GRID_CELLS}, ValidationError),
        ({'points': GRID_POINTS, 'cells': GRID_CELLS, 'faces': [(0, 1, 2)]}, SpaceError),
        ({'points': GRID_POINTS, 'cells': GRID_CELLS, 'boundary': 'fixed'}, ValidationError),
    ],
)
def test_check_rejects_arguments_the_complex_cannot_take(arguments, error):
    """Test that a source, faces, or a dimension the complex cannot take raise an error."""
    with pytest.raises(error):
        CellComplexSpace(**arguments).prepare()


def test_cofaces_list_the_faces_of_every_link_with_their_signs():
    """Test the padded table of the faces of the links of a 3 by 3 fixed lattice."""
    space = CellComplexSpace(LatticeSpace((3, 3), boundary='fixed')).prepare()
    table, signs = space.cofaces_[1], space.orientations_[1]
    assert table.shape == (12, 2)
    assert np.sum(table == 4) == 8
    for link, slot in itertools.product(range(12), range(2)):
        if table[link, slot] < 4:
            assert space.incidences_[1][int(table[link, slot]), link] == signs[link, slot]


def test_potential_and_field_strength_groups_hold_one_member_per_cell():
    """Test that groups on the edges and hyperedges of a periodic 16 by 16 complex hold 512 and 256 values."""
    space = CellComplexSpace(LatticeSpace((16, 16)))
    potentials = Element('potentials', values={'A': 0.0}, space=space, on='edges')
    strengths = Element('strengths', values={'F': 0.0}, space=space, on='hyperedges')
    parameters = System(elements=[potentials, strengths]).prepare()._problem.parameters
    assert (parameters.get_entry('potentials.A').size, parameters.get_entry('strengths.F').size) == (512, 256)


@pytest.mark.parametrize(
    'space',
    [
        CellComplexSpace(LatticeSpace((3, 4, 2))),
        CellComplexSpace(LatticeSpace((4, 4), boundary='fixed')),
        CellComplexSpace(NetworkSpace(nx.complete_graph(5)), faces='cliques'),
        CellComplexSpace(NetworkSpace(nx.petersen_graph())),
        pytest.param(
            CellComplexSpace(points=GRID_POINTS, cells=GRID_CELLS),
            marks=pytest.mark.extra('finite-elements'),
        ),
    ],
    ids=['periodic-3d', 'fixed-2d', 'cliques', 'cycle-basis', 'mesh'],
)
def test_boundaries_walk_every_face_and_agree_with_the_incidence(space):
    """Test that the edges around every face form a closed walk whose signed sum is the row of the face's incidence."""
    space.prepare()
    edges, signs = space.boundaries_, space.boundary_signs_
    incidence = np.zeros(space.incidences_[1].shape)
    for face, (row, turns) in enumerate(zip(edges, signs, strict=True)):
        kept = turns != 0
        np.add.at(incidence[face], row[kept], turns[kept])
        ends = space.incidences_[0][row[kept]].toarray() * turns[kept][:, None]
        assert np.array_equal(ends.sum(axis=0), np.zeros(ends.shape[1]))
        assert np.all(row[~kept] == -1)
    assert np.array_equal(incidence, space.incidences_[1].toarray())


def test_boundaries_of_a_plaquette_turn_from_the_first_axis_to_the_second():
    """Test that the first plaquette of a periodic 8 by 8 lattice goes forward along both axes and back."""
    space = CellComplexSpace(LatticeSpace((8, 8))).prepare()
    assert space.boundaries_[0].tolist() == [0, 72, 1, 64]
    assert space.boundary_signs_[0].tolist() == [1.0, 1.0, -1.0, -1.0]


@pytest.mark.extra('finite-elements')
def test_mesh_has_its_nodes_as_sites_and_the_boundary_nodes():
    """Test that a mesh of a unit square has its nodes as sites and every node but the centre on the boundary."""
    space = CellComplexSpace(points=GRID_POINTS, cells=GRID_CELLS).prepare()
    center = int(np.flatnonzero((space.positions_ == 0.5).all(axis=1))[0])
    assert (space.size_, space.n_dim_, space.shape_, space.periodic_) == (9, 2, (9,), False)
    assert sorted(space.boundary_nodes_.tolist()) == [node for node in range(9) if node != center]
    assert np.array_equal(space.cells_, GRID_CELLS)


@pytest.mark.extra('finite-elements')
def test_mesh_has_its_sides_as_edges_and_its_triangles_as_faces():
    """Test that the edges of a mesh are the sides of its triangles and its faces the triangles in node order."""
    space = CellComplexSpace(points=GRID_POINTS, cells=GRID_CELLS).prepare()
    sides = {tuple(sorted(pair)) for cell in GRID_CELLS.T.tolist() for pair in itertools.combinations(cell, 2)}
    assert {tuple(sorted(edge)) for edge in space.graph.edges} == sides
    assert sorted(space.hyperedges_) == sorted(tuple(sorted(cell)) for cell in GRID_CELLS.T.tolist())
    assert _sizes(space) == [9, 16, 8]
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])


@pytest.mark.extra('finite-elements')
def test_mesh_neighbours_share_a_cell():
    """Test that the neighbours of a node are the other nodes of the cells that hold it."""
    space = CellComplexSpace(points=GRID_POINTS, cells=GRID_CELLS).prepare()
    center = int(np.flatnonzero((space.positions_ == 0.5).all(axis=1))[0])
    shared = {int(node) for cell in GRID_CELLS.T if center in cell for node in cell} - {center}
    assert set(space._get_neighbors(center).tolist()) == shared


@pytest.mark.extra('finite-elements')
def test_tetrahedral_mesh_of_dimension_three_has_vanishing_products():
    """Test that a mesh of tetrahedra in 3D has cells up to degree 3 whose boundaries have no boundary."""
    block = importlib.import_module('skfem').MeshTet.init_tensor(*[np.linspace(0, 1, 3)] * 3)
    space = CellComplexSpace(points=block.p, cells=block.t, dimension=3).prepare()
    assert space.n_dim_ == 3
    assert _sizes(space)[0] == block.p.shape[1]
    assert _sizes(space)[-1] == block.t.shape[1]
    assert _is_zero(space.incidences_[1] @ space.incidences_[0])
    assert _is_zero(space.incidences_[2] @ space.incidences_[1])


def test_mesh_needs_the_extra_fields_and_a_lattice_none():
    """Test that the tags of a mesh name the extra `finite-elements` and those of a lattice name no extra."""
    assert CellComplexSpace(points=GRID_POINTS, cells=GRID_CELLS).get_tags().extras == frozenset({'finite-elements'})
    assert CellComplexSpace(LatticeSpace((3, 3))).get_tags().extras == frozenset()


@pytest.mark.parametrize(
    ('points', 'cells', 'message'),
    [
        (np.linspace(0, 1, 5), GRID_CELLS, r'points of the cell complex .*two or three rows'),
        (GRID_POINTS.T, GRID_CELLS, r'points of the cell complex .*two or three rows'),
        (GRID_POINTS, np.zeros((3, 0), dtype=int), r'cells of the cell complex .*nonempty'),
        (GRID_POINTS, GRID_CELLS[:, 0], r'cells of the cell complex .*two-dimensional'),
        (GRID_POINTS, GRID_CELLS.T, r'cells of the cell complex .*3 rows'),
        (GRID_POINTS, GRID_CELLS + 100, r'cells of the cell complex .*index 108.*9 points'),
        (GRID_POINTS, GRID_CELLS.astype(float), r'cells of the cell complex .*integers'),
    ],
)
def test_mesh_checks_its_points_and_cells(points, cells, message):
    """Test that points or cells of the wrong shape, kind, or range raise an error that names the argument."""
    with pytest.raises(ValidationError, match=message):
        CellComplexSpace(points=points, cells=cells).prepare()
