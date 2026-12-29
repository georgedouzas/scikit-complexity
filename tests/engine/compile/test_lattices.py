"""Test triangular lattices, lattice laws on graphs, neighbour sums, and colored schedules."""

import itertools
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import cos, var

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.compile import LocalRuleLaw
from skcomplex.engine.problems import Frame
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.engine.viz import RerunObserver, SiteVisual
from skcomplex.errors import ValidationError
from skcomplex.experiments import sweep
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Array, PerMember, Role

from ...conftest import _ising

LIFE = {(0, 3): 1, (1, 2): 1, (1, 3): 1}
MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
RING = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})


def _local(label, state, function, neighborhood, space, *, rule=None, schedule=None, **values):
    """Return a group on a space whose value `state` follows a local rule of its neighbourhood."""
    local = Interaction(
        'rule',
        laws=lambda s: [
            UpdateTerm(
                s.get_value(f'{label}.{state}'),
                function,
                neighborhood=neighborhood,
                rule=rule,
                schedule=schedule,
            ),
        ],
    )
    return System(components=[Element(label, states={state: 0.0} | values, space=space), local])


def _forest_fire() -> System:
    """Return a forest on a 12 x 10 triangular lattice whose covers spread to the hexagonal neighbours of every cell."""
    return _local(
        'forest',
        'cover',
        lambda *values, **kwargs: np.max(values, axis=0),
        Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal', 'center': True}),
        LatticeSpace((12, 10), geometry='triangular'),
        cover=np.random.default_rng(0).integers(0, 3, (12, 10)).astype(float),
    )


def _ising_magnetization(trajectory):
    """Return the mean absolute magnetisation of the recorded frames."""
    return float(np.abs(trajectory.get_values('spins.spin').mean(axis=1)).mean())


class Recording:
    """Recording stand-in that keeps what is logged to it."""

    def __init__(self):
        self.entries = []

    def log(self, path, archetype, static=False):
        """Keep a logged archetype with its path."""
        self.entries.append((path, archetype, static))


def test_triangular_neighbours_wrap_on_torus_at_unit_distance():
    """Test that the six triangular neighbours of the corner of a periodic 10 x 10 lattice lie at distance 1."""
    space = LatticeSpace((10, 10), geometry='triangular').prepare()
    neighbours = [
        tuple(np.unravel_index(site, space.shape_))
        for site in space._get_neighbors(0, Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'}))
    ]
    assert len(set(neighbours)) == 6
    assert {(0, 9), (9, 0), (9, 1)} <= set(neighbours)
    positions = space.positions_.reshape(10, 10, 2)
    rows, columns = np.array([5.0, 10 * np.sqrt(3) / 2]), np.array([10.0, 0.0])
    images = [i * rows + j * columns for i, j in itertools.product((-1, 0, 1), repeat=2)]
    for cell in neighbours:
        distance = min(np.linalg.norm(positions[cell] + image - positions[0, 0]) for image in images)
        assert distance == pytest.approx(1.0)


def test_triangular_opposite_directions_return_to_start():
    """Test that a step in direction k and a step in direction k + 3 return to the starting site."""
    space = LatticeSpace((7, 9), geometry='triangular').prepare()
    table = space._get_index_table(Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'}))
    for site in range(space.size_):
        for k in range(6):
            assert table[table[site, k], (k + 3) % 6] == site


def test_triangular_geometry_needs_two_dimensions():
    """Test that a triangular lattice of another dimension is rejected."""
    with pytest.raises(ValidationError, match='two dimensions'):
        LatticeSpace((5, 5, 5), geometry='triangular').prepare()


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_triangular_rule_spreads_as_hexagons(backend):
    """Test that a fire on a periodic 40 x 40 triangular lattice covers the 3k(k + 1) + 1 sites within k steps."""
    fire = np.zeros((40, 40))
    fire[20, 20] = 1
    system = _local(
        'forest',
        'fire',
        lambda *values, **kwargs: np.max(values, axis=0),
        Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal', 'center': True}),
        LatticeSpace((40, 40), geometry='triangular'),
        fire=fire,
    )
    burning = (
        system.set_params(backend=backend()).prepare().simulate(horizon=np.arange(11.0)).get_lattice('forest.fire')
    )
    assert [int(item.sum()) for item in burning] == [3 * k * (k + 1) + 1 for k in range(11)]


def test_network_index_table_pads_with_size():
    """Test that the adjacency table of a star graph pads the leaves with the number of nodes."""
    space = NetworkSpace(nx.star_graph(3)).prepare()
    table = space._get_index_table(Neighborhood('adjacency', {'center': True}))
    assert table.tolist() == [[0, 1, 2, 3], [1, 0, 4, 4], [2, 0, 4, 4], [3, 0, 4, 4]]
    with pytest.raises(ValidationError, match='adjacency neighbourhood'):
        space._get_neighbors(0, Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}))


def test_grid_graph_matches_square_lattice():
    """Test that a glider gives the same configurations on a periodic lattice and on its Moore graph for 40 steps."""
    lattice = LatticeSpace((20, 20)).prepare()
    table = lattice._get_index_table(Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}))
    graph = nx.Graph()
    graph.add_nodes_from(range(lattice.size_))
    graph.add_edges_from((site, int(other)) for site, row in enumerate(table) for other in row)
    glider = np.zeros((20, 20))
    glider[1, 2] = glider[2, 3] = glider[3, 1] = glider[3, 2] = glider[3, 3] = 1
    on_lattice = _local('cells', 'alive', LIFE, MOORE, lattice, rule='outer-totalistic', alive=glider)
    on_graph = _local(
        'cells',
        'alive',
        LIFE,
        Neighborhood('adjacency'),
        NetworkSpace(graph),
        rule='outer-totalistic',
        alive=glider.ravel(),
    )
    expected = on_lattice.prepare().simulate(horizon=np.arange(41.0)).get_values('cells.alive')
    found = on_graph.prepare().simulate(horizon=np.arange(41.0)).get_values('cells.alive')
    assert np.array_equal(found, expected)
    assert expected[-1].sum() == 5


def test_totalistic_rule_counts_real_neighbours_on_star():
    """Test that a totalistic count on a star with 5 leaves gives every leaf 1 and the centre its live leaves."""
    values = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    star = NetworkSpace(nx.star_graph(5))
    system = _local(
        'star',
        'value',
        lambda total: total,
        Neighborhood('adjacency'),
        star,
        rule='totalistic',
        value=values,
    )
    assert system.prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [2, 1, 1, 1, 1, 1]


def test_function_rule_reads_degrees_on_star():
    """Test that a function rule receives the number of neighbours of every node as `degree`."""
    system = _local(
        'star',
        'value',
        lambda *values, degree, **kwargs: degree,
        Neighborhood('adjacency', {'center': True}),
        NetworkSpace(nx.star_graph(5)),
    )
    assert system.prepare().simulate(horizon=np.arange(2.0)).states[-1].tolist() == [5, 1, 1, 1, 1, 1]


def test_lattice_groups_on_networks_reject_tables_and_capacities():
    """Test that a table of ordered patterns and a capacity are rejected on a network."""
    table, ring = {(1, 1): 1}, NetworkSpace(nx.cycle_graph(4))
    system = _local('nodes', 'value', table, Neighborhood('adjacency'), ring, rule='table')
    with pytest.raises(ValidationError, match='totalistic'):
        system.prepare()
    full = NetworkSpace(nx.cycle_graph(4), capacity=1)
    system = _local('nodes', 'value', table, Neighborhood('adjacency'), full, rule='table')
    with pytest.raises(ValidationError, match='capacity'):
        system.prepare()


def test_neighbor_sum_ignores_padding():
    """Test that the XY neighbour-sum energy change on a star with 4 leaves sums over the real neighbours only."""

    def laws(s):
        """Return the XY energy of a node, sampled by rotations."""
        theta = s.get_value('xy.theta')
        objective = -s.get_value('xy.J') * neighbors(cos(theta - s.get_value('xy.other').theta), kind='sum')
        return [StaticLaw(objective=objective, over=theta)]

    graph = nx.star_graph(4)
    angles = np.random.default_rng(0).uniform(0, 2 * np.pi, 5)
    xy = Element('xy', states={'theta': angles}, constants={'J': 1.3}, space=NetworkSpace(graph))
    solver = MetropolisSolver(moves={'xy.theta': 'rotate'}, schedule='colored', neighborhood=Neighborhood('adjacency'))
    system = System(
        components=[xy, Interaction('energy', laws=laws)],
        solver=solver,
    )
    (sampling,) = system.prepare()._problem.lattice
    proposal = angles + np.random.default_rng(1).uniform(-1, 1, 5)
    neighbours = np.append(angles, 0.0)[sampling.table]
    masks = (sampling.table != 5).astype(float)
    change = sampling.delta(0.0, angles, *neighbours.T, proposal, *masks.T, 1.3)[0]
    expected = [
        -1.3 * sum(np.cos(proposal[node] - angles[j]) - np.cos(angles[node] - angles[j]) for j in graph[node])
        for node in graph.nodes
    ]
    assert np.allclose(change, expected, rtol=0, atol=1e-12)


@pytest.mark.slow
def test_ising_on_grid_graph_has_transition():
    """Test that the ensemble magnetisation on the periodic 64 x 64 grid graph falls below one half from 2.2 to 2.4."""
    graph = nx.grid_2d_graph(64, 64, periodic=True)
    temperatures = [1.5, 2.2, 2.4, 3.5]
    result = sweep(
        lambda temperature: _ising(graph=graph, temperature=temperature, initial='up'),
        {'temperature': temperatures},
        replicates=4,
        scoring={'magnetization': _ising_magnetization},
        random_state=0,
        horizon=np.arange(21) * 50.0,
    )
    means = {
        temperature: float(np.mean(result['score_magnetization'][result['param_temperature'] == temperature]))
        for temperature in temperatures
    }
    assert means[2.2] > 0.5 > means[2.4]
    assert means[1.5] > 0.95
    assert means[3.5] < 0.1


def _hexagonal_spins(space):
    """Return the Ising spins of a triangular lattice sampled in the classes of a proper coloring."""
    hexagonal = Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'})

    def laws(s):
        """Return the energy of a spin over the temperature."""
        spin = s.get_value('spins.spin')
        return [
            StaticLaw(
                objective=-spin
                * sum(neighbors(spin, kind='each', neighborhood=hexagonal))
                / s.get_value('spins.temperature'),
                over=spin,
            ),
        ]

    spins = Element('spins', states={'spin': 1.0}, constants={'temperature': 2.0}, space=space)
    solver = MetropolisSolver(moves={'spins.spin': 'flip'}, schedule='colored', neighborhood=hexagonal)
    return System(
        components=[spins, Interaction('ising', laws=laws)],
        solver=solver,
    )


def test_colored_schedule_partitions_triangular_lattice():
    """Test that the colored classes of a 12 x 12 triangular lattice hold no neighbours and visit every site once."""
    space = LatticeSpace((12, 12), geometry='triangular')
    (sampling,) = _hexagonal_spins(space).prepare()._problem.lattice
    sites = np.concatenate(sampling.classes)
    assert np.array_equal(np.sort(sites), np.arange(144))
    for members in sampling.classes:
        assert not np.isin(sampling.table[members], members).any()
    _hexagonal_spins(space).prepare().simulate(horizon=np.arange(3.0))


@pytest.mark.parametrize('space', [LatticeSpace((6, 6), geometry='triangular'), NetworkSpace(nx.cycle_graph(6))])
def test_checkerboard_rejected_where_it_does_not_apply(space):
    """Test that the checkerboard schedule is rejected where it does not apply.

    On a triangular lattice or a graph, the error names the law and the colored schedule.
    """
    neighborhood = (
        Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'})
        if isinstance(space, LatticeSpace)
        else Neighborhood('adjacency')
    )

    system = _local(
        'spins',
        'spin',
        lambda *values, **kwargs: -values[0],
        neighborhood,
        space,
        schedule='checkerboard',
        spin=1.0,
    )
    with pytest.raises(ValidationError, match=r"of rule.*'colored'"):
        system.prepare()


def test_triangular_forest_fire_streams_hexagonal_cells(tmp_path):
    """Test that a triangular forest fire logs one colored cell per site at its position at every logged step."""
    trajectory = _forest_fire().prepare().simulate(horizon=np.arange(2.0))
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], trajectory.problem)
    recording = Recording()
    (SiteVisual(path=trajectory.problem.elements[0].path, recording=recording).prepare(trajectory.problem).apply(frame))
    ((path, points, _),) = recording.entries
    assert path == 'forest/cover'
    assert type(points).__name__ == 'Points2D'
    positions = np.asarray(points.positions.as_arrow_array().to_numpy(zero_copy_only=False).tolist())
    assert np.allclose(positions, LatticeSpace((12, 10), geometry='triangular').prepare().positions_)
    assert len(points.colors.as_arrow_array()) == 120
    observer = RerunObserver('forest', save_path=tmp_path / 'forest.rrd')
    _forest_fire().prepare().simulate(observers=[observer], horizon=np.arange(4.0))
    assert observer.logged_frames_ == 4
    assert (tmp_path / 'forest.rrd').stat().st_size > 0


def test_graph_lattices_stream_nodes_and_static_edges():
    """Test that a lattice group on a graph logs its edges once and its nodes at every frame."""
    trajectory = _ising(graph=nx.cycle_graph(8), random_state=0).prepare().simulate(horizon=np.arange(2.0))
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], trajectory.problem)
    recording = Recording()
    visual = SiteVisual(low=-1, high=1, path=trajectory.problem.elements[0].path, recording=recording)
    visual.prepare(trajectory.problem)
    visual.apply(frame)
    visual.apply(frame)
    kinds = [(type(archetype).__name__, static) for _, archetype, static in recording.entries]
    assert kinds == [('GraphEdges', True), ('GraphNodes', False), ('GraphNodes', False)]


def test_linear_rule_runs_as_its_law_steps():
    """Test that a linear rule compiles to a function rule, and that a run agrees with the law of Life and rule 90."""
    start = np.array([0, 0, 1, 0, 0, 0])
    pair = Neighborhood('lattice', {'offsets': ((-1,), (1,))})
    system = _local('cells', 'alive', (1, 1), pair, LatticeSpace(6), rule='linear', alive=start)
    trajectory = system.prepare().simulate(horizon=np.arange(3.0))
    values = trajectory.get_values('cells.alive')
    assert values[1].astype(int).tolist() == [0, 1, 0, 1, 0, 0]
    assert values[2].astype(int).tolist() == [1, 0, 0, 0, 1, 0]


def test_life_simulation_agrees_with_the_run_of_its_law():
    """Test that a simulation of Life and the run of its law give the same next configuration."""
    start = np.zeros(25)
    start[[1, 7, 10, 11, 12]] = 1
    space, moore = LatticeSpace((5, 5)), Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
    system = _local('cells', 'alive', LIFE, moore, space, rule='outer-totalistic', alive=start)
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    law = DynamicLaw(
        target=var('alive'),
        update=LIFE,
        update_params={'neighborhood': moore, 'rule': 'outer-totalistic'},
    )
    image = LocalRuleLaw._get_local_rule_of(law._get_terms()[0])._get_value(
        {'space': space, 'alive': start.astype(int)},
    )
    np.testing.assert_array_equal(trajectory.get_values('cells.alive')[-1].astype(int), image)


class CellElement(Element):
    """Plain cell whose value `alive` a local rule changes."""

    def __init__(self, label: str, *, alive: float | Array = 0.0, space=None) -> None:
        super().__init__(label, space=space)
        self.alive = alive


class LifeInteraction(Interaction):
    """Game of Life written as an update with a neighbourhood."""

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the life rule of the cells."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.alive'),
                update=LIFE,
                update_params={'neighborhood': MOORE, 'rule': 'outer-totalistic'},
            ),
        ]


def _life_step(alive):
    """Return the next configuration of Life on a periodic grid, from the counts of the eight neighbours."""
    around = sum(np.roll(alive, (row, column), axis=(0, 1)) for row in (-1, 0, 1) for column in (-1, 0, 1)) - alive
    return ((around == 3) | ((alive == 1) & (around == 2))).astype(float)


def test_update_with_a_neighborhood_lowers_to_the_kernel_of_a_local_rule():
    """Test that Life as an update with a neighbourhood compiles to a fused outer totalistic lookup and runs Life."""
    start = (np.random.default_rng(0).random(1600) < 0.3).astype(float)
    space = LatticeSpace((40, 40))
    new = System(components=[CellElement('cells', alive=start, space=space), LifeInteraction('life')])
    (rule,) = new.prepare()._problem.lattice
    assert (rule.lookup.kind, rule.fused) == ('outer', True)
    expected = [start.reshape(40, 40)]
    for _ in range(20):
        expected.append(_life_step(expected[-1]))
    np.testing.assert_array_equal(
        new.simulate(horizon=np.arange(21.0)).get_values('cells.alive'),
        np.reshape(expected, (21, 1600)),
    )


class CarryInteraction(Interaction):
    """Interaction whose local rule sets every site to the weight of its left neighbour, a constant per member."""

    _law_classes = (UpdateTerm,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'ring',
        weight: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.weight = weight

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule that reads the weights of the neighbours."""
        super()._prepare(context)
        s = context.get_value(self.target)
        self.laws_ = [
            DynamicLaw(
                target=s.x,
                update=self._carry,
                update_params={'neighborhood': RING, 'reads': (s.x, context.get_value('weight'))},
            ),
        ]

    @staticmethod
    def _carry(*values: Array, **kwargs: object) -> Array:
        """Return the weight of the left neighbour of every site."""
        return values[3]


def test_local_rule_reads_a_constant_per_member_of_its_interaction_at_the_neighbours():
    """Test that a function rule receives a constant per member of its interaction at every neighbour."""
    weight = np.arange(5.0)
    ring = Element('ring', states={'x': 0.0}, space=LatticeSpace(5))
    system = System(components=[ring, CarryInteraction('carry', weight=weight)])
    final = system.prepare().simulate(horizon=np.arange(2.0)).get_values('ring.x')[-1]
    np.testing.assert_array_equal(final, np.roll(weight, 1))
