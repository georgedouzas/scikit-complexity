"""Test the `_interaction` module of `skcomplex.components.interactions`."""

from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.linalg import expm
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.laws.utils import neighbors, reduction
from skcomplex.components.spaces import BaseSpace, CellSpace, ContinuousSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import SDESolver
from skcomplex.errors import LabelError, RoleError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import PerMember, Role, WienerProcess

from ...conftest import HoldingElement, _correlated, _horizon


class StockElement(Element):
    """Stock with one nonnegative value, or one per member of a group or site of a space."""

    def __init__(
        self,
        label: str,
        *,
        n: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.n = n


class GrowthInteraction(Interaction):
    """Exponential growth of the state of its target."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of growth."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.target}.n'), rate=s.get_value('r') * s.get_value(f'{self.target}.n')),
        ]


class PredationInteraction(Interaction):
    """Lotka-Volterra predation of prey by a predator."""

    def __init__(
        self,
        label: str,
        *,
        predator: Role,
        prey: Role,
        a: float = 1.0,
        b: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.predator = predator
        self.prey = prey
        self.a = a
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the loss of prey and the gain of the predator."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.prey}.n'),
                rate=-s.get_value('a') * s.get_value(f'{self.predator}.n') * s.get_value(f'{self.prey}.n'),
            ),
            DynamicLaw(
                target=s.get_value(f'{self.predator}.n'),
                rate=s.get_value('b') * s.get_value(f'{self.predator}.n') * s.get_value(f'{self.prey}.n'),
            ),
        ]


class InflowInteraction(Interaction):
    """Inflow into a sink at the value of a source."""

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        sink: Role,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.sink = sink

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the inflow into the sink."""
        super()._prepare(context)
        s = context
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.sink}.n'), rate=s.get_value(f'{self.source}.n'))]


class ShockInteraction(Interaction):
    """Unit noise on one element from the first process of a set of Wiener processes."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        noise: WienerProcess,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the target."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.n'),
                noise=1.0,
                noise_params={'process': s.get_value('noise').dW},
            ),
        ]


class WeightedInteraction(Interaction):
    """Drift of every node by the sum of its neighbours weighted by the states of the edges that join them."""

    def __init__(
        self,
        label: str,
        *,
        nodes: Role,
        links: Role,
    ) -> None:
        super().__init__(label)
        self.nodes = nodes
        self.links = links

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the weighted sum of the neighbours."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.nodes}.n'),
                rate=neighbors(s.get_value(f'{self.nodes}.other').n, weights=s.get_value(f'{self.links}.n')),
            ),
        ]


def _shocked(first, second):
    """Return two holdings, each shocked by an interaction that binds its own Wiener processes."""
    return System(
        components=[
            HoldingElement('a'),
            HoldingElement('b'),
            ShockInteraction('first', target='a', noise=first),
            ShockInteraction('second', target='b', noise=second),
        ],
    )


def test_interaction_has_no_laws_by_default():
    """Test that an interaction without laws of its own sets none when it is prepared on a namespace."""
    assert Interaction('empty')._prepare_in(SimpleNamespace()).laws_ == []


def test_interaction_requires_its_roles():
    """Test that an interaction without a required role cannot be made."""
    with pytest.raises(TypeError, match='predator'):
        PredationInteraction('hunt', prey='rabbits')


def test_interaction_clones_and_pickles_with_its_values():
    """Test that an interaction clones and pickles with its roles and constants."""
    growth = GrowthInteraction('g', target='a', r=0.7)
    assert clone(growth).get_params() == {'label': 'g', 'r': 0.7, 'target': 'a'}
    data = ForkingPickler.dumps(System(components=[StockElement('a', n=3.0), growth]))
    restored = ForkingPickler.loads(data)
    assert restored._get_elements()[0].n == 3.0
    assert restored._get_interactions()[0].r == 0.7


def test_role_binds_to_group_and_applies_to_every_member():
    """Test that an interaction bound to a group applies its law to every member."""
    system = System(
        components=[
            StockElement('herds', n=[1.0, 2.0, 3.0], n_members=3),
            GrowthInteraction('growth', target='herds', r=2.0),
        ],
    )
    problem = system.prepare()._problem
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    assert drift.tolist() == [2.0, 4.0, 6.0]


def test_group_of_members_grows_like_one_member():
    """Test that a group of 100 members grows every member at the rate of the interaction bound to it."""
    system = System(
        components=[
            StockElement('herd', n=np.linspace(1, 2, 100), n_members=100),
            GrowthInteraction('g', target='herd'),
        ],
    )
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_values('herd.n').shape == (2, 100)
    assert np.allclose(trajectory.get_values('herd.n')[-1], np.linspace(1, 2, 100) * np.exp(0.5), rtol=1e-3)


def test_single_element_bound_with_group_receives_sum():
    """Test that a single element bound next to a group receives the sum over the members."""
    system = System(
        components=[
            StockElement('rabbits', n=[1.0, 2.0, 3.0], n_members=3),
            StockElement('fox', n=2.0),
            PredationInteraction('hunt', predator='fox', prey='rabbits'),
        ],
    )
    problem = system.prepare()._problem
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    assert drift.tolist() == [-2.0, -4.0, -6.0, 12.0]
    assert problem.has_group_sums


@pytest.mark.parametrize('backend', [NumpyBackend(), NumbaBackend()], ids=['numpy', 'numba'])
def test_interaction_reads_two_groups_member_by_member(backend):
    """Test that an interaction bound to two groups of equal size reads row `i` of both together."""
    system = System(
        components=[
            StockElement('source', n=np.arange(5.0), n_members=5),
            StockElement('sink', n_members=5),
            InflowInteraction('flow', source='source', sink='sink'),
        ],
    )
    problem = system.set_params(backend=backend).prepare()._problem
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    assert problem.states.read(drift, 'sink.n').tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_interaction_reading_groups_of_different_sizes_raises_error():
    """Test that an interaction reading groups of different sizes member by member names both groups and sizes."""
    system = System(
        components=[
            StockElement('source', n_members=5),
            StockElement('sink', n_members=7),
            InflowInteraction('flow', source='source', sink='sink'),
        ],
    )
    with pytest.raises(RoleError, match=r'sink of 7 members, source of 5 members'):
        system.prepare()


@pytest.mark.slow
def test_correlated_noise():
    """Test that two noise laws drawing the processes of a set bound to a role have the increments `h C`."""
    covariance = [[1.0, 0.6], [0.6, 2.0]]
    system = _correlated(covariance).set_params(solver=SDESolver(dt=0.5)).prepare()
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=_horizon(5000, 0.5))
    increments = np.diff(np.stack([trajectory.get_values('a.n'), trajectory.get_values('b.n')]), axis=1)
    np.testing.assert_allclose(np.cov(increments), 0.5 * np.asarray(covariance), atol=0.05)


def test_interactions_share_processes_of_one_label():
    """Test that two interactions that bind processes of one label draw the same increments."""
    market = ('market', 1, None)
    trajectory = _shocked(market, ('market', 1, None)).set_params(random_state=0).prepare().simulate(horizon=1)
    np.testing.assert_array_equal(trajectory.get_values('a.n'), trajectory.get_values('b.n'))
    assert _shocked(market, market).prepare()._problem.n_processes == 1


def test_processes_of_one_label_must_agree():
    """Test that two different sets of processes with one label are rejected."""
    with pytest.raises(LabelError, match='two different Wiener processes'):
        _shocked(('market', 1, None), ('market', 2, None)).prepare()
    with pytest.raises(LabelError, match='label of another child'):
        _shocked(('a', 1, None), ('a', 1, None)).prepare()


@pytest.mark.parametrize(
    ('noise', 'match'),
    [
        ('market', "binds its role of Wiener processes 'noise' to 'market'"),
        (('market', 1), "binds its role of Wiener processes 'noise'"),
        ((1, 1, None), 'with the label 1, which is no string'),
        (('market', 0, None), 'with the dimension 0'),
    ],
)
def test_noise_argument_rejects_what_is_no_tuple_of_processes(noise, match):
    """Test that a path, a tuple of two items, a label that is no string, or no processes are rejected."""
    with pytest.raises(RoleError, match=match):
        _shocked(noise, noise).prepare()


@pytest.mark.parametrize('backend', [NumpyBackend(), NumbaBackend()], ids=['numpy', 'numba'])
def test_edge_states_weigh_neighbourhood_reductions(backend):
    """Test that a reduction over a network weighs every neighbour with the state of the edge that joins them."""
    space = NetworkSpace(nx.path_graph(4))
    system = System(
        components=[
            StockElement('nodes', n=[1.0, 2.0, 3.0, 4.0], space=space),
            StockElement('links', n=[10.0, 100.0, 1000.0], space=space.get_cells('edges')),
            WeightedInteraction('weighted', nodes='nodes', links='links'),
        ],
    )
    problem = system.set_params(backend=backend).prepare()._problem
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    expected = [10.0 * 2, 10.0 * 1 + 100.0 * 3, 100.0 * 2 + 1000.0 * 4, 1000.0 * 3]
    assert np.allclose(problem.states.read(drift, 'nodes.n'), expected, atol=1e-9)


class _ExchangeInteraction(Interaction):
    """Exchange of a value between the two ends of every edge."""

    def __init__(
        self,
        label: str,
        *,
        group: str = 'nodes',
        space: CellSpace | None = None,
        k: float = 1.0,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.k = k

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flow from the source to the target of an edge."""
        super()._prepare(context)
        flow = context.get_value(self.group, at='k') * (
            context.get_value(f'{self.group}.x', at='source') - context.get_value(f'{self.group}.x', at='target')
        )
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.group}.x', at='target').diff(context.get_value('time')),
                rate=flow,
            ),
            DynamicLaw(
                target=context.get_value(f'{self.group}.x', at='source').diff(context.get_value('time')),
                rate=-flow,
            ),
        ]


class _RewiringInteraction(Interaction):
    """Rewiring that moves an edge away from two voters who disagree."""

    def __init__(
        self,
        label: str,
        *,
        group: str = 'voters',
        space: CellSpace | None = None,
        p: float = 1.0,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.p = p

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rewiring of an edge with the probability that its ends disagree."""
        super()._prepare(context)
        disagreement = (
            context.get_value(f'{self.group}.opinion', at='source')
            - context.get_value(f'{self.group}.opinion', at='target')
        ) ** 2
        self.laws_ = [UpdateTerm(None, context.get_value('p') * disagreement, request='rewire')]


def test_interaction_along_edges_runs_once_per_edge():
    """Test that an exchange along the edges of a path of four nodes follows the exact consensus `exp(-L t) x`."""
    graph = nx.path_graph(4)
    start = np.array([1.0, 0.0, 0.0, 0.0])
    nodes = Element('nodes', states={'x': start}, space=NetworkSpace(graph))
    system = System(components=[nodes, _ExchangeInteraction('exchange')]).prepare()
    last = system.simulate(horizon=_horizon(0.5, 0.01)).get_values('nodes.x')[-1]
    assert last == pytest.approx(expm(-nx.laplacian_matrix(graph).toarray() * 0.5) @ start, abs=1e-6)


def test_an_interaction_without_a_class_runs_along_edges():
    """Test that an exchange written without a class, with `among` and `along`, matches the exact consensus."""
    graph = nx.path_graph(4)
    start = np.array([1.0, 0.0, 0.0, 0.0])
    nodes = Element('nodes', states={'x': start}, space=NetworkSpace(graph))
    exchange = Interaction(
        'exchange',
        space=CellSpace(kind='edges'),
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('nodes.x', at='target'),
                rate=s.get_value('nodes.x', at='source') - s.get_value('nodes.x', at='target'),
            ),
            DynamicLaw(
                target=s.get_value('nodes.x', at='source'),
                rate=s.get_value('nodes.x', at='target') - s.get_value('nodes.x', at='source'),
            ),
        ],
    )
    last = System(components=[nodes, exchange]).prepare().simulate(horizon=_horizon(0.5, 0.01))
    expected = expm(-nx.laplacian_matrix(graph).toarray() * 0.5) @ start
    assert last.get_values('nodes.x')[-1] == pytest.approx(expected, abs=1e-6)


def test_interaction_along_edges_clones_with_its_binding():
    """Test that the binding of an interaction is one of its params, kept by a clone."""
    copy = clone(
        _ExchangeInteraction('exchange', group='cells', space=CellSpace(kind='edges', params={'layer': 'roads'})),
    )
    compiled = copy._get_compiled()
    assert (copy.group, copy.space.params) == ('cells', {'layer': 'roads'})
    assert (compiled.among, compiled.along, compiled._get_layer(), compiled._runs_on_edges()) == (
        'cells',
        'edges',
        'roads',
        True,
    )
    assert not Interaction('growth')._runs_on_edges()


def test_interaction_along_hyperedges_runs_on_no_edge():
    """Test that `along='hyperedges'` runs the laws once per hyperedge, not per edge, on the graph of no layer."""
    interaction = _ExchangeInteraction('exchange', group='cells', space=CellSpace(kind='hyperedges'))._get_compiled()
    assert (interaction._runs_on_hyperedges(), interaction._runs_on_edges(), interaction._get_layer()) == (
        True,
        False,
        None,
    )


def test_interaction_along_hyperedges_of_one_size_skips_the_others():
    """Test that hyperedges of size 3 run the laws on the triangle of a network and not on its pair."""
    space = NetworkSpace(nx.empty_graph(4), hyperedges=[[0, 1], [0, 1, 2]])
    nodes = Element('nodes', states={'x': np.zeros(4)}, space=space)
    push = Interaction(
        'push',
        space=space.get_cells('hyperedges', size=3),
        laws=lambda s: [DynamicLaw(target=s.get_value('nodes.x', at='member').diff(s.get_value('time')), rate=1.0)],
    )
    trajectory = System(components=[nodes, push]).prepare().simulate(horizon=_horizon(1, 0.5))
    assert trajectory.get_values('nodes.x')[-1] == pytest.approx([1.0, 1.0, 1.0, 0.0])
    assert push._get_compiled()._get_hyperedge_size() == 3


@pytest.mark.parametrize(
    ('kind', 'params', 'match'),
    [
        ('hyperedges', {'size': 1}, 'whole number of 2 or more'),
        ('hyperedges', {'size': 3.0}, 'whole number of 2 or more'),
        ('partition', None, 'whole number of 2 or more'),
        ('edges', {'size': 3}, "unknown setting 'size'"),
        ('ties', None, "layer 'ties', which the network does not have"),
    ],
)
def test_interaction_on_cells_with_a_wrong_setting_is_refused(kind, params, match):
    """Test that cells of an unknown kind or setting, or of a wrong size, are refused in a system.

    A size must be a whole number of two or more.
    """
    push = Interaction('push', space=CellSpace(kind=kind, params=params))
    system = System(components=[Element('nodes', space=NetworkSpace(nx.path_graph(3))), push])
    with pytest.raises(ValidationError, match=match):
        system.prepare()


def test_interaction_along_neighborhoods_adds_up_the_groups_of_a_member():
    """Test that a site adds up a function of every group of a site and its neighbours that holds it."""
    values = np.arange(16.0)
    space = LatticeSpace((4, 4), metric='manhattan', boundary='fixed')
    voters = Element('voters', states={'s': values}, space=space)
    weighted = Interaction(
        'weighted',
        space=space.get_cells('neighborhoods'),
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('voters.s', at='member'),
                update=s.get_value('voters.s', at='member')
                * reduction(s.get_value('voters.s', at='members'), over=s.get_value('voters', at='members')),
            ),
        ],
    )
    result = System(components=[voters, weighted]).prepare().simulate(horizon=1).get_values('voters.s')[1]
    rows, columns = np.divmod(np.arange(16), 4)
    groups = [
        [site, *np.flatnonzero(np.abs(rows - rows[site]) + np.abs(columns - columns[site]) == 1).tolist()]
        for site in range(16)
    ]
    expected = [sum(values[site] * values[group].sum() for group in groups if site in group) for site in range(16)]
    assert np.allclose(result, expected, atol=1e-12)
    assert (weighted._runs_on_edges(), weighted._get_layer()) == (False, None)


class _TriangleGrowthInteraction(Interaction):
    """Growth of one node per step that forms a triangle with two others, and the ageing of every triangle."""

    def __init__(self, label: str, *, group: str = 'nodes') -> None:
        super().__init__(label)
        self.group = group

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return CellSpace(kind='hyperedges', params={'size': 3})

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the ageing of the triangle."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.group}.age', at='hyperedge'),
                update=context.get_value(f'{self.group}.age', at='hyperedge') + 1,
            ),
        ]


def test_interaction_along_hyperedges_of_one_size_runs_on_a_growing_group():
    """Test that triangles added by growth age once per step along the hyperedges of three members."""
    space = NetworkSpace(nx.complete_graph(3), hyperedges=[[0, 1, 2]])
    request = {'hyperedge': 3, 'independent': True, 'one': True}
    growth = Interaction(
        'growth',
        roles={'nodes': 'nodes'},
        laws=lambda s: [UpdateTerm(None, 1.0, request='add-node', request_params=request)],
    )
    system = System(
        components=[
            Element('nodes', space=space),
            Element('triangles', states={'age': 0.0}, space=space.get_cells('hyperedges')),
            growth,
            _TriangleGrowthInteraction('ageing'),
        ],
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=3)
    active = trajectory.get_values('triangles._active')[-1] > 0
    assert sorted(trajectory.get_values('triangles.age')[-1][active].tolist()) == [0.0, 1.0, 2.0, 3.0]


def test_interaction_rewires_the_edges_of_a_network():
    """Test that updates on the edges move them away from disagreeing voters at every step until few remain."""
    graph = nx.random_regular_graph(4, 30, seed=1)
    opinions = np.array([0.0, 1.0] * 15)
    voters = Element('voters', constants={'opinion': opinions}, space=NetworkSpace(graph))
    system = System(components=[voters, _RewiringInteraction('rewiring')], random_state=0).prepare()
    trajectory = system.simulate(horizon=6)
    edges = [
        {tuple(sorted((int(a), int(b)))) for a, b in zip(network.sources, network.targets, strict=True)}
        for network in (trajectory.get_network(frame) for frame in range(len(trajectory.times)))
    ]
    discordant = [sum(opinions[a] != opinions[b] for a, b in frame) for frame in edges]
    assert all(len(frame) == graph.number_of_edges() for frame in edges)
    assert all(edges[i] != edges[i + 1] for i in range(len(edges) - 1) if discordant[i] > 0)
    assert discordant[-1] < discordant[0] / 4


def test_interaction_along_edges_removes_the_edges_whose_ends_disagree():
    """Test that a one-off interaction along edges removes every edge between disagreeing voters in one step."""
    graph = nx.cycle_graph(6)
    opinions = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    voters = Element('voters', constants={'opinion': opinions}, space=NetworkSpace(graph))
    pruning = Interaction(
        'pruning',
        space=CellSpace(kind='edges'),
        laws=lambda s: [
            UpdateTerm(
                None,
                (s.get_value('voters.opinion', at='source') - s.get_value('voters.opinion', at='target')) ** 2,
                request='remove-edge',
            ),
        ],
    )
    trajectory = System(components=[voters, pruning], random_state=0).prepare().simulate(horizon=1)
    network = trajectory.get_network(-1)
    kept = {tuple(sorted((int(a), int(b)))) for a, b in zip(network.sources, network.targets, strict=True)}
    assert kept == {(0, 1), (2, 3), (3, 4), (0, 5)}


class GravityInteraction(Interaction):
    """Gravity on the element of its target, `x'' = -g`."""

    def __init__(self, label: str, *, target: Role, g: float = 9.81) -> None:
        super().__init__(label)
        self.target = target
        self.g = g

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the target."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x').diff(context.get_value('time'), 2),
                rate=-context.get_value('g'),
            ),
        ]


def test_an_interaction_without_a_class_runs_like_a_subclass():
    """Test that a rule given by `roles` and `laws` gives the trajectory of the same rule written as a class."""
    one_off = Interaction(
        'gravity',
        laws=lambda s: [DynamicLaw(target=s.get_value('ball.x').diff(s.get_value('time'), 2), rate=-9.81)],
    )
    trajectories = [
        System(components=[Element('ball', states={'x': 10.0}), interaction])
        .prepare()
        .simulate(horizon=_horizon(1, 0.5))
        for interaction in (one_off, GravityInteraction('gravity', target='ball'))
    ]
    np.testing.assert_allclose(trajectories[0].get_values('ball.x'), trajectories[1].get_values('ball.x'))
    np.testing.assert_allclose(trajectories[0].get_values('ball.x')[-1], 10.0 - 9.81 / 2)


def test_an_interaction_without_a_class_reads_several_components_and_clones():
    """Test that a predation written without a class reads two components, and that a clone keeps its laws."""

    def predation(s):
        eaten = 0.1 * s.get_value('rabbits.n') * s.get_value('foxes.n')
        return [
            DynamicLaw(target=s.get_value('rabbits.n').diff(s.get_value('time')), rate=-eaten),
            DynamicLaw(target=s.get_value('foxes.n').diff(s.get_value('time')), rate=eaten),
        ]

    interaction = Interaction('predation', laws=predation)
    elements = [Element('foxes', states={'n': 1.0}), Element('rabbits', states={'n': 10.0})]
    system = System(components=[*elements, clone(interaction)]).prepare()
    assert system.equations_ == {'foxes.n': '0.1*foxes.n*rabbits.n', 'rabbits.n': '-0.1*foxes.n*rabbits.n'}
    assert clone(interaction).laws is predation


@pytest.mark.parametrize(
    ('arguments', 'match'),
    [({'roles': {'laws': 'ball'}, 'laws': lambda s: []}, 'name of an argument'), ({'laws': 'gravity'}, 'function')],
)
def test_an_interaction_without_a_class_rejects_wrong_arguments(arguments, match):
    """Test that a role named after an argument, or laws that are no function, raise an error."""
    with pytest.raises(ValidationError, match=match):
        System(components=[Element('ball', constants={'x': 1.0}), Interaction('rule', **arguments)]).prepare()


def _grow(s):
    """Return the growth of the fish at the rate `r` of the interaction."""
    return [
        DynamicLaw(
            target=s.get_value('fish.n').diff(s.get_value('time')),
            rate=s.get_value('r') * s.get_value('fish.n'),
        ),
    ]


def test_an_interaction_without_a_class_declares_its_constants():
    """Test that the laws read an entry of `constants` as a constant, which the system lists and sets by nested name."""
    growth = Interaction('growth', constants={'r': 0.5}, laws=_grow)
    system = System(components=[Element('fish', states={'n': 1.0}), growth])
    assert system.prepare().equations_ == {'fish.n': 'fish.n*growth.r'}
    assert system.get_params()['growth__r'] == 0.5
    assert system.simulate(horizon=_horizon(1, 0.5)).get_values('fish.n')[-1] == pytest.approx(np.exp(0.5), rel=1e-3)
    system.set_params(growth__r=1.0)
    assert growth.constants == {'r': 1.0}
    assert system.prepare().simulate(horizon=_horizon(1, 0.5)).get_values('fish.n')[-1] == pytest.approx(
        np.exp(1.0),
        rel=1e-3,
    )


def test_an_interaction_without_a_class_sets_its_params_in_a_new_mapping():
    """Test that setting an entry of `params` leaves the given mapping unchanged.

    A clone keeps the entries.
    """
    rates = {'r': 0.5}
    growth = Interaction('growth', constants=rates).set_params(r=2.0)
    assert (rates, growth.constants, clone(growth).get_params()['r']) == ({'r': 0.5}, {'r': 2.0}, 2.0)
    assert 'r' not in growth.get_params(deep=False)


def test_an_interaction_without_a_class_reads_its_declarations_again_once_an_attribute_changes():
    """Test that the declarations, read once per set of attributes, follow `set_params` and a new attribute value."""
    pull = Interaction('pull', roles={'target': 'ball'}, constants={'k': 1.0})
    assert pull.get_declarations() is not pull.get_declarations()
    assert (list(pull.get_declarations()), pull._get_declared() is pull._get_declared()) == (['k', 'target'], True)
    pull.set_params(constants={'k': 2, 'c': 0.5})
    assert [(name, fields['kind']) for name, fields in pull.get_declarations().items()] == [
        ('k', 'constant'),
        ('c', 'constant'),
        ('target', 'role'),
    ]
    assert pull._get_declared()['k'][0] == 2
    pull.roles = {'target': 'ball', 'source': 'wall'}
    assert list(pull.get_declarations()) == ['k', 'c', 'target', 'source']


def test_an_interaction_without_a_class_passes_its_params_to_array_functions():
    """Test that the function of a whole array of an `UpdateTerm` receives the entries of `params` by keyword."""

    def scale(values, *, p, **kwargs):
        return values * p

    cells = Element('cells', states={'x': np.ones(3)}, space=LatticeSpace((3,)))
    halving = Interaction(
        'halving',
        constants={'p': 0.5},
        laws=lambda s: [DynamicLaw(target=s.get_value('cells.x'), update=scale, update_params={'arrays': True})],
    )
    trajectory = System(components=[cells, halving]).prepare().simulate(horizon=np.arange(3.0))
    np.testing.assert_allclose(trajectory.get_lattice('cells.x')[-1], np.full(3, 0.25))


def test_an_interaction_without_a_class_reads_a_vector_in_params():
    """Test that a list in `params` is a vector constant whose components the laws read."""
    growth = Interaction(
        'growth',
        constants={'r': [0.5, 1.0]},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('fish.n').diff(s.get_value('time')),
                rate=s.get_value('r')[1] * s.get_value('fish.n'),
            ),
        ],
    )
    system = System(components=[Element('fish', states={'n': 1.0}), growth])
    assert system.prepare().simulate(horizon=_horizon(1, 0.5)).get_values('fish.n')[-1] == pytest.approx(
        np.exp(1.0),
        rel=1e-3,
    )


@pytest.mark.parametrize(
    ('constants', 'match'),
    [
        ([0.5], "Interaction 'growth' has constants"),
        ({'2r': 0.5}, "constant '2r' in constants. Name it"),
        ({'laws': 0.5}, "constant 'laws' in constants, which is the name of an argument"),
        ({'target': 0.5}, "constant 'target' in constants, which is the name of an argument, a role"),
        ({'t': 0.5}, "constant 't' in constants, which is the name of an argument, a role, or the time"),
        ({'r': 'fast'}, "constant 'r' = 'fast' in constants. Give a number"),
        ({'r': True}, "constant 'r' = True in constants. Give a number"),
    ],
)
def test_an_interaction_without_a_class_rejects_wrong_constants(constants, match):
    """Test that `constants` that are no mapping, or have a bad name or a value that is no number, raise an error."""
    growth = Interaction('growth', roles={'target': 'fish'}, constants=constants, laws=_grow)
    with pytest.raises(ValidationError, match=match):
        System(components=[Element('fish', constants={'n': 1.0}), growth]).prepare()


def _schools(**arguments):
    """Return three schools of fish that grow by a rule written without a class."""
    growth = Interaction('growth', roles={'target': 'fish'}, laws=_grow, **arguments)
    fish = Element('fish', states={'n': np.ones(3)}, constants={'n_members': 3})
    return System(components=[fish, growth])


def test_an_interaction_without_a_class_reads_an_entry_of_params_per_member():
    """Test that an entry of `params` marked per member gives every school its own rate, also after `set_params`."""
    system = _schools(constants={'r': PerMember('target', [0.5, 1.0, 1.5])})
    trajectory = system.prepare().simulate(_horizon(1, 0.5))
    np.testing.assert_allclose(trajectory.get_values('fish.n')[-1], np.exp([0.5, 1.0, 1.5]), rtol=1e-3)
    assert 'growth.r[i]' in system.constants_
    assert system.get_params()['growth__constants'] == {'r': PerMember('target', [0.5, 1.0, 1.5])}
    trajectory = system.set_params(growth__r=[1.0, 1.0, 0.0]).prepare().simulate(_horizon(1, 0.5))
    np.testing.assert_allclose(trajectory.get_values('fish.n')[-1], np.exp([1.0, 1.0, 0.0]), rtol=1e-3)


def _push_apart(s):
    """Return equal and opposite velocities of the two members of a pair, along the line between them."""
    separation = s.first.x - s.second.x
    return [
        DynamicLaw(target=s.first.x.diff(s.t), rate=separation),
        DynamicLaw(target=s.second.x.diff(s.t), rate=-separation),
    ]


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_interaction_within_a_radius_runs_once_per_pair_of_two_groups(backend):
    """Test that a radius `within` pushes apart only the members of two groups closer than `r`."""
    space = ContinuousSpace(n_dim=1)
    left = Element('left', states={'x': np.array([[0.0], [10.0]])}, constants={'n_members': 2}, space=space)
    right = Element('right', states={'x': np.array([[1.0]])}, constants={'n_members': 1}, space=space)
    push = Interaction(
        'push',
        roles={'first': 'left', 'second': 'right'},
        space=Neighborhood('radius', {'radius': 2.0}),
        laws=_push_apart,
    )
    system = System(components=[left, right, push], space=space, backend=backend()).prepare()
    trajectory = system.simulate(horizon=_horizon(0.001, 0.001))
    assert trajectory.get_values('left.x')[-1].ravel() == pytest.approx([-0.001, 10.0], abs=1e-5)
    assert trajectory.get_values('right.x')[-1].ravel() == pytest.approx([1.001], abs=1e-5)


def test_interaction_within_a_radius_of_one_group_pairs_its_members():
    """Test that a neighbourhood on the one group of a system pairs its members, as both roles bound to it do."""
    space = ContinuousSpace(n_dim=1)

    def run(**binding):
        walkers = Element(
            'walkers',
            states={'x': np.array([[0.0], [1.0], [10.0]])},
            constants={'n_members': 3},
            space=space,
        )
        push = Interaction('push', space=Neighborhood('radius', {'radius': 2.0}), laws=_push_apart, **binding)
        system = System(components=[walkers, push], space=space).prepare()
        return system.simulate(horizon=_horizon(0.001, 0.001)).get_values('walkers.x')[-1].ravel()

    grouped = run()
    assert grouped == pytest.approx(run(roles={'first': 'walkers', 'second': 'walkers'}))
    assert grouped[2] == pytest.approx(10.0)
    assert grouped[1] - grouped[0] > 1.0
