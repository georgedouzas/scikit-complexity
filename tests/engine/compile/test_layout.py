"""Test the `_layout` module of `skcomplex.engine.compile`."""

from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import JumpTerm
from skcomplex.components.laws.utils import reduction, where
from skcomplex.components.spaces import LatticeSpace, NetworkSpace
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import PerMember, Role

from .conftest import QuadraticElement, phase_system, quadratic_system


class CountElement(Element):
    """Amount that cannot be negative beside a count of whole events."""

    def __init__(
        self,
        label: str,
        *,
        amount: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        events: Annotated[float, NN] = 0,
        level: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.amount = amount
        self.events = events
        self.level = level


def _counts(**values):
    """Return a count element whose three values stay constant."""
    constant = Interaction(
        'constant',
        roles={'target': 'a'},
        laws=lambda s: [
            DynamicLaw(target=s.get_value('a.amount'), update=s.get_value('a.amount')),
            DynamicLaw(target=s.get_value('a.events'), update=s.get_value('a.events')),
            DynamicLaw(target=s.get_value('a.level'), update=s.get_value('a.level')),
        ],
    )
    return System(components=[CountElement('a', **values), constant])


def test_complex_state_reads_back_its_initial_value():
    """Test that a complex default is stored as a pair of floats and read back as a complex number."""
    problem = phase_system(z=1 + 2j).prepare()._problem
    assert problem.initial_state.tolist() == [1.0, 2.0]
    assert problem.states.read(problem.initial_state, 'osc.z') == 1 + 2j


def test_real_state_rejects_complex_value():
    """Test that a complex value of a real state names the state, its domain, and the complex domain."""
    with pytest.raises(ValidationError, match=r'osc\.omega = 1j.*its domain Real Field.*complex starting value'):
        phase_system(omega=1j).prepare()


@pytest.mark.parametrize(
    ('values', 'message'),
    [
        ({'amount': -1.0}, r'a\.amount = -1\.0 is not in its domain \[0, \+oo\)\.'),
        ({'events': 1.5}, r'a\.events = 1\.5 is not in its domain Non negative integer semiring\.'),
    ],
)
def test_real_value_outside_real_domain_is_reported_outside_it(values, message):
    """Test that a real value outside a real domain is reported as outside it, with no word of an imaginary part."""
    with pytest.raises(ValidationError, match=message) as error:
        _counts(**values).prepare()
    assert 'imaginary' not in str(error.value)


def test_complex_value_of_real_state_names_its_imaginary_part():
    """Test that a complex value of a real state is reported as having a nonzero imaginary part."""
    with pytest.raises(ValidationError, match=r'a\.level = \(1\+2j\) has a nonzero imaginary part'):
        _counts(level=1 + 2j).prepare()


def test_real_state_accepts_complex_value_with_zero_imaginary_part():
    """Test that a complex value with a zero imaginary part is a real value."""
    problem = phase_system(omega=3 + 0j).prepare()._problem
    assert problem.constants.read(problem.initial_constants, 'osc.omega') == 3.0


def test_complex_constant_per_site_is_read_and_updated():
    """Test that every site reads its own complex constant, and that an update changes the next step."""
    c = np.arange(16).reshape(4, 4) * (1 + 1j)
    system = quadratic_system(QuadraticElement('grid', c=c, space=LatticeSpace((4, 4))))
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    assert np.allclose(trajectory.get_lattice('grid.z')[1], c)
    system.set_params(grid__c=np.full((4, 4), 2j))
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    assert np.allclose(trajectory.get_lattice('grid.z')[1], 2j)


class SpreadInteraction(Interaction):
    """Rule of the system that spreads a value of a group through a square matrix of weights."""

    def __init__(self, label: str, *, target: Role = 'nodes', weights=None) -> None:
        super().__init__(label)
        self.target = target
        self.weights = weights

    def _prepare(self, context=None):
        """Set the spread as a rule of the system."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context, update=self.spread)]

    def spread(self, system):
        """Set every value to the weighted sum of the values."""
        nodes = system.get_agents('target')
        values = np.asarray(self.weights) @ np.array([node.x for node in nodes])
        for node, value in zip(nodes, values, strict=True):
            node.x = float(value)


def test_a_square_matrix_of_an_interaction_is_laid_out_as_its_entries():
    """Test that a square matrix setting of an interaction, such as weights, is laid out as its entries."""
    nodes = Element('nodes', values={'x': [1.0, 2.0]}, n_members=2)
    spread = SpreadInteraction('spread', weights=[[0.0, 1.0], [1.0, 0.0]])
    trajectory = System(components=[nodes, spread], random_state=0).prepare().simulate(horizon=1)
    assert trajectory.get_agents('nodes', 1).values['x'].tolist() == [2.0, 1.0]


class Coupling(Interaction):
    """Coupling `x_i <- sum_j a_ij x_j` of the members of a group through a matrix."""

    def __init__(self, label: str, *, target: Role = 'nodes', a: object = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.a = a

    def _prepare(self, context):
        """Set the coupled update of every member."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [DynamicLaw(target=x, update=reduction(x, weights=context.get_value('a')))]


class SpeciesGrowthInteraction(Interaction):
    """Growth `x_i' = (r_i - sum_b R_b) x_i` of every species at its own rate, less what the resources take."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        resources: Role | None = None,
        r: Annotated[object, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.resources = resources
        self.r = r

    def _prepare(self, context):
        """Set the growth of every species at its own rate."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        taken = (
            0
            if self.resources is None
            else reduction(context.get_value(f'{self.resources}.R'), weights=np.ones((3, 2)))
        )
        self.laws_ = [DynamicLaw(target=x, rate=(context.get_value('r') - taken) * x)]


def _species(**arguments):
    """Return three species of unit size that grow by a growth of their own rates."""
    species = Element('species', values={'x': np.ones(3)}, n_members=3)
    resources = Element('resources', values={'R': [0.25, 0.25]}, n_members=2)
    growth = SpeciesGrowthInteraction('growth', target='species', **arguments)
    return System(components=[species, resources, growth])


@pytest.mark.parametrize(('resources', 'taken'), [(None, 0.0), ('resources', 0.5)])
def test_constant_per_member_gives_every_member_its_own_value(resources, taken):
    """Test that each species grows at its own rate, read from one constant of the growth, after `set_params` too."""
    system = _species(resources=resources, r=[0.5, 1.0, 1.5])
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(
        trajectory.get_values('species.x')[-1],
        np.exp([0.5 - taken, 1 - taken, 1.5 - taken]),
        rtol=1e-4,
    )
    assert 'growth.r[i]' in system.constants_
    trajectory = system.set_params(growth__r=2.0).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('species.x')[-1], np.exp(2.0 - taken), rtol=1e-4)
    np.testing.assert_allclose(trajectory.get_values('growth.r')[-1], [2.0] * 3)


@pytest.mark.parametrize(
    ('r', 'message'),
    [([0.5, -1.0, 1.0], r'growth.r = .* is not in its domain'), ([1.0, 1.0], r'has shape \(2,\)')],
)
def test_constant_per_member_rejects_values_outside_its_domain_or_shape(r, message):
    """Test that a rate per member below zero, or one rate too few, is rejected."""
    with pytest.raises(ValidationError, match=message):
        _species(r=r).prepare().simulate(horizon=1.0)


class DriftInteraction(Interaction):
    """Drift `x_i' = v_i0 + 2 v_i1` of every particle by its own vector `v_i`."""

    def __init__(self, label: str, *, target: Role, v: Annotated[object, PerMember('target')] = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.v = v

    def _prepare(self, context):
        """Set the drift of every particle by the row of its own vector."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x'),
                rate=context.get_value('v')[0] + 2 * context.get_value('v')[1],
            ),
        ]


def _drifting(v, n_members=3):
    """Return particles at rest that drift by their own vectors, or one particle for no members."""
    start = 0.0 if n_members is None else np.zeros(n_members)
    particles = Element('particles', values={'x': start}, n_members=n_members)
    return System(components=[particles, DriftInteraction('drift', target='particles', v=v)])


def test_constant_per_member_holds_a_vector_per_member():
    """Test that every particle drifts by its own row of a constant per member, also after `set_params`."""
    system = _drifting(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('particles.x')[-1], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(trajectory.get_values('drift.v')[-1], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    trajectory = system.set_params(drift__v=np.ones((3, 2))).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('particles.x')[-1], [3.0, 3.0, 3.0])


def test_constant_per_member_holds_square_rows_as_vectors():
    """Test that a square array per member holds a row per particle, not a matrix that couples the particles."""
    trajectory = _drifting(np.eye(3)).prepare().simulate(horizon=np.arange(2.0))
    np.testing.assert_allclose(trajectory.get_values('particles.x')[-1], [1.0, 2.0, 0.0])


def test_constant_per_member_of_one_element_holds_its_vector():
    """Test that a constant per member whose role binds one element holds the one vector of that element."""
    trajectory = _drifting([1.0, 2.0], n_members=None).prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_values('particles.x')[-1] == pytest.approx(5.0)


def test_constant_per_member_rejects_vectors_for_other_members():
    """Test that vectors for two particles of a group of three are rejected at `prepare`."""
    with pytest.raises(ValidationError, match=r'has shape \(2, 2\), but the variable has shape \(3, 2\)'):
        _drifting(np.ones((2, 2))).prepare()


@pytest.mark.parametrize('size', [3, 4])
def test_matrix_argument_shaped_by_the_members_of_a_group_is_a_matrix_constant(size):
    """Test that an array argument of one row and one column per member couples the members, also for three."""
    matrix = np.arange(size * size, dtype=float).reshape(size, size) / 10
    nodes = Element('nodes', values={'x': np.arange(1.0, size + 1)}, n_members=size)
    system = System(components=[nodes, Coupling('coupling', a=matrix)]).prepare()
    trajectory = system.simulate(horizon=1)
    np.testing.assert_allclose(trajectory.get_values('nodes.x')[-1], matrix @ np.arange(1.0, size + 1))
    np.testing.assert_allclose(trajectory.get_values('coupling.a')[-1], matrix)


def test_a_law_counts_the_members_of_a_group_with_no_values():
    """Test that new nodes arrive at a rate of one until a law that counts the nodes of a bare group sees five."""
    space = NetworkSpace(nx.empty_graph(3, create_using=nx.DiGraph))
    request = {'independent': True}
    growth = Interaction(
        'growth',
        roles={'target': 'nodes'},
        laws=lambda s: [
            JumpTerm(
                where(reduction(1, kind='count', over=s.get_value('nodes')) < 5, 1.0, 0),
                request='add-node',
                request_params=request,
            ),
        ],
    )
    system = System(
        components=[Element('nodes', space=space), growth],
        space=space,
        random_state=0,
    ).prepare()
    assert len(system.simulate(horizon=50).get_network(-1).nodes) == 5


def test_a_law_counts_the_members_of_a_group_with_no_values_off_a_network():
    """Test that a rate that counts the members of a bare group with no space reads their number."""
    counting = Interaction(
        'counting',
        roles={'target': 'stock', 'source': 'cells'},
        laws=lambda s: [
            DynamicLaw(target=s.get_value('stock.x'), rate=reduction(1, kind='count', over=s.get_value('cells'))),
        ],
    )
    system = System(
        components=[Element('stock', values={'x': 0.0}), Element('cells', n_members=4), counting],
    )
    assert system.prepare().simulate(horizon=1).get_values('stock.x')[-1] == pytest.approx(4.0)
