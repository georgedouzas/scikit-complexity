"""Test the `_element` module of `skcomplex.components.elements`."""

from multiprocessing.reduction import ForkingPickler
from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import CellSpace, ContinuousSpace, LatticeSpace, NetworkSpace, PhaseSpace
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.errors import LabelError, SpaceError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, Quantity

from ...conftest import _horizon


class TallyElement(Element):
    """Element with a setting next to its value."""

    def __init__(self, label: str, *, value: float = 0.0, source: str = '') -> None:
        super().__init__(label)
        self.value = value
        self.source = source


class DecayingElement(Element):
    """Stock with its own decay rate."""

    def __init__(self, label: str, *, n: float = 1.0, k: float = 0.2) -> None:
        super().__init__(label)
        self.n = n
        self.k = k


class FirmElement(Element):
    """Firm with a debt, an equity, and the growth rate of its debt."""

    def __init__(self, label: str, *, debt: float = 1.0, equity: float = 2.0, r: float = 0.1) -> None:
        super().__init__(label)
        self.debt = debt
        self.equity = equity
        self.r = r


def _system(element, laws, **settings):
    """Return the system of one element under the laws of one interaction, a function of the namespace."""
    rule = Interaction('laws', laws=laws)
    return System(components=[element, rule], **settings)


def _decay(s):
    """Return the decay of a stock at its own rate."""
    return [DynamicLaw(target=s.get_value('a.n'), rate=-s.get_value('a.k') * s.get_value('a.n'))]


def _debt(s):
    """Return the growth of the debt of a firm, slowed by the leverage."""
    debt = s.get_value('firm.debt')
    return [DynamicLaw(target=debt, rate=s.get_value('firm.r') * debt * (1 - _leverage(s.get_value('firm'))))]


def _leverage(s):
    """Return the leverage of a firm, its debt over its equity."""
    return s.debt / s.equity


def _firm_leverage(s):
    """Return the leverage of the firm of a system."""
    return _leverage(s.firm)


def test_element_params_list_settings_and_declared_names():
    """Test that the params are the label, the settings, and every value."""
    tally = TallyElement('size', source='farmers')
    assert tally.get_params() == {'label': 'size', 'source': 'farmers', 'value': 0.0}
    assert repr(tally) == "TallyElement(label='size', source='farmers')"


def test_element_rejects_unknown_arguments():
    """Test that an element cannot be made with an argument it does not declare."""
    with pytest.raises(TypeError, match="'foo'"):
        TallyElement('rabbits', foo=1)


def test_element_clones_and_pickles_with_its_values():
    """Test that an element clones and pickles with its values."""
    restored = ForkingPickler.loads(ForkingPickler.dumps(DecayingElement('a', n=3.0)))
    assert (restored.n, restored.k) == (3.0, 0.2)
    assert clone(DecayingElement('a', n=3.0)).n == 3.0


def test_element_lists_each_identifier_value_as_a_constant():
    """Test that deep params list each value named by an identifier, not primed or past values."""
    params = Element('ball', constants={'x': 10.0, "x'": 3.0, 'y[-1]': 0.5}).get_params()
    assert params['x'] == 10.0
    assert "x'" not in params
    assert 'y[-1]' not in params
    assert 'x' not in Element('ball', constants={'x': 10.0}).get_params(deep=False)


def test_element_lists_an_argument_value_once():
    """Test that a value an element takes as an argument is listed once, by its argument."""
    assert DecayingElement('stock', n=3.0).get_params() == {'label': 'stock', 'n': 3.0, 'k': 0.2}
    element = Element('ball', constants={'label': 'other', 'x': 1.0})
    assert element.get_params()['label'] == 'ball'


def test_element_sets_a_value_without_changing_the_given_values():
    """Test that setting a value replaces the mapping of states and leaves the one given unchanged."""
    states = {'x': 10.0, "x'": 3.0}
    element = Element('ball', states=states).set_params(x=2.0)
    assert element.states == {'x': 2.0, "x'": 3.0}
    assert states == {'x': 10.0, "x'": 3.0}


def test_element_rejects_a_value_it_does_not_hold():
    """Test that setting a value the element does not hold raises an error."""
    with pytest.raises(ValueError, match="'z'"):
        Element('ball', constants={'x': 10.0}).set_params(z=1.0)


def test_element_takes_its_own_deep_params():
    """Test that the deep params of an element set back give the same element, with `states` set first."""
    element = Element('ball', states={'x': 10.0, "x'": 3.0})
    params = element.get_params()
    params['x'] = 2.0
    assert element.set_params(**params).states == {'x': 2.0, "x'": 3.0}
    assert clone(element).get_params() == element.get_params()


def test_validation_reports_an_element_with_an_invalid_label_by_its_path():
    """Test that validating a system reports a nested element whose label is not a string."""
    system = System(components=[System('meadow', components=[TallyElement(1)])])
    with pytest.raises(LabelError, match=r'^Label 1 in meadow/ is not valid'):
        PassCompiler().prepare(system)


def test_element_decays_at_its_own_rate():
    """Test that laws run with the values of the element they read."""
    trajectory = _system(DecayingElement('a', n=1.0), _decay).prepare().simulate(horizon=np.arange(2.0))
    assert np.isclose(trajectory.get_values('a.n')[-1], np.exp(-0.2), rtol=1e-3)


def test_expression_of_states_is_an_observable_of_the_laws():
    """Test that a law computes the leverage as an expression and the run records an observable of the same one."""
    system = _system(FirmElement('firm'), _debt)
    assert (
        str(PassCompiler().prepare(system).apply().problem_.equations['firm.debt'])
        == '-debt_firm*r_firm*(debt_firm/equity_firm - 1)'
    )
    leverage = Observable('leverage', _firm_leverage)
    trajectory = system.set_params(observables=[leverage]).prepare().simulate(horizon=_horizon(2, 0.5))
    debt, equity = trajectory.get_values('firm.debt'), trajectory.get_values('firm.equity')
    np.testing.assert_allclose(trajectory.get_values('leverage'), debt / equity)


def test_agent_state_named_like_view_raises_error():
    """Test that an agent with a state named like an attribute of the agent view raises a label error."""

    def stay(agent, system):
        """Set the value the rule changes, so that it is a state."""
        agent.alive = agent.alive

    settlers = Element('settlers', constants={'alive': 0.0, 'n_members': 2})
    with pytest.raises(LabelError, match=r'settlers declare the variables alive,.*reserved'):
        _system(settlers, lambda s: [DynamicLaw(target=s.get_value('settlers'), update=stay)]).prepare()


def test_numpy_scalar_times_vector_is_rejected():
    """Test that a law value that NumPy built as an array raises a named error that names the state."""
    moving = Element('m', constants={'v': [1.0, 2.0]})
    system = _system(
        moving,
        lambda s: [DynamicLaw(target=s.get_value('m.v'), rate=np.float64(2.0) * s.get_value('m.v'))],
        space=ContinuousSpace(n_dim=2),
    )
    with pytest.raises(ValidationError, match='NumPy array'):
        system.prepare()


def test_numpy_scalar_values_match_floats():
    """Test that NumPy scalar law values run like the same laws written with Python floats."""

    def numpy_laws(s):
        """Return the decay and the inflow written with NumPy scalars."""
        return [
            DynamicLaw(target=s.get_value('d.x'), rate=np.float64(-0.5) * s.get_value('d.x')),
            DynamicLaw(target=s.get_value('d.x'), rate=np.float64(1.0)),
        ]

    def float_laws(s):
        """Return the decay and the inflow written with Python floats."""
        return [
            DynamicLaw(target=s.get_value('d.x'), rate=-0.5 * s.get_value('d.x')),
            DynamicLaw(target=s.get_value('d.x'), rate=1.0),
        ]

    first, second = (
        _system(Element('d', states={'x': 2.0}), laws).prepare().simulate(horizon=_horizon(2, 0.5)).get_values('d.x')
        for laws in (numpy_laws, float_laws)
    )
    assert np.array_equal(first, second)


def test_jump_increment_symbol_is_rejected():
    """Test that a jump whose increment is a constant raises a named error naming the state and the increment."""
    counter = Element('c', constants={'n': 0.0, 'k': 2.0})
    with pytest.raises(ValidationError, match=r'jump of n_c has the increment k_c.*number'):
        _system(
            counter,
            lambda s: [
                DynamicLaw(jumps={'jump': {'frequency': 1.0, 'change': {s.get_value('c.n'): s.get_value('c.k')}}}),
            ],
        ).prepare()


class _TableElement(Element):
    """Billiard table that wrongly stores its half side under the reserved name `n_members`."""

    def __init__(self, label: str, n_members: float = 1.5) -> None:
        super().__init__(label)
        self.n_members = n_members


@pytest.mark.parametrize(
    ('element', 'name'),
    [
        (_TableElement('table'), 'n_members'),
        (Element('gas', constants={'x': 1.0, 'n_members': 0}), 'n_members'),
        (Element('ball', constants=[('x', 1.0)]), 'constants'),
        (Element('plate', constants={'u': 0.0}, space='lattice'), 'space'),
    ],
)
def test_prepare_rejects_a_reserved_name_used_for_a_value(element, name):
    """Test that a reserved name holding something else than its setting raises an error naming the reserved names."""
    with pytest.raises(
        ValidationError,
        match=rf"has {name} = .*label, n_members, space, values, on, states, constants, laws, components are reserved",
    ):
        element.prepare()


def test_prepare_accepts_a_number_of_members_counted_by_numpy():
    """Test that a number of members computed with NumPy is a number of members.

    Such a number is, for example, the side of a grid squared.
    """
    side = np.int64(5)
    namers = Element('namers', states={'words': 0.0}, constants={'n_members': side**2}).prepare()
    assert namers.simulate(horizon=0.0).get_values('namers.words').shape[-1] == 25


@pytest.mark.parametrize(
    ('cells', 'space'),
    [('links', NetworkSpace(nx.path_graph(3))), ('edges', ContinuousSpace(n_dim=2))],
)
def test_prepare_rejects_cells_that_a_space_does_not_have(cells, space):
    """Test that a view of cells a space does not have, such as a missing layer, raises an error that names them."""
    with pytest.raises(SpaceError, match=f'{cells!r}'):
        Element('links', constants={'sign': 1}, space=space.get_cells(cells)).prepare()


def test_prepare_rejects_cells_of_a_system_without_a_network():
    """Test that an element on the edges of the space of its system needs a system with a network."""
    with pytest.raises(ValidationError, match=r"sits on the cells 'edges', which need a network space"):
        Element('links', constants={'sign': 1}, space=CellSpace(kind='edges'))._get_compiled().prepare()


def test_prepare_accepts_cells_of_a_layer_of_a_network():
    """Test that a view may name a layer of a network space, whose edges hold one member each."""
    space = NetworkSpace(nx.path_graph(3), layers={'roads': nx.complete_graph(3)})
    assert Element('links', constants={'sign': 1}, space=space.get_cells('roads'))._get_compiled().on == 'roads'


def test_prepare_reads_cells_against_the_space_of_its_system():
    """Test that an element on the edges without a space of its own sits on the network its system gives."""
    compiled = Element('links', space=CellSpace(kind='edges'))._get_compiled()
    assert compiled._prepare_in(NetworkSpace(nx.path_graph(3))).on == 'edges'


def test_prepare_rejects_a_value_of_its_own_named_on():
    """Test that `on` is reserved for the cells of a network space, so a switch with a value `on` must rename it."""

    class SwitchElement(Element):
        """Switch whose value `on` is 1 when it is closed."""

        def __init__(self, label: str, on: float = 1.0) -> None:
            super().__init__(label)
            self.on = on

    with pytest.raises(ValidationError, match=r'on, states, constants, laws, components are reserved, so rename'):
        SwitchElement('switch', on=0.0).prepare()


def test_element_on_a_space_has_the_tags_of_its_space():
    """Test that an element on a phase space asks for a solver of phase spaces, and one without a space for none."""
    space = PhaseSpace(LatticeSpace(4), [('v', 2, -1.0, 1.0, False)])
    assert Element('gas', constants={'x': 1.0}, space=space).get_tags().system_tags.space == frozenset({'phase space'})
    assert not Element('ball', constants={'x': 1.0}).get_tags().system_tags.space


class VoterElement(Element):
    """Plain element with an opinion of 0 or 1 and a real confidence."""

    def __init__(self, label: str, *, opinion: Annotated[int, {0, 1}] = 0, confidence: float = 0.5) -> None:
        super().__init__(label)
        self.opinion = opinion
        self.confidence = confidence


def test_plain_element_has_the_domains_of_all_its_values_before_prepare():
    """Test that a plain element, whose laws decide its states, has the domain tags of every numeric value."""
    assert VoterElement('voter').get_tags().system_tags.domains == {'boolean', 'real'}
    assert Element('counter', states={'n': 3}).get_tags().system_tags.domains == {'integer'}


class HeatedElement(Element):
    """Plain element with an annotated temperature and a plain mass."""

    def __init__(self, label: str, *, T: Annotated[float, Quantity('energy')] = 1.0, m: float = 2.0) -> None:
        super().__init__(label)
        self.T = T
        self.m = m


def test_element_gives_the_hints_of_its_value_arguments():
    """Test that the hints of an element are the annotations of its value arguments, in their order."""
    assert HeatedElement('body')._get_hints() == {'T': Annotated[float, Quantity('energy')], 'm': float}
    assert Element('ball', constants={'x': 1.0})._get_hints() == {}


def _held(s):
    """Return a rate of zero of the value `n`, which holds it."""
    return [DynamicLaw(target=s.get_value('cells.n').diff(s.get_value('time')), rate=0)]


def test_element_on_a_lattice_reads_values_of_the_lattice_shape_row_by_row():
    """Test that values of the shape of a lattice give one member per site, in row-major order."""
    cells = Element('cells', states={'n': np.arange(6.0).reshape(2, 3)}, space=LatticeSpace((2, 3)))
    hold = Interaction('hold', laws=_held)
    system = System(components=[cells, hold]).prepare()
    assert system.simulate(horizon=np.arange(2.0)).get_values('cells.n')[0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_element_on_a_lattice_rejects_values_of_another_count():
    """Test that values neither shared nor one per site name the element, the value, and both counts."""
    cells = Element('cells', constants={'n': np.arange(5.0)}, space=LatticeSpace((2, 3)))
    hold = Interaction('hold', laws=_held)
    with pytest.raises(ValidationError, match=r"'cells' has 6 members but its value 'n' has 5 entries"):
        System(components=[cells, hold]).prepare()
