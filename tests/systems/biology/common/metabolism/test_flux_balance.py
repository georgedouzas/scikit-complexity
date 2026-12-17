"""Test the `_flux_balance` module of `skcomplex.systems.biology.common.metabolism`."""

import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.metabolism import FluxBalanceInteraction
from skcomplex.systems.biology.systems_biology import FluxBalanceSystem, MetabolicPerturbationsSystem


def _get_growth(network, **values):
    """Return the greatest weighted flux of a network whose cell starts with some values replaced."""
    cell = Element(network.cell, values=network.get_values() | values)
    trajectory = System(elements=[cell], interactions=[network]).prepare().simulate(horizon=0.0)
    return -float(trajectory.get_values(f'{network.cell}.objective_0')[0])


def test_network_rule_gates_the_bounds_of_a_reaction():
    """Test that a rule closes its reaction only when it evaluates to false."""
    reactions = {
        'in': ({'A': 1.0}, 0.0, 5.0, ''),
        'use': ({'A': -1.0}, 0.0, 1000.0, 'g1 and (g2 or g3)'),
    }
    network = FluxBalanceInteraction('fba', cell='cell', reactions=reactions, objective={'use': 1.0})
    values = [(1.0, 0.0, 1.0, 5.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 1.0, 0.0)]
    for first, second, third, expected in values:
        assert _get_growth(network, g_g1=first, g_g2=second, g_g3=third) == pytest.approx(expected)


def test_network_rejects_a_rule_with_another_operator():
    """Test that a rule with an operator other than `and` and `or` raises an error that names the interaction."""
    network = FluxBalanceInteraction('fba', cell='cell', reactions={'r': ({'A': 1.0}, 0.0, 1000.0, 'a and not b')})
    with pytest.raises(ValidationError, match='gene rule of fba'):
        _get_growth(network)


def test_network_without_an_objective_holds_its_balances_and_bounds():
    """Test that a network with no objective takes any fluxes its balances and bounds allow."""
    reactions = {'in': ({'A': 1.0}, 2.0, 2.0, ''), 'use': ({'A': -1.0}, 0.0, 1000.0, '')}
    network = FluxBalanceInteraction('fba', cell='cell', reactions=reactions)
    cell = Element('cell', values=network.get_values())
    trajectory = System(elements=[cell], interactions=[network]).prepare().simulate(horizon=0.0)
    assert float(trajectory.get_values('cell.v_use')[0]) == pytest.approx(2.0)


def test_parsimonious_network_takes_the_smallest_total_flux_at_its_optimum():
    """Test that a parsimonious network takes the shorter of two routes of equal growth."""
    reactions = {
        'in': ({'A': 1.0}, 0.0, 4.0, ''),
        'short': ({'A': -1.0, 'B': 1.0}, 0.0, 1000.0, ''),
        'first': ({'A': -1.0, 'C': 1.0}, 0.0, 1000.0, ''),
        'second': ({'C': -1.0, 'B': 1.0}, 0.0, 1000.0, ''),
        'grow': ({'B': -1.0}, 0.0, 1000.0, ''),
    }
    network = FluxBalanceInteraction('fba', reactions=reactions, objective={'grow': 1.0}, parsimonious=True)
    cell = Element('cell', values=network.get_values())
    trajectory = System(elements=[cell], interactions=[network]).prepare().simulate(horizon=0.0)
    assert float(trajectory.get_values('cell.v_short')[0]) == pytest.approx(4.0)
    assert float(trajectory.get_values('cell.v_first')[0]) == pytest.approx(0.0)
    assert float(trajectory.get_values('cell.objective_1')[0]) == pytest.approx(12.0)


@pytest.mark.extra('biology-metabolism')
def test_network_keeps_its_reference_values():
    """Test the toy and core networks against the values recorded before they moved to declared states."""
    trajectory = FluxBalanceSystem().prepare().simulate(horizon=0.0)
    assert float(trajectory.get_values('cell.v_vbio')[0]) == pytest.approx(50.0, rel=1e-9)
    knocked = MetabolicPerturbationsSystem(genes=('b4025',)).prepare().simulate(horizon=0.0)
    assert -float(knocked.get_values('cell.objective_0')[0]) == pytest.approx(0.8631595522084183, rel=1e-9)


@pytest.mark.parametrize(
    ('reaction', 'match'),
    [
        (({'A': 1.0}, 2.0, 1.0, ''), "reaction 'r' of the reactions of 'fba' has the lower bound 2.0 above"),
        (({'A': 1.0}, 0.0, 1.0), r"reaction 'r' of the reactions of 'fba' is .* tuple \(coefficients, lower"),
        ((('A', 1.0), 0.0, 1.0, ''), "reaction 'r' of the reactions of 'fba' needs a mapping of coefficients"),
    ],
)
def test_network_names_the_reaction_it_cannot_read(reaction, match):
    """Test that a reaction with crossed bounds or of a bad shape raises an error naming the network and the key."""
    with pytest.raises(ValidationError, match=match):
        FluxBalanceInteraction('fba', reactions={'r': reaction}).prepare()


def test_network_reads_a_reaction_tuple():
    """Test that a reaction tuple gives its bounds and the switches of the genes of its rule to the cell."""
    network = FluxBalanceInteraction('fba', reactions={'r': ({'A': -1.0}, -2.0, 3.0, 'g1 or g2')})
    assert network.get_values() == {'v_r': 0.0, 'lower_r': -2.0, 'upper_r': 3.0, 'g_g1': 1.0, 'g_g2': 1.0}
