"""Test the `_barter` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.systems.economics.markets import BarterSystem, contract_curve


@pytest.mark.parametrize(
    ('chocolate', 'cigarettes', 'weights'),
    [((9.0, 1.0), (2.0, 8.0), (0.6, 0.3)), ((5.0, 5.0), (1.0, 9.0), (0.2, 0.7)), ((2.0, 6.0), (7.0, 3.0), (0.5, 0.5))],
)
def test_barter_reaches_the_contract_curve(chocolate, cigarettes, weights):
    """Test that Edgeworth barter ends on the contract curve within 2% of the total endowment."""
    simulation = (
        BarterSystem(chocolate=chocolate, cigarettes=cigarettes, weights=weights, random_state=0)
        .prepare()
        .simulate(horizon=5)
    )
    final = simulation.get_agents('barterers', 5).values
    expected = contract_curve(final['chocolate'][0], *weights, sum(chocolate), sum(cigarettes))
    assert abs(final['cigarettes'][0] - expected) < 0.02 * sum(cigarettes)
    assert final['chocolate'].sum() == pytest.approx(sum(chocolate))
    assert simulation.get_values('exchange.volume')[-1] == 0


def test_red_cross_barter_settles_on_one_price():
    """Test that the prices of the barter among many prisoners converge."""
    trajectory = BarterSystem(n_barterers=100, random_state=0).prepare().simulate(horizon=20)
    dispersion = trajectory.get_values('exchange.dispersion')
    assert np.nanmean(dispersion[-5:]) < 0.1 * dispersion[1]


def test_barter_needs_two_barterers():
    """Test that barter rejects a single barterer."""
    with pytest.raises(ValueError, match='at least two'):
        BarterSystem(n_barterers=1, random_state=0).prepare().simulate()


def test_barter_holds_the_weights_on_the_exchange():
    """Test that the weights are parameters of the exchange, whose contract curve the barter reaches after a change."""
    system = BarterSystem(random_state=0).prepare().system_
    system.set_params(exchange__first_weight=[0.2, 0.7], exchange__second_weight=[0.8, 0.3])
    final = system.prepare().simulate(horizon=5).get_agents('barterers', 5).values
    expected = contract_curve(final['chocolate'][0], 0.2, 0.7, 10.0, 10.0)
    assert abs(final['cigarettes'][0] - expected) < 0.2


def test_barter_utility_reads_the_weights_of_every_barterer():
    """Test that the mean utility reads the weights per barterer of the exchange, also after `set_params`."""
    system = BarterSystem(chocolate=(4.0, 1.0), cigarettes=(1.0, 4.0), weights=(1.0, 0.0), random_state=0)
    assert system.prepare().simulate(horizon=0).get_values('utility')[0] == pytest.approx(np.log(4.0))
    system.system_.set_params(exchange__first_weight=[0.0, 0.0], exchange__second_weight=[1.0, 1.0])
    trajectory = system.system_.prepare().simulate(horizon=0)
    assert trajectory.get_values('utility')[0] == pytest.approx(np.log(4.0) / 2)
