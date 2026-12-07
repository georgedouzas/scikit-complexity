"""Test the `_perishables` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest
from scipy.optimize import brentq

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.markets import PerishableGoodsDuopolySystem


def _asymmetry_at_mean_field(temperature, control):
    """Return the stable asymmetry of the mean-field equation (4.48) of the perishable goods system."""

    def drift(m):
        return temperature * np.log((1 - m) / (1 + m)) + 1 / (1 + control / (1 + m)) - 1 / (1 + control / (1 - m))

    return brentq(drift, 1e-6, 1 - 1e-12)


@pytest.mark.parametrize('ratio', [0.5, 2.0])
def test_perishable_goods_duopoly_symmetry_breaking(ratio):
    """Test that one shop takes most customers below T_c = R / (1 + R)^2 and that both shops share them above it."""
    control = 1.0
    critical = control / (1 + control) ** 2
    system = (
        PerishableGoodsDuopolySystem(
            n_customers=200,
            stock=0.5,
            tau_a=1.0,
            temperature=ratio * critical,
            random_state=0,
        )
        .prepare()
        .system_
    )
    asymmetry = np.abs(
        system.set_params(random_state=0)
        .prepare()
        .simulate(
            until=300,
        )
        .get_values('m')[-50:],
    ).mean()
    if ratio < 1:
        assert asymmetry == pytest.approx(_asymmetry_at_mean_field(ratio * critical, control), abs=0.1)
    else:
        assert asymmetry < 0.05


def test_perishable_goods_duopoly_reads_the_temperature_of_the_choice():
    """Test that the asymmetry of the customers reads the temperature of the choice, before and after `set_params`."""
    system = PerishableGoodsDuopolySystem(n_customers=50, temperature=0.1, random_state=0).prepare().system_
    for temperature in (0.1, 0.01):
        trajectory = system.set_params(choice__temperature=temperature).prepare().simulate(until=1)
        customers = trajectory.get_agents('customers', 0).values
        expected = np.mean(np.tanh((customers['s1'] - customers['s2']) / (2 * temperature)))
        assert trajectory.get_values('m')[0] == pytest.approx(expected)


def test_perishable_goods_duopoly_rejects_a_temperature_that_is_not_positive():
    """Test that the system rejects a temperature that is not positive."""
    with pytest.raises(ValidationError, match='temperature'):
        PerishableGoodsDuopolySystem(temperature=0.0).prepare()
