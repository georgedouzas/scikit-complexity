"""Test the `_growth` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np
import pytest

from skcomplex.core.systems import System
from skcomplex.systems.economics.macroeconomics import (
    EconomyElement,
    MultiplierAcceleratorSystem,
    SolowGrowthInteraction,
)

from ....conftest import _horizon


@pytest.mark.parametrize('cv', [0.6, 1.2])
def test_multiplier_accelerator_stability(cv):
    """Test that the cycle damps when `c v < 1` and grows when `c v > 1`."""
    income = MultiplierAcceleratorSystem(v=cv / 0.8).prepare().simulate(horizon=60).get_values('economy.Y')
    deviation = np.abs(income - 100.0)
    assert (deviation[-10:].max() > deviation[:10].max()) == (cv > 1)


def test_solow_reaches_steady_state():
    """Test that Solow capital approaches `(s / delta) ** (1 / (1 - alpha))`."""
    s, alpha, delta = 0.3, 0.4, 0.1
    system = System(
        elements=[EconomyElement('country', k=1.0)],
        interactions=[SolowGrowthInteraction('solow', target='country', s=s, alpha=alpha, delta=delta)],
    )
    capital = system.prepare().simulate(horizon=_horizon(300, 10)).get_values('country.k')[-1]
    assert capital == pytest.approx((s / delta) ** (1 / (1 - alpha)), rel=1e-3)


def test_multiplier_accelerator_starts_from_the_previous_income():
    """Test that the first step reads the income of the previous period, `c (1 + v) Y_0 - c v Y_{-1} + G`."""
    system = MultiplierAcceleratorSystem(income=110.0, previous=90.0, c=0.8, v=1.5, G=20.0)
    income = system.prepare().simulate(horizon=1).get_values('economy.Y')
    assert income[1] == pytest.approx(0.8 * 2.5 * 110.0 - 0.8 * 1.5 * 90.0 + 20.0)
