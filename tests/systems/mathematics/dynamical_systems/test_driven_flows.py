"""Test the `_driven_flows` module of `skcomplex.systems.mathematics.dynamical_systems`."""

import numpy as np
import pytest

from skcomplex.systems.mathematics.dynamical_systems import (
    OUDrivenRosslerSystem,
)

from ....conftest import _horizon


@pytest.mark.slow
def test_ou_driven_rossler_control_has_the_stationary_variance():
    """Test that the control is an Ornstein-Uhlenbeck process of stationary variance.

    The variance is rho^2 / (2 tau), and the flow stays bounded.
    """
    trajectory = OUDrivenRosslerSystem(tau=1.0, rho=0.2, random_state=0).prepare().simulate(horizon=_horizon(2000, 0.1))
    assert trajectory.get_values('rossler.eta').var() == pytest.approx(0.2**2 / 2, rel=0.1)
    assert np.abs(trajectory.get_values('rossler.x')).max() < 20
