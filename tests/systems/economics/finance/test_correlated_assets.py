"""Test the `_correlated_assets` module of `skcomplex.systems.economics.finance`."""

import numpy as np
import pytest

from skcomplex.core.engine.solvers import SDESolver
from skcomplex.systems.economics.finance import (
    CorrelatedGeometricBrownianMotionSystem,
)

from ....conftest import _horizon


def test_correlated_geometric_brownian_motion_correlates_returns():
    """Test that the log returns per frame of the two assets have the sample correlation 0.7 within 0.05."""
    system = CorrelatedGeometricBrownianMotionSystem(rho=0.7, solver=SDESolver(dt=1e-3), random_state=0)
    trajectory = system.prepare().simulate(horizon=_horizon(100, 0.01))
    first, second = (np.diff(np.log(trajectory.get_values(f'{label}.price'))) for label in ('first', 'second'))
    assert first.size == 10_000
    assert np.corrcoef(first, second)[0, 1] == pytest.approx(0.7, abs=0.05)
