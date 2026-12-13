"""Test the `_chemotaxis` module of `skcomplex.systems.physics.active_matter`."""

import numpy as np
import pytest

from skcomplex.core.errors import SolverError
from skcomplex.systems.physics.active_matter import KellerSegelSystem

from ....conftest import _horizon


def test_keller_segel_collapses_above_the_chemotactic_threshold():
    """Test that cells collapse in finite time only above the chemotactic threshold.

    Below the threshold the cells spread out and conserve their number.
    """
    trajectory = (
        KellerSegelSystem(shape=(32, 32), length=32.0, chi=0.5, random_state=0)
        .prepare()
        .simulate(horizon=_horizon(20, 5))
    )
    rho = trajectory.get_lattice('colony.rho')
    np.testing.assert_allclose(rho.sum(axis=(1, 2)), rho[0].sum())
    assert np.ptp(rho[-1]) < 0.1 * np.ptp(rho[0])
    with pytest.raises(SolverError, match='blows up'):
        KellerSegelSystem(shape=(32, 32), length=32.0, chi=5.0, random_state=0).prepare().simulate(
            horizon=_horizon(20, 5),
        )
