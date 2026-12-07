"""Test the `_arbitrage` module of `skcomplex.systems.economics.finance`."""

import numpy as np
import pytest

from skcomplex.systems.economics.finance import (
    ArbitrageTradersSystem,
)

from ..conftest import _run


@pytest.mark.parametrize(('E', 'shift'), [(0.0, 0.0), (0.5, 1.0)])
def test_arbitrage_traders_drift_only_with_an_arbitrage_opportunity(E, shift):
    """Test that the good diffuses in place without arbitrage and drifts by `D E t^2` with it."""
    density = _run(ArbitrageTradersSystem(E=E), 2.0, dt=0.1).get_values('market.rho')[-1]
    positions = (np.arange(200) + 0.5) * 0.1 - 10
    assert (density * positions).sum() / density.sum() == pytest.approx(shift, abs=1e-3)


def test_arbitrage_transport_holds_the_field_strength():
    """Test that the transport holds `E`, and an arbitrage opportunity set on the built system moves the good."""
    system = ArbitrageTradersSystem(E=0.0).prepare().system_
    assert system.get_params()['transport__E'] == 0.0
    density = _run(system.set_params(transport__E=0.5), 2.0, dt=0.1).get_values('market.rho')[-1]
    positions = (np.arange(200) + 0.5) * 0.1 - 10
    assert (density * positions).sum() / density.sum() == pytest.approx(1.0, abs=1e-3)
