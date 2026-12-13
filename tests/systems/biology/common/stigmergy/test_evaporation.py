"""Test the `_evaporation` module of `skcomplex.systems.biology.common.stigmergy`."""

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.stigmergy import EvaporationInteraction

from .....conftest import _horizon


def test_evaporation_decays_every_cell_at_its_rate():
    """Test that the mark of every cell of a field decays exponentially at the rate of the evaporation."""
    marks = Element('marks', values={'level': np.array([1.0, 2.0, 3.0, 4.0])}, space=LatticeSpace((4,)))
    evaporation = EvaporationInteraction('evaporation', target='marks', state='level', evaporation=0.5)
    system = System(elements=[marks], interactions=[evaporation])
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.001))
    expected = np.array([1.0, 2.0, 3.0, 4.0]) * np.exp(-0.5)
    np.testing.assert_allclose(np.asarray(trajectory.get_values('marks.level'))[-1], expected, rtol=1e-3)


def test_evaporation_follows_its_rate_after_set_params():
    """Test that the rate of evaporation is a parameter of the system that `set_params` changes."""
    system = System(
        elements=[Element('marks', values={'level': 1.0})],
        interactions=[EvaporationInteraction('evaporation', target='marks', state='level')],
    )
    system.set_params(evaporation__evaporation=2.0)
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.001))
    np.testing.assert_allclose(float(trajectory.get_values('marks.level')[-1]), np.exp(-2.0), rtol=1e-3)


def test_evaporation_rejects_a_negative_rate():
    """Test that the rate of evaporation cannot be negative."""
    evaporation = EvaporationInteraction('evaporation', target='marks', evaporation=-1.0)
    system = System(elements=[Element('marks', values={'level': 1.0})], interactions=[evaporation])
    with pytest.raises(ValidationError, match='evaporation'):
        system.prepare()
