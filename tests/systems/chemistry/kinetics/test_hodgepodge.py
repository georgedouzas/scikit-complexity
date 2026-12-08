"""Test the `_hodgepodge` module of `skcomplex.systems.chemistry.kinetics`."""

import numpy as np

from skcomplex.systems.chemistry.kinetics import HodgepodgeSystem


def test_hodgepodge_stays_in_range():
    """Test that the hodgepodge machine keeps every level between healthy and ill, with waves of infection."""
    levels = HodgepodgeSystem(shape=(50, 50), random_state=0).prepare().simulate(horizon=100).get_values('cells.level')
    assert levels.min() >= 0
    assert levels.max() <= 100
    assert np.ptp(levels[-1]) > 50


def test_hodgepodge_keeps_waves():
    """Test that the default hodgepodge machine keeps travelling waves, with more than a tenth of the cells ill."""
    levels = HodgepodgeSystem(random_state=0).prepare().simulate(horizon=300).get_values('cells.level')
    assert (levels[-1] == 100).mean() > 0.1


def test_hodgepodge_passes_its_parameters_to_its_components():
    """Test that a model parameter changed with `set_params` changes the cells of the next `prepare`."""
    system = HodgepodgeSystem(shape=(10, 10), random_state=0).set_params(g=20.0)
    assert system.get_params()['g'] == 20.0
    assert system.prepare().system_.get_params()['infection__g'] == 20.0
