"""Test the `_purchasing_power` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np
import pytest

from skcomplex.systems.economics.macroeconomics import CategorizedPurchasingPowerSystem
from skcomplex.systems.economics.macroeconomics._purchasing_power import A_MATRIX, B_MATRIX, C_MATRIX, D_MATRIX

from ..conftest import _run


def _indices(feedback):
    """Return the indices of the sectors after a step policy on the luxury sector."""
    trajectory = _run(CategorizedPurchasingPowerSystem(feedback=feedback), 30.0, 0.05)
    return [trajectory.get_values(f'economy.y{i}') for i in (1, 2, 3)]


def test_categorized_purchasing_power_feedback_keeps_policies_in_their_sector():
    """Test that with feedback only the luxury index moves, to the steady state of its decoupled system."""
    basic, desired, luxury = _indices(feedback=True)
    assert np.abs(basic).max() < 1e-8
    assert np.abs(desired).max() < 1e-8
    A, B, C, D = (np.asarray(matrix) for matrix in (A_MATRIX, B_MATRIX, C_MATRIX, D_MATRIX))
    assert luxury[-1] == pytest.approx(C[2] @ np.linalg.solve(-A, B[:, 2]) + D[2, 2], rel=2e-3)


def test_categorized_purchasing_power_without_feedback_spills_over():
    """Test that without feedback a policy of the luxury sector moves the basic and desired indices too."""
    basic, desired, _ = _indices(feedback=False)
    assert np.abs(basic).max() > 0.1
    assert np.abs(desired).max() > 0.1


def test_categorized_purchasing_power_holds_the_policies_on_the_dynamics():
    """Test that the dynamics hold the policies, and moving the luxury policy to the basic sector moves its index."""
    system = CategorizedPurchasingPowerSystem().prepare()
    assert system.system_.get_params()['dynamics__policy3'] == 1.0
    system.system_.set_params(dynamics__policy1=1.0, dynamics__policy3=0.0)
    trajectory = _run(system.system_, 5.0, 0.05, observables=system.observables_)
    assert np.abs(trajectory.get_values('economy.y1')).max() > 0.1
    assert np.abs(trajectory.get_values('economy.y3')).max() < 1e-8
