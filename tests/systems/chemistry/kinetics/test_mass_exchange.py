"""Test the `_mass_exchange` module of `skcomplex.systems.chemistry.kinetics`."""

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.chemistry.kinetics import MassExchangeInteraction

from ....conftest import _horizon


def test_state_follows_a_moving_goal():
    """Test that a mass exchange towards the goal `t` follows `t - time (1 - exp(-t / time))`."""
    system = System(
        elements=[Element('cell', values={'x': 0.0})],
        interactions=[MassExchangeInteraction('relaxation', target='cell', goal=lambda s: s.t, time=2.0)],
        solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
    )
    trajectory = system.prepare().simulate(horizon=_horizon(3, 0.5))
    expected = trajectory.times - 2.0 * (1 - np.exp(-trajectory.times / 2.0))
    np.testing.assert_allclose(trajectory.get_values('cell.x'), expected, rtol=1e-7, atol=1e-9)


def test_check_rejects_a_goal_that_is_not_a_function():
    """Test that `check` rejects a goal that is neither callable nor a number."""
    with pytest.raises(ValidationError, match='goal'):
        MassExchangeInteraction('relaxation', target='cell', goal='zero').prepare()


def test_params_are_read_by_the_functions_and_listed_by_name():
    """Test that a function reads an entry of `params` as `s.<name>`, which the system sets by its nested name."""
    relaxation = MassExchangeInteraction(
        'relaxation',
        target='cell',
        goal=1.0,
        time=lambda s: 1 / s.F,
        params={'F': 2.0},
    )
    system = System(elements=[Element('cell', values={'x': 0.0})], interactions=[relaxation])
    assert system.get_params()['relaxation__F'] == 2.0
    trajectory = system.set_params(relaxation__F=4.0).prepare().simulate(horizon=_horizon(0.5, 0.5))
    assert np.isclose(trajectory.get_values('cell.x')[-1], 1 - np.exp(-2.0), rtol=1e-3)
