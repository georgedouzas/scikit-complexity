"""Test the `_regrowth` module of `skcomplex.systems.economics.common.resources`."""

import numpy as np

from skcomplex.core.components.elements import Element
from skcomplex.core.systems import System
from skcomplex.core.types import AnyArray
from skcomplex.systems.economics.common.resources import RegrowthInteraction


def _levels(*, relative: bool) -> AnyArray:
    """Return the levels of two stocks over three steps of regrowth, one row per frame."""
    return _run(
        RegrowthInteraction('regrowth', target='stocks', state='level', capacity=4.0, growth=1.5, relative=relative),
    )


def _run(regrowth: RegrowthInteraction) -> AnyArray:
    """Return the levels of two stocks over three steps of a regrowth, one row per frame."""
    stocks = Element('stocks', values={'level': [0.0, 3.0]}, n_members=2)
    system = System(elements=[stocks], interactions=[regrowth], random_state=0)
    trajectory = system.prepare().simulate(horizon=3)
    return np.array([trajectory.get_agents('stocks', frame).values['level'] for frame in range(4)])


def test_regrowth_adds_an_amount_up_to_the_capacity():
    """Test that an absolute regrowth adds its amount every step and stops at the capacity."""
    levels = _levels(relative=False)
    np.testing.assert_allclose(levels[:, 0], [0.0, 1.5, 3.0, 4.0])
    np.testing.assert_allclose(levels[:, 1], [3.0, 4.0, 4.0, 4.0])


def test_relative_regrowth_adds_a_share_of_the_capacity():
    """Test that a relative regrowth adds its share of the capacity every step."""
    np.testing.assert_allclose(_levels(relative=True)[:, 0], [0.0, 4.0, 4.0, 4.0])


def test_regrowth_holds_the_capacity_of_every_agent():
    """Test that the regrowth stops every agent at its own capacity, also after `set_params`."""
    regrowth = RegrowthInteraction('regrowth', target='stocks', state='level', capacity=[2.0, 5.0], growth=1.5)
    np.testing.assert_allclose(_run(regrowth)[-1], [2.0, 5.0])
    np.testing.assert_allclose(_run(regrowth.set_params(capacity=[1.0, 3.5]))[-1], [1.0, 3.5])
