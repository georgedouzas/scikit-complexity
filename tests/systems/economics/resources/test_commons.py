"""Test the `_commons` module of `skcomplex.systems.economics.resources`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.resources import TragedyOfTheCommonsSystem


def test_commons_collapse():
    """Test that an unregulated meadow with too many herders falls below a tenth of its grass and the herd shrinks."""
    trajectory = TragedyOfTheCommonsSystem(random_state=0).prepare().simulate(horizon=60)
    capacity = trajectory.get_values('grass')[0]
    collapse = int(np.argmax(trajectory.get_values('grass') < 0.1 * capacity))
    assert trajectory.get_values('grass')[collapse] < 0.1 * capacity
    herd = trajectory.get_values('herd')
    assert herd[collapse:].min() < 0.5 * herd[: collapse + 1].max()


def test_regulated_commons_keeps_its_grass():
    """Test that a regulator with an adaptive quota keeps the grass above a tenth of its capacity."""
    trajectory = TragedyOfTheCommonsSystem(quota=2.0, random_state=0).prepare().simulate(horizon=60)
    assert trajectory.get_values('grass').min() > 0.1 * trajectory.get_values('grass')[0]
    assert np.diff(trajectory.get_values('quota')).any()


def test_investment_holds_the_upkeep_and_the_newborn_energy():
    """Test that the purchase of cows holds `upkeep` and `newborn`, and a huge upkeep stops the purchase."""
    system = TragedyOfTheCommonsSystem(n_herders=4, shape=(6, 6), random_state=0).prepare().system_
    params = system.get_params()
    assert (params['investment__upkeep'], params['investment__newborn']) == (0.3, 4.0)
    herd = system.set_params(investment__upkeep=1e9).prepare().simulate(horizon=5).get_values('herd')
    assert herd.max() == herd[0]


def test_commons_rejects_a_negative_upkeep():
    """Test that a negative upkeep raises a validation error."""
    with pytest.raises(ValidationError, match='upkeep'):
        TragedyOfTheCommonsSystem(upkeep=-1.0).prepare()


def test_commons_regrowth_holds_the_capacity_of_every_pasture():
    """Test that the regrowth holds the capacity of every pasture, which bounds the grass after `set_params`."""
    system = TragedyOfTheCommonsSystem(n_herders=2, shape=(4, 4), random_state=0).prepare().system_
    assert system.get_params()['regulator__capacity'] == 'regrowth.capacity'
    trajectory = system.set_params(regrowth__capacity=np.full(16, 0.5)).prepare().simulate(horizon=5)
    assert trajectory.get_agents('meadow', 5).values['grass'].max() <= 0.5
