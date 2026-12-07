"""Test the `_fair_food` module of `skcomplex.systems.economics.markets`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.markets import FairFoodSystem


def _fair_share(**kwargs):
    """Return the mean share of fair food over the last steps of a run."""
    trajectory = (
        FairFoodSystem(shape=(12, 12), **kwargs, random_state=0)
        .prepare()
        .simulate(
            until=25,
        )
    )
    return trajectory.get_values('fair_share')[-10:].mean()


def test_fair_food_ethics_price_and_influence():
    """The fair share rises with the ethics weight, falls with the premium, and rises with social influence."""
    base = _fair_share()
    assert _fair_share(ethics_weight=4.0) > base + 0.05
    assert _fair_share(premium=0.8) < base - 0.05
    assert _fair_share(social_weight=0.0) < base - 0.05


def test_fair_food_shopping_holds_the_premium():
    """Test that the shopping holds the premium, and a premium above every budget stops fair food after
    `set_params`.
    """
    system = FairFoodSystem(shape=(6, 6), random_state=0).prepare().system_
    assert system.get_params()['shopping__premium'] == 0.3
    trajectory = system.set_params(shopping__premium=100.0).prepare().simulate(until=3)
    assert trajectory.get_values('fair_share')[1:].max() == 0.0


def test_fair_food_rejects_a_negative_weight():
    """Test that a negative weight of the utility raises a validation error."""
    with pytest.raises(ValidationError, match='social_weight'):
        FairFoodSystem(social_weight=-1.0).prepare()


def test_fair_food_shopping_holds_the_budget_of_every_consumer():
    """Test that budgets below the price of fair food, set on the shopping, stop every consumer from buying it."""
    system = FairFoodSystem(shape=(6, 6), premium=0.5, random_state=0).prepare().system_
    assert system.get_params()['shopping__budget'].shape == (36,)
    trajectory = system.set_params(shopping__budget=np.full(36, 1.2)).prepare().simulate(until=3)
    assert trajectory.get_values('fair_share')[1:].max() == 0.0
