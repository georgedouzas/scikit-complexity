"""Test the `_mark0` module of `skcomplex.systems.economics.macroeconomics`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.macroeconomics import Mark0System

from ..conftest import _run


def test_mark0_settles_at_full_employment_without_a_shock():
    """Test that the baseline of Table 1 is in the full employment phase, with few bankruptcies."""
    trajectory = _run(Mark0System(random_state=0), 300)
    assert trajectory.get_values('economy.unemployment')[-50:].mean() < 0.05
    assert trajectory.get_values('economy.bankruptcies')[-100:].sum() < 0.05 * 500 * 100


def test_mark0_strong_shock_tips_into_a_recession_that_easy_credit_prevents():
    """Test the L shape of a strong long demand shock without policy and the recovery with adaptive credit."""
    shock = {'shock_length': 9, 'dc': 0.5}
    recession = _run(Mark0System(**shock, random_state=0), 250).get_values('economy.unemployment')
    assert recession[200:].mean() > 0.5
    helped = _run(Mark0System(**shock, credit='adaptive', random_state=0), 250)
    assert helped.get_values('economy.unemployment')[200:].mean() < 0.1
    assert np.sum(helped.get_values('economy.bankruptcies')[100:110]) == 0


def test_mark0_system_rejects_an_unknown_credit():
    """Test that an unknown credit fails at prepare, naming the system and the parameter."""
    with pytest.raises(ValidationError, match="credit of the system 'model'"):
        Mark0System(credit='unlimited', label='model', random_state=0).prepare()
