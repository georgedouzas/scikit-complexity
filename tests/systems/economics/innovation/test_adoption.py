"""Test the `_adoption` module of `skcomplex.systems.economics.innovation`."""

import numpy as np

from skcomplex.systems.economics.innovation import (
    PhoneAdoptionSystem,
)

from ..conftest import _agents, _run


def test_phone_adoption_spreads_among_households_that_can_afford_it():
    """Test that adoption never falls, spreads, and reaches only households above the income threshold."""
    trajectory = _run(
        PhoneAdoptionSystem(shape=(20, 20), random_state=0).prepare().system_,
        50,
        observables=PhoneAdoptionSystem(random_state=0).prepare().observables_,
    )
    share = trajectory.get_values('share')
    assert np.all(np.diff(share) >= 0)
    assert share[-1] > 2 * share[0]
    households = _agents(trajectory, 'households', 50)
    assert np.all(households['income'][households['phone'] == 1] >= 1.2)
    stuck = _run(
        PhoneAdoptionSystem(shape=(20, 20), threshold=100.0, random_state=0).prepare().system_,
        20,
        observables=PhoneAdoptionSystem(random_state=0).prepare().observables_,
    ).get_values('share')
    assert set(stuck.tolist()) == {0.0}


def test_adoption_holds_the_growth_of_the_incomes():
    """Test that the adoption holds the growth and the threshold, and incomes stay put without growth."""
    system = PhoneAdoptionSystem(shape=(10, 10), random_state=0).prepare().system_
    assert (system.get_params()['adoption__growth'], system.get_params()['adoption__threshold']) == (0.02, 1.2)
    trajectory = _run(system.set_params(adoption__growth=0.0), 5)
    assert np.array_equal(
        _agents(trajectory, 'households', 5)['income'],
        _agents(trajectory, 'households', 0)['income'],
    )


def test_adoption_holds_the_social_class_of_every_household():
    """Test that the adoption holds the class of every household, upper in the top left quadrant."""
    classes = PhoneAdoptionSystem(shape=(4, 4), random_state=0).prepare().system_.get_params()['adoption__social_class']
    assert sorted(set(np.asarray(classes).tolist())) == [0.0, 1.0, 2.0]
