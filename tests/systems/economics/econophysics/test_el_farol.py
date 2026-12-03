"""Test the `_el_farol` module of `skcomplex.systems.economics.econophysics`."""

import numpy as np

from skcomplex.systems.economics.econophysics import (
    ElFarolSystem,
)


def test_el_farol_attendance_near_capacity():
    """With 100 patrons and capacity 60, the mean attendance after the transient lies within 5 of 60."""
    system = ElFarolSystem(n_agents=100, capacity=60, random_state=0).prepare().system_
    attendance = (
        system.set_params(random_state=0)
        .prepare()
        .simulate(
            until=500,
        )
    )
    assert abs(np.mean(attendance.get_values('attendance')[100:]) - 60) < 5


def test_el_farol_choice_holds_the_capacity():
    """Test that the choice holds the capacity, and that a bar of no capacity stays empty after `set_params`."""
    system = ElFarolSystem(n_agents=50, random_state=0).prepare().system_
    assert system.get_params()['choice__capacity'] == 60.0
    trajectory = system.set_params(choice__capacity=-1.0, random_state=0).prepare().simulate(until=5)
    assert trajectory.get_values('attendance')[1:].max() == 0
