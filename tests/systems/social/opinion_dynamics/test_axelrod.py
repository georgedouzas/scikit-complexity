"""Test the `_axelrod` module of `skcomplex.systems.social.opinion_dynamics`."""

import numpy as np

from skcomplex.systems.social.opinion_dynamics import (
    AxelrodSystem,
    cultural_traits,
    culture_observables,
    largest_region,
)

from ..conftest import _run, _values


def test_axelrod_order_disorder_transition():
    """For few traits one culture spans most of the lattice, and for many traits small regions freeze."""
    regions = {}
    for traits in (2, 50):
        system = AxelrodSystem(shape=(8, 8), features=3, traits=traits, random_state=0).prepare().system_
        trajectory = (
            system.set_params(random_state=0, observables=culture_observables(8, 8)).prepare().simulate(horizon=300)
        )
        regions[traits] = trajectory.get_values('largest_region')[-1]
    assert regions[2] > 0.5
    assert regions[50] < 0.1


def test_axelrod_helpers():
    """Culture codes decode into base-`q` digits, and regions are connected cells of one culture."""
    assert cultural_traits(2 + 3 * 5, 2, 5).tolist() == [2, 3]
    assert largest_region([(0, 0), (1, 0), (0, 1), (1, 1)], [4, 7, 7, 4], 2, 2) == 0.25


def test_axelrod_influence_holds_the_features_and_traits():
    """Test that the influence holds `F` and `q`, and one feature, which never overlaps when it differs, freezes
    all.
    """
    system = AxelrodSystem(shape=(5, 5), random_state=0).prepare().system_
    assert (system.get_params()['influence__features'], system.get_params()['influence__traits']) == (5, 10)
    system.elements[0].set_params(culture=np.arange(25.0) % 10)
    trajectory = _run(system.set_params(influence__features=1), 5)
    assert np.array_equal(_values(trajectory, 'villages', 'culture'), np.arange(25.0) % 10)
