"""Test the `_as_fast_as_possible` module of `skcomplex.core.engine.runtime`."""

from skcomplex.core.engine.runtime import AsFastAsPossibleClock


def test_as_fast_as_possible_clock_never_waits(wall_clock):
    """Test that the default clock never sleeps and has only the estimator methods."""
    clock = AsFastAsPossibleClock().prepare()
    clock.apply(1e6)
    assert wall_clock[0] == 0.0
    assert not hasattr(clock, 'start')
    assert not hasattr(clock, 'wait')
