"""Test the `_diversity` module of `skcomplex.systems.economics.innovation`."""

import pytest

from skcomplex.systems.economics.innovation import (
    CreativePhaseTransitionSystem,
)

from ..conftest import _run


@pytest.mark.parametrize(('r', 'low'), [(2.0, True), (3.0, False)])
def test_creative_phase_transition_jumps_above_the_critical_rule_density(r, low):
    """Test that the final diversity stays low below the critical rule density and jumps to almost full above it."""
    diversity = _run(CreativePhaseTransitionSystem(x=0.1, r=r), 100, dt=1).get_values('system.x')[-1]
    assert (diversity < 0.2) if low else (diversity > 0.9)


def test_combination_holds_the_rule_density():
    """Test that the combination holds the rule density `r`.

    The diversity jumps once `r` above the critical density is set on it.
    """
    system = CreativePhaseTransitionSystem(x=0.1, r=2.0).prepare().system_
    assert system.get_params()['combination__r'] == 2.0
    assert _run(system.set_params(combination__r=5.0), 100, dt=1).get_values('system.x')[-1] > 0.9
