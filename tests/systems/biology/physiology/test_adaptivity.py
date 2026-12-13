"""Test the `_adaptivity` module of `skcomplex.systems.biology.physiology`."""

import pytest

from skcomplex.systems.biology.physiology import (
    AdaptiveResponseCostsSystem,
)

from ....conftest import _horizon


@pytest.mark.slow
def test_adaptive_response_costs_fall_with_adaptivity():
    """Test that adaptive response costs less than stimulus-response, avoiding repairs, and anticipation less still."""
    totals, repairs = {}, {}
    for strategy in ('stimulus-response', 'adaptive', 'anticipatory'):
        trajectory = AdaptiveResponseCostsSystem(strategy=strategy).prepare().simulate(horizon=_horizon(200, 0.1))
        costs = [
            trajectory.get_values(f'organism.{kind}_cost')[-1] for kind in ('response', 'restore', 'repair', 'prepare')
        ]
        totals[strategy], repairs[strategy] = sum(costs), costs[2]
    assert totals['stimulus-response'] > totals['adaptive'] > totals['anticipatory']
    assert repairs['adaptive'] < 0.01 * repairs['stimulus-response']
