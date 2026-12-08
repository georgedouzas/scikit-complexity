"""Test the `_decisions` module of `skcomplex.systems.biology.collective_behaviour`."""

import numpy as np
import pytest

from skcomplex.systems.biology.collective_behaviour import BinaryAntDecisionSystem, RatsSystem


def test_binary_ant_decision_breaks_symmetry():
    """Test that ants pick one branch in most stochastic runs, while the deterministic mode stays symmetric."""
    shares = []
    for seed in range(5):
        state = (
            BinaryAntDecisionSystem()
            .prepare()
            .system_.set_params(random_state=seed)
            .prepare()
            .simulate(horizon=np.arange(101) * 10.0)
            .states[-1]
        )
        shares.append(state.max() / state.sum())
    assert sum(share > 0.75 for share in shares) >= 4
    state = (
        BinaryAntDecisionSystem(mode='rate')
        .prepare()
        .system_.prepare()
        .simulate(horizon=np.arange(101) * 10.0)
        .states[-1]
    )
    assert state[0] == pytest.approx(state[1])


def test_rats_phase_transition():
    """Test that nervousness dies out below the transition and settles at `1 - calming / contagion` above it."""
    below = (
        RatsSystem(spontaneous=0.0, contagion=0.5, mode='rate')
        .prepare()
        .system_.prepare()
        .simulate(horizon=np.arange(51.0))
        .states[-1]
    )
    above = (
        RatsSystem(spontaneous=0.0, contagion=2.0, mode='rate')
        .prepare()
        .system_.prepare()
        .simulate(horizon=np.arange(51.0))
        .states[-1]
    )
    assert below[1] < 0.1
    assert above[1] / above.sum() == pytest.approx(0.5, rel=1e-3)
