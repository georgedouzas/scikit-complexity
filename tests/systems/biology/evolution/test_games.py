"""Test the `_games` module of `skcomplex.systems.biology.evolution`."""

import numpy as np
import pytest

from skcomplex.systems.biology.evolution import ReplicatorDynamicsSystem, RockPaperScissorsSystem

from ..conftest import _run_until
from .conftest import PRECISE


def test_hawks_and_doves_settle_at_share_v_over_c():
    """Test that hawks settle at the share `V / C` when fights cost more than the resource is worth."""
    trajectory = _run_until(ReplicatorDynamicsSystem(V=2.0, C=3.0), 50, dt=1.0, solver=PRECISE)
    assert trajectory.get_values('population.x')[-1][0] == pytest.approx(2 / 3, abs=1e-4)
    assert trajectory.get_values('population.x')[-1].sum() == pytest.approx(1)


def test_replicator_rock_paper_scissors_conserves_product():
    """Test that rock, paper, and scissors keep the simplex and the product of shares.

    The three strategies are members of a group.
    """
    game = ((0, -1, 1), (1, 0, -1), (-1, 1, 0))
    system = ReplicatorDynamicsSystem(x=[0.5, 0.3, 0.2], payoff=game).prepare().system_
    assert system.elements[0].n_members == 3
    trajectory = _run_until(system, 100, dt=0.5, solver=PRECISE)
    shares = trajectory.get_values('population.x')
    assert np.abs(shares.sum(axis=1) - 1).max() < 1e-10
    assert np.abs(np.prod(shares, axis=1) - 0.03).max() < 1e-6


def test_rock_paper_scissors_lattice_keeps_three_strategies():
    """Test that cyclic invasion on a lattice keeps the three strategies at about a third each."""
    trajectory = _run_until(RockPaperScissorsSystem(shape=(40, 40), random_state=0), 30, dt=1, random_state=0)
    final = trajectory.get_values('lattice.strategy')[-1]
    shares = np.bincount(final.astype(int), minlength=3) / final.size
    assert shares.min() > 0.1
    assert not np.array_equal(final, trajectory.get_values('lattice.strategy')[0])
