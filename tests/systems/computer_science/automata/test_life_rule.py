"""Test the `_life_rule` module of `skcomplex.systems.computer_science.automata`."""

import time

import numpy as np
import pytest

from skcomplex.systems.computer_science.automata import GameOfLifeSystem, LifeRuleInteraction


@pytest.mark.benchmark
def test_life_rule_runs_a_large_board_in_real_time():
    """Test that a 1000 x 1000 Game of Life runs as one fused lookup at more than 30 steps per second."""
    system = GameOfLifeSystem(shape=(1000, 1000), random_state=0).prepare()
    system.simulate(horizon=np.arange(3.0))
    start = time.perf_counter()
    system.simulate(horizon=np.arange(91.0))
    assert 90 / (time.perf_counter() - start) >= 30.0
    (rule,) = system.system_._problem.lattice
    assert (rule.lookup.kind, rule.fused) == ('outer', True)


def test_life_rule_shows_its_label_in_the_equations():
    """Test that the equations name the rule by the label of its interaction."""
    equations = GameOfLifeSystem(shape=(10, 10), random_state=0).prepare().equations_
    assert equations == {'cells.alive[i]': "rule(neighbors(cells.alive, kind='each'))"}


def test_life_rule_keeps_its_counts():
    """Test that the rule keeps the numbers of neighbours that bring cells to life and keep them alive."""
    rule = LifeRuleInteraction('rule', born=(3, 6), survive=(2, 3))
    assert (rule.born, rule.survive) == ((3, 6), (2, 3))
