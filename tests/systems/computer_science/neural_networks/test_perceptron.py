"""Test the `_perceptron` module of `skcomplex.systems.computer_science.neural_networks`."""

import itertools
from typing import Annotated

import numpy as np
import pytest
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from skcomplex.core.components.elements import Element
from skcomplex.core.errors import RoleElementError, ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import System
from skcomplex.systems.computer_science.neural_networks import (
    PerceptronSatisfiabilitySystem,
    SatisfiabilityInteraction,
)

STEPS = 26


def _satisfiable_shares(n_weights: int) -> np.ndarray:
    """Return the share of 20 seeds that are satisfiable at every number of patterns."""
    seeds = {'random_state': list(range(20))}
    scoring = {'satisfiable': lambda trajectory: trajectory.get_values('decide.satisfiable')}
    result = sweep(
        PerceptronSatisfiabilitySystem(n_weights=n_weights, random_state=0),
        seeds,
        scoring=scoring,
        horizon=STEPS,
    )
    return result['score_satisfiable'].mean(axis=0)


@pytest.mark.extra('algebra')
@pytest.mark.parametrize('n_weights', [15, 21])
def test_perceptron_satisfiability_satisfiable_fraction(n_weights: int) -> None:
    """Test that the share of satisfiable seeds falls from above 0.9 at the load 0.5 to below 0.1 at the load 1.2."""
    shares = _satisfiable_shares(n_weights)
    assert shares[round(0.5 * n_weights)] > 0.9
    assert shares[round(1.2 * n_weights)] < 0.1


@pytest.mark.extra('algebra')
def test_perceptron_satisfiability_even_weights() -> None:
    """Test that an even number of weights, whose patterns can tie, is refused."""
    with pytest.raises(ValidationError, match='n_weights'):
        PerceptronSatisfiabilitySystem(n_weights=20, random_state=0).prepare()


class WeightElement(Element):
    """Member with a Boolean weight."""

    def __init__(
        self,
        label: str,
        active: Annotated[float, FiniteEnumeratedSet([0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.active = active


def test_prepare_compiler_real_state() -> None:
    """Test that a state that is not Boolean is reported by the role domain check with the role and the state."""
    group = Element('weights', values={'active': np.zeros(3)}, n_members=3)
    decide = SatisfiabilityInteraction('decide', target='weights', state='active', clauses=[(1,)])
    system = System(elements=[group], interactions=[decide])
    with pytest.raises(RoleElementError, match='active'):
        system.prepare().simulate(horizon=1)


def _pattern_constraint(pattern: np.ndarray, output: int) -> tuple[tuple[int, ...], int, str]:
    """Return the constraint that at least a majority of the literals `w_i = output * pattern_i` hold."""
    literals = tuple(int(sign * index) for index, sign in enumerate(pattern * output, start=1))
    return literals, (len(pattern) + 1) // 2, 'at-least'


def _perceptron(size: int, count: int, seed: int) -> tuple[System, np.ndarray, np.ndarray]:
    """Return a perceptron of Boolean weights that reveals random patterns, with the patterns and outputs."""
    rng = np.random.default_rng(seed)
    patterns = rng.choice([-1, 1], (count, size))
    outputs = rng.choice([-1, 1], count)
    constraints = [_pattern_constraint(pattern, int(output)) for pattern, output in zip(patterns, outputs, strict=True)]
    group = WeightElement('weights', n_members=size)
    decide = SatisfiabilityInteraction('decide', target='weights', state='active', cardinalities=constraints)
    return System(elements=[group], interactions=[decide]), patterns, outputs


def _holds(weights: np.ndarray, patterns: np.ndarray, outputs: np.ndarray) -> np.ndarray:
    """Return which patterns the signed weights classify as their outputs."""
    return np.sign(patterns @ weights) == outputs


def test_constraint_perceptron_pattern() -> None:
    """Test that a pattern of 21 weights becomes the constraint that at least 11 literals hold."""
    pattern = np.ones(21, dtype=int)
    pattern[3] = -1
    literals, bound, sense = _pattern_constraint(pattern, -1)
    assert bound == 11
    assert sense == 'at-least'
    assert literals[0] == -1
    assert literals[3] == 4


@pytest.mark.extra('algebra')
def test_run_small_perceptron_matches_enumeration() -> None:
    """Test that the verdict of every step equals enumerating all weights and that assignments satisfy the patterns."""
    system, patterns, outputs = _perceptron(3, 8, 0)
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=8)
    verdicts = trajectory.get_values('decide.satisfiable')
    candidates = [np.asarray(item) for item in itertools.product([-1, 1], repeat=3)]
    for step in range(1, 9):
        revealed = patterns[:step], outputs[:step]
        expected = any(_holds(candidate, *revealed).all() for candidate in candidates)
        assert bool(verdicts[step]) == expected
        if expected:
            weights = np.asarray(trajectory.get_agents('weights', step).values['active'], dtype=float)
            assert _holds(2 * weights - 1, *revealed).all()


@pytest.mark.extra('algebra')
def test_run_capacity_of_binary_perceptron() -> None:
    """Test that the mean load at the first unsatisfiable step lies between 0.7 and 1.0 over 20 replicates."""
    loads = []
    for seed in range(20):
        system, _, _ = _perceptron(21, 40, seed)
        verdicts = (
            system.set_params(random_state=seed)
            .prepare()
            .simulate(horizon=40)
            .get_values(
                'decide.satisfiable',
            )
        )
        loads.append(int(np.argmax(verdicts[1:] == 0)) + 1)
    assert 0.7 <= np.mean(loads) / 21 <= 1.0


def _decide(**constraints: object) -> SatisfiabilityInteraction:
    """Return the satisfiability of three Boolean weights with constraints."""
    return SatisfiabilityInteraction('decide', target='weights', state='active', **constraints)


@pytest.mark.parametrize(
    ('constraints', 'match'),
    [
        ({'clauses': [()]}, "clause .* in the clauses of 'decide'"),
        ({'clauses': [(1, 0)]}, "clause .* in the clauses of 'decide'"),
        ({'cardinalities': [((1, 2), 1)]}, "in the cardinalities of 'decide' is no tuple"),
        ({'cardinalities': [((1, 0), 1, 'at-least')]}, "cardinalities of 'decide' has bound 1"),
        ({'cardinalities': [((1, 2), 3, 'at-least')]}, 'bound 3'),
        ({'cardinalities': [((1, 2), 1, 'exactly')]}, "sense 'exactly'"),
    ],
)
def test_check_refuses_bad_constraints(constraints: dict[str, object], match: str) -> None:
    """Test that a bad clause or cardinality constraint raises an error that names the interaction and the keyword."""
    with pytest.raises(ValidationError, match=match):
        _decide(**constraints).prepare()


@pytest.mark.extra('algebra')
def test_run_clauses_before_cardinalities() -> None:
    """Test that the clauses are revealed before the cardinality constraints, which make the problem unsatisfiable."""
    group = WeightElement('weights', n_members=3)
    decide = _decide(clauses=[(1,), (2,)], cardinalities=[((1, 2, 3), 1, 'at-most')])
    trajectory = System(elements=[group], interactions=[decide], random_state=0).prepare().simulate(horizon=3)
    assert trajectory.get_values('decide.satisfiable')[1:].tolist() == [1.0, 1.0, 0.0]
    assert trajectory.get_values('decide.revealed')[1:].tolist() == [1.0, 2.0, 3.0]
