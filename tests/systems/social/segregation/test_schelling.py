"""Test the `_schelling` module of `skcomplex.systems.social.segregation`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.social.segregation import SchellingSystem

from ..conftest import _run, _values


def _similar_share(system, snapshot):
    """Return the mean share of a resident's neighbours that have its kind, which the relocation holds."""
    kind = np.asarray(system.system_.get_params()['relocation__kind'])[snapshot.members]
    kinds = {tuple(location): value for location, value in zip(snapshot.locations.tolist(), kind, strict=True)}
    shares = []
    for (column, row), kind in kinds.items():
        neighbors = [
            kinds[(column + dx, row + dy)]
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (dx or dy) and (column + dx, row + dy) in kinds
        ]
        if neighbors:
            shares.append(np.mean([neighbor == kind for neighbor in neighbors]))
    return float(np.mean(shares))


def test_schelling_segregation_increases():
    """Test that the share of similar neighbours is higher after 100 steps than at the start."""
    system = SchellingSystem(shape=(20, 20), threshold=0.5, random_state=0).prepare()
    trajectory = system.simulate(horizon=100)
    assert _similar_share(system, trajectory.get_agents('residents', 100)) > _similar_share(
        system,
        trajectory.get_agents('residents', 0),
    )


def test_big_sort_segregation_grows_with_the_number_of_choices():
    """Test that residents who pick the best of a few empty cells segregate more with more choices."""
    shares = {}
    for choices in (1, 4, 10):
        system = SchellingSystem(rule='big-sort', rule_params={'choices': choices}, random_state=0).prepare()
        trajectory = system.system_.set_params(random_state=0).prepare().simulate(horizon=100)
        shares[choices] = _similar_share(system, trajectory.get_agents('residents', 100))
    first = SchellingSystem(shape=(20, 20), random_state=0).prepare()
    start = _similar_share(first, first.simulate(horizon=0).get_agents('residents', 0))
    assert abs(shares[1] - start) < 0.05
    assert start < shares[4] < shares[10]


def _block_densities(trajectory):
    """Return the sorted densities of the 16 blocks of 25 cells of the block rule."""
    blocks = _values(trajectory, 'dwellers', 'block').astype(int)
    return np.bincount(blocks, minlength=16) / 25


def test_schelling_blocks_segregate_above_critical_beta():
    """Test that block densities split towards 0.07 and 0.93 at `beta = 3`, and stay near 0.5 at `beta = 1`."""
    hot = _block_densities(
        _run(SchellingSystem(density=0.5, rule='blocks', rule_params={'beta': 1.0}, random_state=0), 100),
    )
    cold = _block_densities(
        _run(SchellingSystem(density=0.5, rule='blocks', rule_params={'beta': 3.0}, random_state=0), 100),
    )
    assert cold.std() > 2 * hot.std()
    assert np.abs(hot - 0.5).max() < 0.4
    assert cold.min() < 0.2
    assert cold.max() > 0.8


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'rule': 'random'}, r"Unknown rule 'random' of SchellingSystem.*threshold, big-sort, blocks"),
        ({'rule_params': {'choices': 3}}, r"unknown key 'choices' of the rule 'threshold'"),
        ({'minority': 1.5}, r'minority of SchellingSystem must lie in \[0, 1\]'),
        ({'shape': (12, 12), 'rule': 'blocks'}, r'side 5 of the blocks of SchellingSystem must divide the shape'),
    ],
)
def test_schelling_rejects_unknown_rules_and_settings(settings, message):
    """Test that an unknown rule or setting, a share out of range, and blocks that do not tile the grid raise."""
    with pytest.raises(ValidationError, match=message):
        SchellingSystem(**settings).prepare()
