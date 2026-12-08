"""Test the `_schelling` module of `skcomplex.systems.social.segregation`."""

import numpy as np
import pytest

from skcomplex.core.analysis import neighbors
from skcomplex.core.errors import ValidationError
from skcomplex.systems.social.segregation import SchellingSystem

from ..conftest import _run, _values

EMPTY = -1.0


def _recorded(trajectory, name):
    """Return the values of an observable of the run at every frame."""
    return np.asarray(trajectory.get_values(name), dtype=float)


def _kind_grid(system, snapshot, shape):
    """Return the grid of the kinds of the residents of a snapshot, `EMPTY` for empty cells."""
    kinds = np.asarray(system.system_.get_params()['relocation__kind'])[snapshot.members]
    grid = np.full(shape, EMPTY)
    places = np.asarray(snapshot.locations).astype(int)
    grid[places[:, 0], places[:, 1]] = kinds
    return grid


@pytest.fixture(scope='module')
def relaxed():
    """Return a Schelling system of 40 by 40 cells with the minority 0.3, prepared, and its run until 100."""
    system = SchellingSystem(shape=(40, 40), minority=0.3, threshold=0.5, random_state=0).prepare()
    return system, system.simulate(horizon=100)


def test_schelling_like_share_of_a_random_start(relaxed):
    """Test that the like share of the random start is near `0.3^2 + 0.7^2`."""
    _, trajectory = relaxed
    assert _recorded(trajectory, 'like_share')[0] == pytest.approx(0.3**2 + 0.7**2, abs=0.03)


def test_schelling_segregation_grows(relaxed):
    """Test that the like share passes 0.75 and the largest one-kind cluster grows."""
    _, trajectory = relaxed
    like, cluster = _recorded(trajectory, 'like_share'), _recorded(trajectory, 'largest_cluster')
    assert like[-1] > 0.75
    assert cluster[-1] > cluster[0]
    assert np.all((cluster > 0) & (cluster <= 1))


def test_schelling_like_share_equals_the_analysis(relaxed):
    """Test that the recorded like share equals the like share of the grid of kinds with fixed edges."""
    system, trajectory = relaxed
    for frame in (0, 50, 100):
        grid = _kind_grid(system, trajectory.get_agents('residents', frame), (40, 40))
        share = neighbors(grid, kind='like-share', kind_params={'empty': EMPTY, 'periodic': False}).share[0]
        assert share == pytest.approx(_recorded(trajectory, 'like_share')[frame], abs=1e-12)


def test_schelling_records_its_observables_beside_the_given_ones():
    """Test that a run records the segregation observables, and not under the rule of blocks."""
    system = SchellingSystem(shape=(8, 8), random_state=0).prepare()
    assert [item.label for item in system.observables_] == ['like_share', 'largest_cluster']
    blocks = SchellingSystem(shape=(10, 10), rule='blocks', random_state=0).prepare()
    assert blocks.observables_ == ()


def test_big_sort_segregation_grows_with_the_number_of_choices():
    """Test that residents who pick the best of a few empty cells segregate more with more choices."""
    shares = {}
    for choices in (1, 4, 10):
        system = SchellingSystem(rule='big-sort', rule_params={'choices': choices}, random_state=0)
        shares[choices] = _recorded(system.prepare().simulate(horizon=100), 'like_share')[-1]
    start = _recorded(SchellingSystem(shape=(20, 20), random_state=0).prepare().simulate(horizon=0), 'like_share')[0]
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
