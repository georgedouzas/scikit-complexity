"""Test the `_toppling` module of `skcomplex.systems.physics.common.avalanches`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Role
from skcomplex.systems.physics.common.avalanches import TopplingInteraction

SIDE = 50
STEPS = 12000
TRANSIENT = 4000
RUNS = 100


class SiteElement(Element):
    """Sites with a height, one per site of a space."""

    def __init__(self, label: str, *, height: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.height = height


class PileInteraction(TopplingInteraction):
    """Cascade that binds its sites as `pile`."""

    def __init__(self, label: str, *, pile: Role, **arguments: object) -> None:
        super().__init__(label, target=pile, **arguments)
        self.pile = pile

    def _get_role(self, role: str) -> str:
        """Return `pile` for the target."""
        return 'pile' if role == 'target' else role


def _drop(values, *, random, **kwargs):
    """Return the heights with one grain dropped on a random site."""
    following = values.copy()
    following[tuple(random.integers(size) for size in values.shape)] += 1
    return following


def _run(space, heights, threshold, until, seed=0, **arguments):
    """Return the trajectory of a cascade over the sites of a space, run for some steps."""
    system = System(
        elements=[SiteElement('sites', height=heights, space=space)],
        interactions=[TopplingInteraction('cascade', target='sites', state='height', threshold=threshold, **arguments)],
        random_state=seed,
    )
    return system.prepare().simulate(horizon=np.arange(0.0, until + until / 2, until))


@pytest.mark.slow
def test_sandpile_avalanches_follow_a_power_law_over_two_decades():
    """Test that the avalanche sizes of a 50 by 50 sandpile lie on a power law from 1 to 300 firings."""
    heights = np.random.default_rng(0).integers(0, 4, size=(SIDE, SIDE)).astype(float)
    space = LatticeSpace((SIDE, SIDE), boundary='fixed')
    trajectory = _run(space, heights, 4, STEPS, share=1, drive=_drop)
    sizes = np.array([event.size for event in trajectory.events if event.time > TRANSIENT])
    edges = np.logspace(0, 2.5, 11)
    counts, _ = np.histogram(sizes, bins=edges)
    centers, density = np.sqrt(edges[1:] * edges[:-1]), counts / np.diff(edges) / sizes.size
    logarithms = np.log10(density)
    slope, intercept = np.polyfit(np.log10(centers), logarithms, 1)
    residuals = logarithms - (slope * np.log10(centers) + intercept)
    assert np.all(counts > 0)
    assert -1.5 < slope < -0.9
    assert 1 - residuals.var() / logarithms.var() > 0.95
    assert all(event.label == 'cascade' for event in trajectory.events)


def test_redistribution_keeps_the_grains_inside_a_periodic_lattice():
    """Test that a relaxing site on a periodic ring gives its threshold to its neighbours and the total is kept."""
    trajectory = _run(
        LatticeSpace(5),
        [0.0, 1.0, 3.0, 1.0, 0.0],
        2,
        1,
        share=1,
        neighborhood=Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True}),
    )
    assert trajectory.states[-1].tolist() == [1.0] * 5
    (event,) = trajectory.events
    assert (event.size, event.duration) == (4, 3)


def test_reset_passes_a_fraction_of_the_relaxed_state_to_the_neighbours():
    """Test that with the relaxation reset a relaxing node falls to 0 and its neighbours gain a share of its state."""
    space = NetworkSpace(nx.path_graph(3))
    trajectory = _run(
        space,
        [0.0, 1.2, 0.1],
        1.0,
        1,
        share=0.5,
        neighborhood=Neighborhood('adjacency', {'center': True}),
        relaxation='reset',
    )
    assert np.allclose(trajectory.states[-1], [0.6, 0.0, 0.7])
    (event,) = trajectory.events
    assert event.size == 1


def test_random_mode_passes_parcels_to_random_neighbours():
    """Test that with the relaxation random a relaxing site sends each parcel to a random neighbour inside."""
    heights = np.zeros((9, 9))
    heights[4, 4] = 2.0
    single = 0
    for seed in range(RUNS):
        trajectory = _run(
            LatticeSpace((9, 9), boundary='fixed'),
            heights.ravel(),
            2,
            1,
            seed,
            share=1,
            relaxation='random',
        )
        following = trajectory.states[-1].reshape(9, 9)
        (event,) = trajectory.events
        assert following.sum() == 2.0
        if event.size == 1:
            single += 1
            assert following[4, 4] == 0.0
            assert sorted(following[[3, 5, 4, 4], [4, 4, 3, 5]].tolist()) == [0.0, 0.0, 1.0, 1.0]
    assert single / RUNS == pytest.approx(3 / 4, abs=3 * np.sqrt(3 / 16 / RUNS))


def test_random_mode_drives_a_stochastic_sandpile_to_a_stationary_density():
    """Test that random parcels of two grains on a bounded lattice settle at a mean height below the threshold."""
    space = LatticeSpace((20, 20), boundary='fixed')
    trajectory = _run(space, np.zeros(400), 2, 3000, share=1, relaxation='random', drive=_drop)
    heights = trajectory.get_values('sites.height')
    assert heights.max() < 2
    assert 0.5 < heights[-1].mean() < 1.0
    assert max(event.size for event in trajectory.events) > 50


def test_random_neighbors_keep_each_grain_with_the_conservation():
    """Test that a toppling site sends its grains to random sites, which keep each grain with the conservation."""
    heights = np.zeros(81)
    heights[40] = 4.0
    kept = []
    for seed in range(RUNS):
        space = LatticeSpace((9, 9), boundary='fixed')
        trajectory = _run(space, heights, 4, 1, seed, share=1, neighbors='random', conservation=0.5)
        assert len(trajectory.events) == 1
        assert trajectory.states[-1].max() < 4
        kept.append(trajectory.states[-1].sum())
    assert np.mean(kept) == pytest.approx(2, abs=3 * np.sqrt(1 / RUNS))
    for conservation, total in ((1.0, 4.0), (0.0, 0.0)):
        space = LatticeSpace((9, 9), boundary='fixed')
        final = _run(space, heights, 4, 1, share=1, neighbors='random', conservation=conservation).states[-1]
        assert final.sum() == total


@pytest.mark.parametrize(
    ('arguments', 'match'),
    [
        ({'relaxation': 'flip'}, 'relaxation'),
        ({'drive': 1.0}, 'callable'),
        ({'neighborhood': Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})}, 'leaves out the member'),
        (
            {'relaxation': 'random', 'neighborhood': Neighborhood('adjacency', {'center': True})},
            'lattice neighbourhood',
        ),
        ({'relaxation': 'random', 'threshold': 3.0, 'share': 2.0}, 'divides the threshold'),
        ({'neighbors': 'ring'}, 'Unknown neighbors'),
        ({'neighbors': 'random', 'relaxation': 'reset', 'share': 0.5}, "relaxation 'reset'"),
        ({'neighbors': 'random', 'threshold': 4.0, 'share': 1.0, 'conservation': 1.5}, r'in \[0, 1\]'),
    ],
)
def test_check_rejects_unknown_modes_drives_and_neighbourhoods(arguments, match):
    """Test that unknown modes, drives, neighbourhoods, and parcels that do not divide the threshold raise errors."""
    with pytest.raises(ValidationError, match=match):
        TopplingInteraction('cascade', target='sites', **arguments).prepare()


def test_get_laws_reads_a_renamed_target():
    """Test that a cascade that binds its sites as `pile` relaxes as the plain cascade."""
    heights = np.zeros((9, 9))
    heights[4, 4] = 5.0
    elements = [SiteElement('sites', height=heights, space=LatticeSpace((9, 9)))]
    finals = []
    for cascade in (
        TopplingInteraction('cascade', target='sites', state='height', threshold=4, share=1),
        PileInteraction('cascade', pile='sites', state='height', threshold=4, share=1),
    ):
        system = System(elements=elements, interactions=[cascade], random_state=0)
        finals.append(system.prepare().simulate(horizon=np.arange(2.0)).states[-1])
    np.testing.assert_array_equal(finals[1], finals[0])
    assert finals[0].max() < 4.0
