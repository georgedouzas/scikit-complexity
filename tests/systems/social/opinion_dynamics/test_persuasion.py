"""Test the `_persuasion` module of `skcomplex.systems.social.opinion_dynamics`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.social.opinion_dynamics import (
    GalamMajoritySystem,
    SocialImpactSystem,
    SznajdSystem,
)

from ..conftest import _run, _values


def test_sznajd_reaches_consensus_on_a_ring():
    """Test that the Sznajd system on a small ring ends with one opinion."""
    trajectory = _run(SznajdSystem(graph=nx.cycle_graph(30), random_state=0), 300)
    assert len(set(_values(trajectory, 'people', 'opinion').tolist())) == 1


def test_galam_minority_vanishes():
    """Test that a minority of 40% disappears after a few rounds of discussion in groups of three."""
    trajectory = _run(GalamMajoritySystem(n_agents=300, share=0.4, random_state=0), 10)
    assert trajectory.get_values('citizens.opinion')[-1].sum() == 0


def test_social_impact_freezes_with_surviving_minority():
    """Test that social impact settles into a static pattern where clusters of the minority survive."""
    trajectory = _run(SocialImpactSystem(random_state=2), 10)
    last, previous = _values(trajectory, 'people', 'opinion'), _values(trajectory, 'people', 'opinion', 9)
    assert np.array_equal(last, previous)
    assert 0 < (last > 0).mean() < 1


def test_social_impact_keeps_opinions_without_pressure():
    """Test that agents who all share one opinion feel no pressure to change and keep it without noise."""
    trajectory = _run(SocialImpactSystem(shape=(6, 6), share=0.0, random_state=0), 5)
    assert all((_values(trajectory, 'people', 'opinion', frame) == -1).all() for frame in range(6))


def test_social_impact_flips_under_net_pressure():
    """Test that a lone dissenter surrounded by the other opinion flips to it."""
    system = SocialImpactSystem(shape=(5, 5), share=0.0, random_state=0).prepare().system_
    opinions = np.full(25, -1.0)
    opinions[12] = 1.0
    system.elements[0].set_params(opinion=opinions)
    trajectory = _run(system, 1)
    assert (_values(trajectory, 'people', 'opinion', 1) == -1).all()


def test_galam_sampled_groups_follow_the_mean_field_recursion():
    """Test that groups of three sampled with replacement move the share to about `3 p^2 - 2 p^3`."""
    trajectory = _run(GalamMajoritySystem(n_agents=20000, groups='sample', share=0.4, random_state=0), 1)
    before, after = trajectory.get_values('citizens.opinion').mean(axis=1)
    assert after == pytest.approx(3 * before**2 - 2 * before**3, abs=0.015)


def test_galam_sampled_groups_end_in_consensus():
    """Test that sampled groups drive a minority of 40% to extinction."""
    trajectory = _run(GalamMajoritySystem(n_agents=300, groups='sample', share=0.4, random_state=0), 20)
    assert trajectory.get_values('citizens.opinion')[-1].sum() == 0


def test_galam_rejects_unknown_groups():
    """Test that an unknown way of forming groups raises a validation error naming both ways."""
    with pytest.raises(ValidationError, match='partition, sample'):
        GalamMajoritySystem(groups='pairs', random_state=0).prepare()


def test_social_impact_holds_the_noise():
    """Test that the impact holds the noise, and a large noise set on it moves agents without pressure."""
    system = SocialImpactSystem(shape=(6, 6), share=0.0, random_state=0).prepare().system_
    assert system.get_params()['impact__noise'] == 0.0
    trajectory = _run(system.set_params(impact__noise=1e6), 1)
    assert (_values(trajectory, 'people', 'opinion', 1) == 1).any()


def test_social_impact_holds_the_strengths_of_the_agents():
    """Test that a lone dissenter whom nobody persuades keeps its opinion after the strengths are set on the impact."""
    system = SocialImpactSystem(shape=(5, 5), share=0.0, random_state=0).prepare().system_
    assert np.shape(system.get_params()['impact__persuasiveness']) == (25,)
    opinions = np.full(25, -1.0)
    opinions[12] = 1.0
    system.elements[0].set_params(opinion=opinions)
    trajectory = _run(system.set_params(impact__persuasiveness=0.0, impact__supportiveness=1.0), 1)
    assert _values(trajectory, 'people', 'opinion', 1)[12] == 1
