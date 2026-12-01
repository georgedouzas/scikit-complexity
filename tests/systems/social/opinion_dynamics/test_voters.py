"""Test the `_voters` module of `skcomplex.systems.social.opinion_dynamics`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.social.opinion_dynamics import (
    MajorityRuleSystem,
    VoterElement,
    VoterImitationInteraction,
    VoterSystem,
    VoterVariantsSystem,
)

from ..conftest import _run, _values

STAR_OPINIONS = [1.0] * 6 + [0.0] * 5


def test_voter_system_starts_from_the_initial_opinions():
    """Test that `initial_state` gives the opinions of the first frame, in node order."""
    system = VoterSystem(graph=nx.star_graph(10), random_state=0).prepare()
    trajectory = system.simulate(until=1, initial_state={'voters.opinion': STAR_OPINIONS})
    assert trajectory.get_agents('voters', 0).values['opinion'].tolist() == STAR_OPINIONS


def test_voter_system_refuses_initial_opinions_of_the_wrong_length():
    """Test that opinions of the wrong length raise an error that names the state and the 11 voters."""
    system = VoterSystem(graph=nx.star_graph(10), random_state=0).prepare()
    with pytest.raises(ValidationError, match=r'voters\.opinion has 2 entries.*11 agents'):
        system.simulate(until=1, initial_state={'voters.opinion': [1.0, 0.0]})


@pytest.mark.slow
def test_single_voter_updates_keep_the_degree_weighted_magnetisation_a_martingale():
    """Test that one update per step on a star reaches consensus at 1 with the weighted start `(10 + 5) / 20`."""
    system = VoterSystem(graph=nx.star_graph(10), update='single', random_state=np.random.default_rng(0)).prepare()
    initial_state = {'voters.opinion': STAR_OPINIONS}
    ends = np.array(
        [
            system.simulate(until=400, dt=400, initial_state=initial_state)
            .get_agents('voters', -1)
            .values['opinion']
            .mean()
            for seed in range(4000)
        ],
    )
    assert np.isin(ends, [0.0, 1.0]).all()
    assert ends.mean() == pytest.approx(0.75, abs=0.03)


def test_voter_imitation_rejects_an_unknown_update():
    """Test that an unknown update raises an error that names the interaction and lists the updates."""
    imitation = VoterImitationInteraction('imitation', target='voters', update='parallel')
    system = System(
        elements=[VoterElement('voters', n_members=3)],
        interactions=[imitation],
        space=NetworkSpace(nx.path_graph(3)),
    )
    with pytest.raises(ValidationError, match=r"update 'parallel' of imitation.*random-sequential, single"):
        system.prepare()


def test_voter_system_rejects_an_unknown_update():
    """Test that an unknown update raises an error that names the system and lists the updates."""
    with pytest.raises(ValidationError, match=r"update 'parallel' of VoterSystem.*random-sequential, single"):
        VoterSystem(graph=nx.star_graph(3), update='parallel', random_state=0).prepare()


def test_voter_system_reaches_consensus():
    """Test that 20 voters on a connected network end with one opinion."""
    graph = nx.connected_watts_strogatz_graph(20, 4, 0.2, seed=0)
    trajectory = VoterSystem(graph=graph, random_state=0).prepare().simulate(until=500)
    assert len(set(trajectory.get_agents('voters', 500).values['opinion'].tolist())) == 1


def test_majority_rule_settles():
    """Test that synchronous majority voting settles into domains that are fixed or blink with period two."""
    trajectory = MajorityRuleSystem(shape=(50, 50), random_state=0).prepare().simulate(until=50, dt=1)
    opinions = trajectory.get_values('voters.opinion')
    changes = np.abs(np.diff(opinions, axis=0)).sum(axis=1)
    assert changes[0] > 100
    assert changes[-1] < 25
    assert np.array_equal(opinions[-1], opinions[-3])


def test_voter_variants_contrarians_prevent_consensus():
    """Test that majority voters reach consensus, and contrarians keep a mixed state."""
    graph = nx.complete_graph(30)
    majority = _run(VoterVariantsSystem(graph=graph, contrarians=0.0, random_state=0), 50)
    assert len(set(_values(majority, 'voters', 'opinion').tolist())) == 1
    mixed = _run(VoterVariantsSystem(graph=graph, contrarians=0.2, random_state=0), 50)
    assert len(set(_values(mixed, 'voters', 'opinion').tolist())) == 2
