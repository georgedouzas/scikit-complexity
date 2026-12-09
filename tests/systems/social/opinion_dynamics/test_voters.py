"""Test the `_voters` module of `skcomplex.systems.social.opinion_dynamics`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.social.opinion_dynamics import (
    JoinAClubSystem,
    MajorityRuleSystem,
    VoterElement,
    VoterSystem,
    VotingInteraction,
)

from ....conftest import _horizon
from ..conftest import _run, _values

STAR_OPINIONS = [1.0] * 6 + [0.0] * 5


def test_voter_system_starts_from_the_initial_opinions():
    """Test that `initial_state` gives the opinions of the first frame, in node order."""
    system = VoterSystem(graph=nx.star_graph(10), random_state=0).prepare()
    trajectory = system.prepare({'voters.opinion': STAR_OPINIONS}).simulate(horizon=1)
    assert trajectory.get_agents('voters', 0).values['opinion'].tolist() == STAR_OPINIONS


def test_voter_system_refuses_initial_opinions_of_the_wrong_length():
    """Test that opinions of the wrong length raise an error that names the state and the 11 voters."""
    system = VoterSystem(graph=nx.star_graph(10), random_state=0).prepare()
    with pytest.raises(ValidationError, match=r'voters\.opinion has 2 entries.*11 agents'):
        system.prepare({'voters.opinion': [1.0, 0.0]}).simulate(horizon=1)


@pytest.mark.slow
def test_single_voter_updates_keep_the_degree_weighted_magnetisation_a_martingale():
    """Test that one update per step on a star reaches consensus at 1 with the weighted start `(10 + 5) / 20`."""
    system = VoterSystem(graph=nx.star_graph(10), update='single', random_state=np.random.default_rng(0)).prepare()
    initial_state = {'voters.opinion': STAR_OPINIONS}
    ends = np.array(
        [
            system.prepare(initial_state)
            .simulate(horizon=_horizon(400, 400))
            .get_agents('voters', -1)
            .values['opinion']
            .mean()
            for seed in range(4000)
        ],
    )
    assert np.isin(ends, [0.0, 1.0]).all()
    assert ends.mean() == pytest.approx(0.75, abs=0.03)


def test_voting_rejects_an_unknown_update():
    """Test that an unknown update raises an error that names the interaction and lists the updates."""
    voting = VotingInteraction('voting', target='voters', update='parallel')
    system = System(
        elements=[VoterElement('voters', n_members=3)],
        interactions=[voting],
        space=NetworkSpace(nx.path_graph(3)),
    )
    with pytest.raises(ValidationError, match=r"update 'parallel' of voting.*random-sequential, single"):
        system.prepare()


def test_voter_system_rejects_an_unknown_update():
    """Test that an unknown update raises an error that names the system and lists the updates."""
    with pytest.raises(ValidationError, match=r"update 'parallel' of VoterSystem.*random-sequential, single"):
        VoterSystem(graph=nx.star_graph(3), update='parallel', random_state=0).prepare()


def test_voter_system_reaches_consensus():
    """Test that 20 voters on a connected network end with one opinion."""
    graph = nx.connected_watts_strogatz_graph(20, 4, 0.2, seed=0)
    trajectory = VoterSystem(graph=graph, random_state=0).prepare().simulate(horizon=500)
    assert len(set(trajectory.get_agents('voters', 500).values['opinion'].tolist())) == 1


def test_majority_rule_settles():
    """Test that synchronous majority voting settles into domains that are fixed or blink with period two."""
    trajectory = MajorityRuleSystem(shape=(50, 50), random_state=0).prepare().simulate(horizon=np.arange(51.0))
    opinions = trajectory.get_values('voters.opinion')
    changes = np.abs(np.diff(opinions, axis=0)).sum(axis=1)
    assert changes[0] > 100
    assert changes[-1] < 25
    assert np.array_equal(opinions[-1], opinions[-3])


def test_voter_system_contrarians_prevent_consensus():
    """Test that majority voters reach consensus, and contrarians keep a mixed state."""
    graph = nx.complete_graph(30)
    majority = _run(VoterSystem(graph=graph, threshold=0.5, random_state=0), 50)
    assert len(set(_values(majority, 'voters', 'opinion').tolist())) == 1
    mixed = _run(VoterSystem(graph=graph, threshold=0.5, contrarians=0.2, random_state=0), 50)
    assert len(set(_values(mixed, 'voters', 'opinion').tolist())) == 2


def test_voter_system_holds_the_contrarians_on_the_voting():
    """Test that contrarians set on the voting keep the voters of a complete graph from consensus."""
    system = VoterSystem(graph=nx.complete_graph(30), threshold=0.5, random_state=0).prepare().system_
    assert np.shape(system.get_params()['voting__contrarian']) == (30,)
    contrarian = (np.arange(30) < 6).astype(float)
    mixed = _run(system.set_params(voting__contrarian=contrarian), 50)
    assert len(set(_values(mixed, 'voters', 'opinion').tolist())) == 2


def _discordant(trajectory, frame):
    """Return the share of the edges of a frame whose ends hold different opinions."""
    snapshot = trajectory.get_network(frame)
    opinions = trajectory.get_values('voters.opinion')[frame]
    return float(np.mean(opinions[snapshot.sources] != opinions[snapshot.targets]))


def test_coevolving_voter_fragments_fast_when_rewiring_dominates():
    """Test that fast rewiring removes discordant edges at once and splits opinions, while slow rewiring keeps them."""
    slow, fast = (
        VoterSystem(n_voters=200, network='coevolving', rewiring=rewiring, random_state=0)
        .prepare()
        .simulate(horizon=_horizon(200, 20))
        for rewiring in (0.1, 0.8)
    )
    assert _discordant(slow, 2) > 0.15
    assert _discordant(fast, 2) < 0.02
    graph = fast.get_network(-1).get_graph()
    opinions = fast.get_values('voters.opinion')[-1]
    assert nx.number_connected_components(graph) >= 2
    assert 0 < opinions.mean() < 1
    for component in nx.connected_components(graph):
        assert len({opinions[node] for node in component}) == 1


def test_coevolving_voter_keeps_the_number_of_edges():
    """Test that rewiring moves edges without creating or destroying them."""
    trajectory = (
        VoterSystem(n_voters=100, network='coevolving', rewiring=0.5, random_state=1)
        .prepare()
        .simulate(horizon=_horizon(50, 10))
    )
    sizes = {trajectory.get_network(frame).sources.size for frame in range(len(trajectory.times))}
    assert len(sizes) == 1


def test_join_a_club_separates_members_from_outsiders_at_strong_coupling():
    """Test that strong coupling cuts the acquaintances across the club boundary, and zero coupling keeps many."""
    strong = JoinAClubSystem(n_agents=200, beta=1.0, random_state=0).prepare().simulate(horizon=_horizon(150, 10))
    free = JoinAClubSystem(n_agents=200, beta=0.0, random_state=0).prepare().simulate(horizon=_horizon(150, 10))
    assert _discordant(strong, -1) < 0.02
    assert _discordant(free, -1) > 0.25
    members = strong.get_values('voters.opinion')[-1]
    graph = strong.get_network(-1).get_graph()
    assert nx.number_connected_components(graph) >= 2
    assert 0 < members.mean() < 1


@pytest.mark.parametrize('system', [VoterSystem(network='coevolving'), JoinAClubSystem()])
def test_coevolving_networks_build_their_components(system):
    """Test that the coevolving networks build their components with their default parameters."""
    assert system.prepare().system_.elements


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'network': 'adaptive'}, r"network 'adaptive' of VoterSystem.*fixed, coevolving"),
        ({'share': 1.5}, r'share of VoterSystem must lie in \[0, 1\]'),
        ({'rewiring': 0.5}, r'rewiring and the activity of VoterSystem need a coevolving network'),
        ({'network': 'coevolving', 'threshold': 0.5}, r'threshold.*of VoterSystem need a fixed network'),
    ],
)
def test_voter_system_rejects_settings_that_do_not_apply(settings, message):
    """Test that an unknown network, a share out of range, and a setting of the other network raise errors."""
    with pytest.raises(ValidationError, match=message):
        VoterSystem(**settings).prepare()


def test_coevolving_voters_record_the_degrees_of_the_initial_network():
    """Test that the first frame holds the degrees of the initial network, twice its number of edges in sum."""
    system = VoterSystem(n_voters=200, mean_degree=4, network='coevolving', rewiring=0.6, random_state=0).prepare()
    degrees = system.simulate(horizon=3).get_values('voters.degree')
    edges = system.system_.elements[0].space.graph.number_of_edges()
    assert float(np.sum(degrees[0])) == 2 * edges


def test_coevolving_voters_hold_their_rates_on_the_copying_and_the_separations():
    """Test that the activity and the rewiring are parameters of the copying and of every separation."""
    built = VoterSystem(network='coevolving', n_voters=20, rewiring=0.4, random_state=0).prepare().system_
    params = built.get_params()
    assert (params['copying__activity'], params['copying__rewiring']) == (0.5, 0.4)
    assert params['separation_source_1__rewiring'] == 0.4
    assert 'voters__rewiring' not in params
    club = JoinAClubSystem(n_agents=20, beta=2.0, random_state=0).prepare().system_.get_params()
    assert (club['choice__beta'], club['choice__appeal'], club['choice__deciding']) == (2.0, 0.0, 0.1)
