"""Test the `_imitation` module of `skcomplex.systems.general.agents`."""

from collections.abc import Sequence

import networkx as nx
import numpy as np
import pytest
from scipy.special import expit

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace, NetworkSpace
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Role
from skcomplex.systems.general.agents import ImitationInteraction

SIZE = 50
RUNS = 200
FRACTION = 0.3
DISCRETE_SIZE = 20
DISCRETE_RUNS = 100
SEED = 7


class PlayerElement(Element):
    """Players with a discrete strategy and a payoff, one per site of a space."""

    def __init__(
        self,
        label: str,
        *,
        state: object = 0.0,
        payoff: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.state = state
        self.payoff = payoff


class PeerImitationInteraction(ImitationInteraction):
    """Imitation that binds its players as `peers` and calls its probability of imitation `openness`."""

    def __init__(
        self,
        label: str,
        *,
        peers: Role,
        openness: float | None = None,
        rule: str = 'random',
        schedule: str | None = None,
    ) -> None:
        super().__init__(label, target=peers, rule=rule, schedule=schedule)
        self.peers = peers
        self.openness = openness

    def _get_role(self, role: str) -> str:
        """Return `peers` for the target."""
        return 'peers' if role == 'target' else role

    def _get_parameter(self, name: str) -> str:
        """Return `openness` for the probability of imitation."""
        return 'openness' if name == 'probability' else name


def _agents(space: BaseSpace, places: dict[str, list[object]], **values: object) -> Element:
    """Return player agents placed by their values named after the axes of their space, with no payoff by default."""
    size = len(next(iter(places.values())))
    return Element('players', values={'payoff': np.zeros(size), **values, **places}, n_members=size, space=space)


def _cells(cells: Sequence[tuple[int, ...]]) -> dict[str, list[object]]:
    """Return the values named after the axes of a lattice that place agents at cells."""
    return {axis: [cell[index] for cell in cells] for index, axis in enumerate(('x', 'y')[: len(cells[0])])}


def _grid_players(space: BaseSpace) -> Element:
    """Return players on a 3 by 3 grid whose middle player holds option 1 with the largest payoff."""
    cells = [(x, y) for x in range(3) for y in range(3)]
    payoffs = np.array([4.0 if cell == (1, 1) else 0.0 for cell in cells])
    return _agents(space, _cells(cells), state=(payoffs > 0).astype(float), payoff=payoffs)


def _final(space, values, rule, until, seed=0, **arguments):
    """Return the strategies after imitation by a rule for some time, in continuous or in discrete time."""
    discrete = arguments.get('probability') is not None
    system = System(
        elements=[PlayerElement('players', n_members=len(values['state']), space=space, **values)],
        interactions=[ImitationInteraction('imitation', target='players', rule=rule, **arguments)],
        random_state=seed,
    )
    trajectory = system.prepare().simulate(np.arange(until + 1.0) if discrete else np.array([0.0, until]))
    return trajectory.get_values('players.state')[-1]


def _alternating(size):
    """Return strategies and payoffs alternating between option 0 of payoff 0 and option 1 of payoff 1."""
    values = (np.arange(size) % 2).astype(float)
    return {'state': values, 'payoff': values}


@pytest.mark.slow
def test_voters_on_a_ring_reach_consensus_with_the_initial_fraction_as_probability():
    """Test that voters on a ring of 50 always reach consensus, winning with the probability of their fraction."""
    initial = (np.arange(SIZE) < FRACTION * SIZE).astype(float)
    finals = [_final(LatticeSpace(SIZE), {'state': initial}, 'random', 5000.0, seed) for seed in range(RUNS)]
    assert all(np.ptp(final) == 0.0 for final in finals)
    wins = np.mean([final[0] for final in finals])
    assert wins == pytest.approx(FRACTION, abs=3 * np.sqrt(FRACTION * (1 - FRACTION) / RUNS))


def test_majority_flips_a_member_whose_neighbours_agree():
    """Test that a member whose two neighbours on a ring both hold the other option takes it, and blocks stay."""
    initial = np.array([1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0], dtype=float)
    final = _final(LatticeSpace(12), {'state': initial}, 'majority', 50.0)
    assert final.tolist() == [1.0] * 7 + [0.0] * 5


def test_best_copies_the_neighbour_of_largest_payoff_up_to_a_local_maximum():
    """Test that every member climbs through its neighbours to a local payoff maximum.

    Each member ends with the strategy of the local maximum it reaches.
    """
    graph = nx.gnp_random_graph(12, 0.3, seed=5)
    rng = np.random.default_rng(4)
    strategies, payoffs = rng.integers(0, 2, 12).astype(float), rng.normal(size=12)
    final = _final(NetworkSpace(graph), {'state': strategies, 'payoff': payoffs}, 'best', 200.0)

    def summit(node):
        """Return the node reached by moving to the neighbour of largest payoff while it pays more."""
        best = max(graph.neighbors(node), key=lambda other: payoffs[other], default=node)
        return summit(best) if payoffs[best] > payoffs[node] else node

    assert final.tolist() == [strategies[summit(node)] for node in graph]


@pytest.mark.slow
def test_voters_in_discrete_time_reach_consensus_with_the_initial_fraction_as_probability():
    """Test that voters on a ring of 20 imitating with probability one half per step reach consensus."""
    initial = (np.arange(DISCRETE_SIZE) < FRACTION * DISCRETE_SIZE).astype(float)
    finals = [
        _final(
            LatticeSpace(DISCRETE_SIZE),
            {'state': initial},
            'random',
            2000.0,
            seed,
            probability=0.5,
        )
        for seed in range(DISCRETE_RUNS)
    ]
    assert all(np.ptp(final) == 0.0 for final in finals)
    wins = np.mean([final[0] for final in finals])
    assert wins == pytest.approx(FRACTION, abs=3 * np.sqrt(FRACTION * (1 - FRACTION) / DISCRETE_RUNS))


def test_fermi_copies_with_the_probability_of_the_payoff_difference():
    """Test that in one step a member copies a neighbour with probability `p / (1 + exp(-beta (P_j - P_i)))`."""
    values = _alternating(20000)
    final = _final(LatticeSpace(20000), values, 'fermi', 1.0, probability=0.8, intensity=1.0)
    switched = final != values['state']
    assert switched[::2].mean() == pytest.approx(0.8 * expit(1.0), abs=0.015)
    assert switched[1::2].mean() == pytest.approx(0.8 * expit(-1.0), abs=0.015)


def _fermi_switching(strategies, final):
    """Return the switching frequency and the exact Fermi probability of the members of each state on a torus."""
    differing = sum(np.roll(strategies, shift, axis) != strategies for shift in (1, -1) for axis in (0, 1))
    switched = final != strategies
    exact = differing / 4 * expit(np.where(strategies == 0, 1.0, -1.0))
    return [(switched[strategies == own].mean(), exact[strategies == own].mean()) for own in (0.0, 1.0)]


def test_fermi_copies_a_random_neighbour_with_the_fermi_probability_from_either_state():
    """Test that in one step members of both states on a mixed lattice switch with the exact Fermi probability."""
    strategies = (np.random.default_rng(SEED).random((150, 150)) < 0.5).astype(float)
    system = System(
        elements=[
            PlayerElement(
                'players',
                n_members=strategies.size,
                space=LatticeSpace((150, 150), metric='manhattan'),
                state=strategies.ravel(),
                payoff=strategies.ravel(),
            ),
        ],
        interactions=[ImitationInteraction('imitation', target='players', rule='fermi', probability=1.0)],
        random_state=SEED,
    )
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    final = trajectory.get_values('players.state')[-1].reshape(strategies.shape)
    for switched, exact in _fermi_switching(strategies, final):
        assert switched == pytest.approx(exact, abs=0.01)


def test_agents_copy_a_random_neighbour_with_the_fermi_probability_from_either_state():
    """Test that in one step agents of both states on a mixed grid switch with the exact Fermi probability."""
    size = 60
    strategies = (np.random.default_rng(SEED).random((size, size)) < 0.5).astype(float)
    cells = [(x, y) for x in range(size) for y in range(size)]
    space = LatticeSpace((size, size), boundary='periodic', metric='manhattan')
    group = _agents(space, _cells(cells), state=strategies.ravel(), payoff=strategies.ravel())
    system = System(
        elements=[group],
        interactions=[ImitationInteraction('imitation', target='players', rule='fermi', schedule='synchronous')],
        random_state=SEED,
    )
    trajectory = system.prepare().simulate(1)
    final = np.asarray(trajectory.get_agents('players', 1).values['state'], dtype=float).reshape(strategies.shape)
    for switched, exact in _fermi_switching(strategies, final):
        assert switched == pytest.approx(exact, abs=0.03)


def test_fermi_copies_at_the_rate_times_the_fermi_probability():
    """Test that in a short time a member copies a neighbour at the rate times its Fermi probability."""
    values = _alternating(20000)
    final = _final(LatticeSpace(20000), values, 'fermi', 0.1, intensity=1.0)
    switched = final != values['state']
    assert switched[::2].mean() == pytest.approx(1 - np.exp(-0.1 * expit(1.0)), abs=0.01)
    assert switched[1::2].mean() == pytest.approx(1 - np.exp(-0.1 * expit(-1.0)), abs=0.01)


def test_majority_in_discrete_time_flips_a_member_whose_neighbours_agree():
    """Test that in discrete time a member whose two neighbours on a ring hold the other option takes it."""
    initial = np.array([1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0], dtype=float)
    final = _final(LatticeSpace(12), {'state': initial}, 'majority', 3.0, probability=1.0)
    assert final.tolist() == [1.0] * 7 + [0.0] * 5


def test_best_in_discrete_time_climbs_to_the_local_payoff_maximum():
    """Test that in discrete time every member ends with the strategy of the payoff maximum it climbs to."""
    payoffs = np.array([0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 5.0])
    strategies = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    final = _final(LatticeSpace(8), {'state': strategies, 'payoff': payoffs}, 'best', 10.0, probability=1.0)
    assert final.tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]


@pytest.mark.parametrize('rule', ['best', 'better'])
def test_agents_copy_the_neighbour_of_larger_payoff_with_a_schedule(rule):
    """Test that agents on a grid copy only a neighbour of larger payoff, so the option spreads to its neighbours."""
    cells = [(x, y) for x in range(3) for y in range(3)]
    payoffs = np.array([4.0 if cell == (1, 1) else 0.0 for cell in cells])
    space = LatticeSpace((3, 3), boundary='periodic', metric='manhattan')
    group = _agents(space, _cells(cells), state=(payoffs > 0).astype(float), payoff=payoffs)
    imitation = ImitationInteraction('imitation', target='players', rule=rule, schedule='synchronous')
    system = System(elements=[group], interactions=[imitation], random_state=0)
    trajectory = system.prepare().simulate(30)
    final = dict(zip(cells, trajectory.get_agents('players', 30).values['state'], strict=True))
    assert {cell for cell, state in final.items() if state} == {(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)}


@pytest.mark.parametrize(
    ('arguments', 'match'),
    [
        ({'rule': 'copy'}, 'Unknown rule'),
        ({'options': (1.0, 1.0)}, 'two distinct'),
        ({'rule': 'better'}, 'with a schedule only'),
        ({'ties': 'random'}, 'only a rule of a schedule'),
        ({'ties': 'nearest', 'schedule': 'synchronous'}, 'Unknown ties'),
        ({'schedule': 'parallel'}, 'Unknown schedule'),
    ],
)
def test_check_rejects_unknown_rules_and_equal_options(arguments, match):
    """Test that an unknown rule or options that are not distinct raise an error."""
    with pytest.raises(ValidationError, match=match):
        ImitationInteraction('imitation', target='players', **arguments).prepare()


@pytest.mark.parametrize(('rule', 'probability'), [('random', None), ('best', None), ('fermi', 0.5)])
def test_get_laws_reads_a_renamed_target_and_probability(rule, probability):
    """Test that an imitation that binds `peers` and calls its probability `openness` gives the plain trajectory."""
    finals = []
    for imitation in (
        ImitationInteraction('imitation', target='players', rule=rule, probability=probability),
        PeerImitationInteraction('imitation', peers='players', rule=rule, openness=probability),
    ):
        system = System(
            elements=[PlayerElement('players', n_members=10, space=LatticeSpace(10), **_alternating(10))],
            interactions=[imitation],
            random_state=SEED,
        )
        trajectory = system.prepare().simulate(horizon=np.arange(6.0))
        finals.append(trajectory.get_values('players.state'))
    np.testing.assert_array_equal(finals[1], finals[0])


@pytest.mark.parametrize('rule', ['random', 'best', 'fermi'])
def test_imitate_reads_a_renamed_target_and_probability_with_a_schedule(rule):
    """Test that agent imitation that binds `peers` and names its probability `openness` runs as the plain one."""
    space = LatticeSpace((3, 3), boundary='periodic', metric='manhattan')
    finals = []
    for imitation in (
        ImitationInteraction('imitation', target='players', rule=rule, schedule='synchronous', probability=0.5),
        PeerImitationInteraction('imitation', peers='players', rule=rule, schedule='synchronous', openness=0.5),
    ):
        system = System(elements=[_grid_players(space)], interactions=[imitation], random_state=SEED)
        trajectory = system.prepare().simulate(10)
        finals.append(trajectory.get_agents('players', 10).values['state'])
    np.testing.assert_array_equal(finals[1], finals[0])


def _chain(schedule: str, seed: int, ties: str = 'first', payoffs: tuple[float, ...] = (3.0, 2.0, 1.0)) -> list[float]:
    """Return the states after one step of best imitation of agents on a chain, the first holding option 1."""
    cells = [(cell,) for cell in range(len(payoffs))]
    space = LatticeSpace((len(payoffs),), boundary='fixed')
    group = _agents(space, _cells(cells), state=[1.0] + [0.0] * (len(payoffs) - 1), payoff=list(payoffs))
    imitation = ImitationInteraction(
        'imitation',
        target='players',
        rule='best',
        schedule=schedule,
        ties=ties,
    )
    system = System(elements=[group], interactions=[imitation], random_state=seed)
    trajectory = system.prepare().simulate(1)
    return trajectory.get_agents('players', 1).values['state'].tolist()


def test_agent_imitation_sequential_and_member_schedules_read_the_states_set_before():
    """Test that sequential and member imitation read the states earlier agents set, while synchronous does not."""
    assert _chain('synchronous', 0) == [1.0, 1.0, 0.0]
    assert _chain('sequential', 0) == [1.0, 1.0, 1.0]
    members = {tuple(_chain('member', seed)) for seed in range(20)}
    assert members == {(1.0, 1.0, 0.0), (1.0, 1.0, 1.0)}


def test_agent_imitation_best_rule_draws_tied_neighbours_by_the_random_ties():
    """Test that best imitation copies one fixed neighbour among ties by the first ties, and either by random ties."""
    payoffs = (3.0, 1.0, 3.0)
    assert len({_chain('synchronous', seed, 'first', payoffs)[1] for seed in range(20)}) == 1
    copies = [_chain('synchronous', seed, 'random', payoffs)[1] for seed in range(200)]
    assert np.mean(copies) == pytest.approx(0.5, abs=0.1)


def test_agent_imitation_reads_the_neighbours_of_its_layer():
    """Test that agent imitation on a layer copies the neighbours of that layer, not those of the network graph."""
    work = nx.Graph([(0, 2)])
    work.add_node(1)
    space = NetworkSpace(nx.path_graph(3), layers={'work': work})
    group = _agents(space, {'node': [0, 1, 2]}, state=[1.0, 0.0, 0.0])
    imitation = ImitationInteraction('imitation', target='players', schedule='synchronous', layer='work')
    system = System(elements=[group], interactions=[imitation])
    trajectory = system.set_params(random_state=0).prepare().simulate(1)
    assert trajectory.get_agents('players', 1).values['state'].tolist() == [0.0, 0.0, 1.0]
