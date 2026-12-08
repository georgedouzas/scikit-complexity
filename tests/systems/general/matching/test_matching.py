"""Test the `_matching` module of `skcomplex.systems.general.matching`."""

from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.solvers import MesaSolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Role
from skcomplex.systems.general.matching import MatchingInteraction

from .conftest import ParticipantElement


class QuotingInteraction(Interaction):
    """Quotes of the members of a group in the phase `quote`, by a rule of one member."""

    def __init__(self, label, *, target: Role, rule=None):
        super().__init__(label)
        self.target = target
        self.rule = rule

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the quoting rule of every member of the target group."""
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self.rule, phase='quote')]


def _quote_below(agent, system):
    """Quote a random reserve below the value while the requester still requests a unit."""
    agent.reserve = system.random_state.uniform(0, agent.value) if agent.quantity > 0 else 0.0


def _quote_above(agent, system):
    """Quote a random reserve above the value while the provider still provides a unit."""
    agent.reserve = system.random_state.uniform(agent.value, 200) if agent.quantity > 0 else 200.0


def _auction(size, rng):
    """Return the values, the costs, and a uniform price matching of requesters with budgets and providers."""
    values = rng.uniform(50, 200, size)
    costs = rng.uniform(0, 150, size)
    requesters = ParticipantElement('buyers', value=values, money=values, n_members=size)
    providers = ParticipantElement('sellers', value=costs, n_members=size)
    matching = MatchingInteraction(
        'auction',
        requesters='buyers',
        providers='sellers',
        rule='batch',
        cap='money',
        transfers=(('money', -1), ('goods', 1)),
        phase='clear',
    )
    quotes = [
        QuotingInteraction('bids', target='buyers', rule=_quote_below),
        QuotingInteraction('asks', target='sellers', rule=_quote_above),
    ]
    system = System(
        elements=[requesters, providers],
        interactions=[*quotes, matching],
        solver=MesaSolver(phases={'quote': {}, 'clear': {}}),
    )
    return values, costs, system


def test_match_settles_transfers_and_realises_the_surplus():
    """Test that random quotes within budgets realise most of the surplus and the transfers conserve the money."""
    values, costs, system = _auction(50, np.random.default_rng(1))
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=30)
    requesters = trajectory.get_agents('buyers', 30).values
    providers = trajectory.get_agents('sellers', 30).values
    bought, sold = requesters['goods'] > 0, providers['goods'] < 0
    realised = requesters['value'][bought].sum() - providers['value'][sold].sum()
    maximum = np.sum(np.maximum(np.sort(values)[::-1] - np.sort(costs), 0))
    assert realised > 0.9 * maximum
    assert requesters['money'].sum() + providers['money'].sum() == pytest.approx(values.sum())
    assert np.nansum(trajectory.get_values('auction.volume')) == bought.sum()
    assert np.all(requesters['quantity'][bought] == 0.0)


def test_match_reads_the_states_named_by_a_pair():
    """Test that a pair of names reads the requesters' reserve from its first state, the providers' from its second."""
    system = System(
        elements=[
            ParticipantElement('providers', reserve=5.0, n_members=1),
            ParticipantElement('requesters', reserve=1.0, value=9.0, n_members=1),
        ],
        interactions=[
            MatchingInteraction(
                'matching',
                requesters='requesters',
                providers='providers',
                rule='batch',
                reserve=('value', 'reserve'),
            ),
        ],
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=1)
    assert trajectory.get_values('matching.value')[-1] == 7.0
    assert trajectory.get_values('matching.unmatched')[-1] == 0.0


def test_init_defaults_to_random_search():
    """Test that a matching without a rule matches by random search with its default settings."""
    matching = MatchingInteraction('matching', requesters='a', providers='b')
    assert (matching.rule, matching.rule_params) == ('random-search', None)


def test_match_random_search_prices_at_the_midpoint_within_the_budget(clear):
    """Test that random search matches at the midpoint of the reserves, as much as the cap affords."""
    assert clear('random-search', {'reserve': [10.0]}, {'reserve': [2.0]}) == [(10.0, 2.0, 0.0, 1.0, 6.0)]
    matches = clear('random-search', {'reserve': [10.0], 'cap': 3.0}, {'reserve': [2.0]}, rule_params={'tries': 2})
    assert matches[0][4] == 6.0
    assert matches[0][3] == pytest.approx(0.5)


def test_match_random_search_skips_limits_that_do_not_cross(clear):
    """Test that a requester whose reserve is below the provider's reserve does not match."""
    assert clear('random-search', {'reserve': [1.0]}, {'reserve': [2.0]}, rule_params={'tries': 3}) == []


def test_match_partner_switch_settles_on_the_lowest_partner(clear):
    """Test that a requester switches to the lower provider and then keeps it as its partner."""
    params = {'sample': 1, 'intensity': 100.0}
    requesters = {'reserve': [10.0], 'quantity': 100.0, 'cap': 4.0}
    matches = clear('partner-switch', requesters, {'reserve': [5.0, 4.0], 'quantity': 100.0}, 20, params)
    assert [provider for _, provider, _, _, _ in matches[-5:]] == [4.0] * 5


def test_match_partner_switch_prices_at_the_partner_limit(clear):
    """Test that a requester matches at the reserve of its partner."""
    matches = clear('partner-switch', {'reserve': [10.0]}, {'reserve': [5.0, 4.0]}, rule_params={'sample': 2})
    assert matches == [(10.0, 4.0, 0.0, 1.0, 4.0)]


def test_match_queue_serves_the_highest_limits_at_the_lowest_providers(clear):
    """Test that a queue by reserve serves the highest requesters at the reserves of the lowest providers."""
    params = {'order': 'reserve'}
    matches = clear('queue', {'reserve': [10.0, 9.0, 1.0]}, {'reserve': [4.0, 6.0]}, rule_params=params)
    assert [(requester, price) for requester, _, _, _, price in matches] == [(10.0, 4.0), (9.0, 6.0)]


def test_match_iterative_clearing_clears_at_a_price_between_the_limits(clear):
    """Test that the tâtonnement matches every crossing pair at one price between the marginal reserves."""
    matches = clear('iterative', {'reserve': [10.0, 9.0, 1.0]}, {'reserve': [4.0, 6.0]})
    assert len(matches) == 2
    assert len({price for _, _, _, _, price in matches}) == 1
    assert all(6.0 <= price <= 9.0 for _, _, _, _, price in matches)


def test_match_iterative_clearing_matches_nothing_without_positive_limits(clear):
    """Test that offers without a positive reserve do not match."""
    assert clear('iterative', {'reserve': [0.0]}, {'reserve': [0.0]}) == []


def test_match_continuous_clearing_gives_priority_to_the_earlier_offer(clear):
    """Test that of two providers at the same reserve, the earlier one matches first."""
    providers = {'reserve': [10.0, 10.0], 'value': [0.0, 1.0]}
    matches = clear('continuous', {'reserve': [10.0]}, providers, rule_params={'arrival': 'sequential'})
    assert matches == [(10.0, 10.0, 0.0, 1.0, 10.0)]


def test_match_continuous_clearing_trades_at_the_resting_limits(clear):
    """Test that an arriving request matches the lowest resting offers first, at their reserves."""
    requesters, params = {'reserve': [11.5], 'quantity': 3.0}, {'arrival': 'sequential'}
    matches = clear('continuous', requesters, {'reserve': [12.0, 9.0, 11.0]}, rule_params=params)
    assert [price for _, _, _, _, price in matches] == [9.0, 11.0]


def test_match_batch_clearing_pairs_the_crossing_offers_at_one_price(clear):
    """Test that the highest requesters match the lowest providers at the midpoint of the last crossing pair."""
    matches = clear('batch', {'reserve': [10.0, 8.0, 3.0]}, {'reserve': [2.0, 5.0, 9.0]})
    assert len(matches) == 2
    assert {price for _, _, _, _, price in matches} == {6.5}


def test_match_batch_clearing_matches_nothing_without_crossing_limits(clear):
    """Test that reserves that never cross give no matches."""
    assert clear('batch', {'reserve': [1.0]}, {'reserve': [2.0]}) == []


def _score(first, second):
    """Return the preference of a value for another, higher for a nearer and then a lower value."""
    return -abs(first - second) - 0.01 * second


def _closeness(first, second):
    """Return the preference of a participant for another by their values."""
    return _score(first.value, second.value)


def test_match_stable_gives_the_preferred_provider_to_its_preferred_requester(clear):
    """Test that the lowest provider goes to the highest requester, which it prefers by default."""
    matches = clear('stable', {'reserve': [10.0, 12.0]}, {'reserve': [5.0, 7.0]})
    assert {(requester, provider) for requester, provider, _, _, _ in matches} == {(12.0, 5.0), (10.0, 7.0)}


def test_match_stable_leaves_no_blocking_pair(clear):
    """Test that no unmatched requester and provider both prefer each other to their partners."""
    rng = np.random.default_rng(3)
    requesters, providers = rng.uniform(0, 10, 6), rng.uniform(0, 10, 6)
    params = {'requester_preference': _closeness, 'provider_preference': _closeness}
    reserves = 1.0 + np.arange(6)
    buyers, sellers = {'reserve': reserves, 'value': requesters}, {'reserve': np.zeros(6), 'value': providers}
    matches = clear('stable', buyers, sellers, rule_params=params)
    by_limit = dict(zip(reserves, requesters, strict=True))
    partners = {by_limit[requester]: value for requester, _, value, _, _ in matches}
    reverse = {value: requester for requester, value in partners.items()}
    assert len(partners) == 6

    for requester in requesters:
        for provider in providers:
            if partners[requester] == provider:
                continue
            requester_prefers = _score(requester, provider) > _score(requester, partners[requester])
            provider_prefers = _score(provider, requester) > _score(provider, reverse[provider])
            assert not (requester_prefers and provider_prefers)


def test_match_stable_keeps_the_pairs_of_its_reference(clear):
    """Test that the pairs and their order keep values from the previous library, without what cannot match.

    The provider of reserve 20 is above every requester, the provider of reserve 6 has nothing left, and the requester
    of reserve 3 is below every provider. The requester of reserve 8 loses out to the others.
    """
    matches = clear(
        'stable',
        {'reserve': [10.0, 12.0, 8.0, 3.0, 9.0]},
        {'reserve': [5.0, 7.0, 20.0, 6.0], 'quantity': [2.0, 1.0, 1.0, 0.0]},
    )
    assert matches == [(12.0, 5.0, 0.0, 1.0, 5.0), (10.0, 5.0, 0.0, 1.0, 5.0), (9.0, 7.0, 0.0, 1.0, 7.0)]


def test_match_stable_keeps_the_pairs_of_its_reference_with_preferences(clear):
    """Test that preferences and larger capacities keep the pairs and their order from the previous library."""
    matches = clear(
        'stable',
        {'reserve': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0], 'value': [1.0, 4.0, 9.0, 2.0, 7.0, 5.0]},
        {'reserve': [0.0, 1.0, 2.0], 'value': [3.0, 6.0, 8.0], 'quantity': [1.0, 3.0, 1.0]},
        rule_params={'requester_preference': _closeness, 'provider_preference': _closeness},
    )
    assert matches == [
        (13.0, 0.0, 3.0, 1.0, 0.0),
        (15.0, 1.0, 6.0, 1.0, 1.0),
        (14.0, 1.0, 6.0, 1.0, 1.0),
        (11.0, 1.0, 6.0, 1.0, 1.0),
        (12.0, 2.0, 8.0, 1.0, 2.0),
    ]


def _lowest_limit(requester, provider):
    """Return the score of a provider, higher for a lower reserve."""
    del requester
    return -provider.reserve


def test_match_partners_takes_the_lowest_feasible_limit(clear):
    """Test that every requester takes the provider of the lowest reserve it accepts, at the provider's reserve."""
    matches = clear(
        'partner',
        {'reserve': [10.0, 10.0]},
        {'reserve': [3.0, 5.0, 12.0]},
        rule_params={'choice': 'score', 'score': _lowest_limit, 'value': 'provider'},
    )
    assert sorted((provider, value) for _, provider, _, _, value in matches) == [(3.0, 3.0), (5.0, 5.0)]


def test_match_partners_takes_the_provider_of_the_highest_score(clear):
    """Test that requesters take the provider of the highest score instead of the lowest reserve."""
    params = {'choice': 'score', 'score': lambda requester, provider: provider.value, 'value': 'requester'}
    matches = clear('partner', {'reserve': [10.0]}, {'reserve': [3.0, 5.0], 'value': [1.0, 2.0]}, rule_params=params)
    assert [(provider, value) for _, provider, _, _, value in matches] == [(5.0, 10.0)]


def test_match_partners_respects_the_capacity_of_providers(clear):
    """Test that a provider of capacity one takes one requester although it offers more."""
    params = {'choice': 'score', 'score': _lowest_limit, 'capacity': 'value', 'value': 'provider'}
    providers = {'reserve': [1.0, 2.0], 'quantity': 5.0, 'value': 1.0}
    matches = clear('partner', {'reserve': [10.0, 10.0, 10.0]}, providers, rule_params=params)
    assert sorted(provider for _, provider, _, _, _ in matches) == [1.0, 2.0]


def test_match_partners_considers_local_cells_and_distances_only():
    """Test that requesters match only with providers in their cell or around it, or within a distance."""
    for candidates, expected in (('local', 1.0), (1.5, 1.0), ('all', 2.0)):
        space = LatticeSpace((5, 5), metric='chebyshev', boundary='fixed')
        requesters = Element('requesters', values={'reserve': 10.0, 'x': [0, 4], 'y': [0, 4]}, n_members=2, space=space)
        providers = Element(
            'providers',
            values={'reserve': 1.0, 'quantity': 2.0, 'x': [1], 'y': [1]},
            n_members=1,
            space=space,
        )
        matching = MatchingInteraction(
            'matching',
            requesters='requesters',
            providers='providers',
            rule='partner',
            rule_params={'candidates': candidates},
        )
        system = System(elements=[requesters, providers], interactions=[matching], space=space, random_state=0)
        trajectory = system.prepare().simulate(horizon=1)
        assert trajectory.get_values('matching.volume')[-1] == pytest.approx(expected)


def test_check_rejects_a_transfer_without_a_sign():
    """Test that a transfer whose sign is neither -1 nor 1 raises an error."""
    matching = MatchingInteraction('matching', requesters='a', providers='b', transfers=(('money', 2),))
    with pytest.raises(ValidationError, match='sign'):
        matching.prepare()


@pytest.mark.parametrize(
    ('rule', 'params', 'message'),
    [(1.0, None, 'Unknown rule'), ('queue', {'order': 'bid'}, 'Unknown order')],
)
def test_check_rejects_a_rule_that_is_not_a_valid_named_rule(rule, params, message):
    """Test that a rule that is no named rule, or one with an invalid setting, raises an error."""
    matching = MatchingInteraction('matching', requesters='a', providers='b', rule=rule, rule_params=params)
    with pytest.raises(ValidationError, match=message):
        matching.prepare()


def _reversed_pairs(requesters, providers, rng, capacity):
    """Return every requester paired with the provider at the mirrored position."""
    del rng, capacity
    return list(zip(requesters, reversed(providers), strict=True))


def test_match_custom_rule_settles_the_pairs_of_a_function_at_the_midpoint(clear):
    """Test that a pairing function as the rule matches the pairs it returns at the midpoint of their reserves."""
    matches = clear(_reversed_pairs, {'reserve': [10.0, 8.0]}, {'reserve': [2.0, 4.0]})
    assert sorted(matches) == [(8.0, 2.0, 0.0, 1.0, 5.0), (10.0, 4.0, 0.0, 1.0, 7.0)]


def test_check_rejects_an_unknown_rule_naming_the_rules_and_functions():
    """Test that a rule that is neither a named rule nor a function raises an error naming the owner and both."""
    with pytest.raises(ValidationError, match=r"'matching'.*'random-search'.*'stable', a function"):
        MatchingInteraction('matching', requesters='a', providers='b', rule='greedy').prepare()


def test_match_rejects_a_misspelled_state_instead_of_defaulting_it():
    """Test that a cap state the requesters lack raises an error naming it instead of leaving them unbounded."""
    _, _, system = _auction(5, np.random.default_rng(1))
    system.set_params(auction__cap='mony')
    with pytest.raises(ValidationError, match="no state 'mony'"):
        system.set_params(random_state=0).prepare().simulate(horizon=1)


def test_match_partner_rule_settles_the_pairs_at_the_midpoint(clear):
    """Test that the partner rule pairs every requester and matches at the midpoint of the reserves by default."""
    matches = clear('partner', {'reserve': [10.0]}, {'reserve': [2.0]})
    assert matches == [(10.0, 2.0, 0.0, 1.0, 6.0)]


def test_match_partners_rejects_a_provider_above_the_limit_of_the_requester(clear):
    """Test that the partner rule pairs no requester with a provider whose reserve it does not accept."""
    assert clear('partner', {'reserve': [1.0]}, {'reserve': [2.0]}) == []


def test_on_match_receives_every_match_as_keyword_arguments():
    """Test that `on_match` receives every match as keyword arguments.

    The keywords are the requester, the provider, the quantity, the value, and the system.
    """
    received = []
    matching = MatchingInteraction(
        'matching',
        requesters='requesters',
        providers='providers',
        rule='batch',
        on_match=lambda **match: received.append(sorted(match)),
    )
    system = System(
        elements=[
            ParticipantElement('providers', reserve=2.0, n_members=1),
            ParticipantElement('requesters', reserve=10.0, n_members=1),
        ],
        interactions=[matching],
        random_state=0,
    )
    system.prepare().simulate(horizon=1)
    assert received == [['provider', 'quantity', 'requester', 'system', 'value']]


@pytest.mark.parametrize(
    ('rule', 'params', 'message'),
    [
        ('random-search', {'value': 'bid'}, "Unknown value 'bid' in the rule_params of 'matching'"),
        ('continuous', {'arrival': 'bid'}, 'Unknown arrival'),
        ('stable', {'value': 'bid'}, 'Unknown value'),
        ('partner', {'value': 'bid'}, 'Unknown value'),
        ('partner', {'candidates': 0.0}, "'matching' hold invalid partner settings.*positive"),
        ('partner', {'choice': 'score'}, 'score'),
        ('batch', {'tries': 2}, "Unknown key 'tries' in the rule_params of 'matching'.*no settings"),
        ('queue', {'tries': 2}, "Unknown key 'tries'.*'queue' takes 'order'"),
        (_reversed_pairs, {'tries': 2}, "Unknown key 'tries'"),
        ('queue', [('order', 'reserve')], 'Give a dict'),
    ],
)
def test_check_rejects_invalid_rule_params(rule, params, message):
    """Test that an unknown key, an unknown option, and a bad partner setting raise an error naming the owner."""
    matching = MatchingInteraction('matching', requesters='a', providers='b', rule=rule, rule_params=params)
    with pytest.raises(ValidationError, match=message):
        matching.prepare()


def test_queue_in_a_fixed_order_draws_no_random_numbers():
    """Test that only a queue in a fixed order makes the matching deterministic."""
    fixed = MatchingInteraction('m', requesters='a', providers='b', rule='queue', rule_params={'order': 'reserve'})
    assert fixed.get_tags().system_tags.randomness != 'stochastic'
    queue = MatchingInteraction('m', requesters='a', providers='b', rule='queue')
    assert queue.get_tags().system_tags.randomness == 'stochastic'


def _count_fees(requester, provider, quantity, value, system):
    """Add the fee of the matching to the unused cap of the requester of a match."""
    requester.cap += system.get_parameter('fee')


@pytest.mark.parametrize('fee', [1.0, 2.0])
def test_match_functions_read_the_parameters_of_the_interaction(fee):
    """Test that a function run after every match reads the fee of the matching, which `set_params` sets."""
    _, _, system = _auction(20, np.random.default_rng(1))
    system.elements[0].set_params(cap=np.zeros(20))
    system.interactions[-1].set_params(on_match=_count_fees, params={'fee': 0.0})
    trajectory = system.set_params(random_state=0, auction__fee=fee).prepare().simulate(horizon=5)
    caps = trajectory.get_agents('buyers', 5).values['cap']
    matches = np.nansum(trajectory.get_values('auction.volume'))
    assert matches > 0
    assert caps.sum() == pytest.approx(fee * matches)
