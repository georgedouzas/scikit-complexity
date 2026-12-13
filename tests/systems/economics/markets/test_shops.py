"""Test the `_shops` module of `skcomplex.systems.economics.markets`."""

from typing import ClassVar

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import MesaSolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Observable, Role
from skcomplex.systems.economics.common.policy import PolicyRuleInteraction
from skcomplex.systems.economics.markets import PriceAdjustmentInteraction, ShopsSystem


class ShopElement(Element):
    """Shop with a price and the drift of its price."""

    def __init__(self, label: str, *, price: float = 1.0, drift: float = 0.03, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.price = price
        self.drift = drift


class InflationInteraction(Interaction):
    """Pricing of shops whose price grows by a drift and noise, slowed by the interest rate."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context=None):
        """Set the pricing of every shop as its rule."""
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self.inflate)]

    def inflate(self, agent, system):
        """Raise the price."""
        agent.price *= 1 + agent.drift + system.random_state.normal(0, 0.02) - system.parameters['bank.rate']


class CentralBankInteraction(PolicyRuleInteraction):
    """Central bank that raises its rate whenever inflation of the price level exceeds the target."""

    _reports: ClassVar[tuple[str, ...]] = ('inflation',)

    def __init__(
        self,
        label: str,
        *,
        phase: str | None = None,
        rate: float = 0.0,
        target: float = 0.02,
    ) -> None:
        super().__init__(label, phase=phase)
        self.rate = rate
        self.target = target

    def _act(self, system):
        """Measure inflation and raise the rate above the target."""
        level = system.get_observable('price_level')
        inflation = level / system.storage.get('level', 1.0) - 1
        system.storage['level'] = level
        system.report('inflation', inflation)
        if inflation > system.get_parameter('target'):
            system.set_parameter('rate', system.get_parameter('rate') + 0.005)


class QuoteElement(Element):
    """Holder of a quote `x` and a goal `goal`."""

    def __init__(
        self,
        label: str,
        *,
        x: object = 1.0,
        goal: object = 2.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.goal = goal


def _run(element: Element, adjustment: PriceAdjustmentInteraction, until: int) -> TrajectoryResult:
    """Return the trajectory of an element whose quote a price adjustment steps."""
    system = System(elements=[element], interactions=[adjustment], random_state=0)
    return system.prepare().simulate(horizon=until)


def _crowded(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
    """Return a signal that is positive while the quotes of the group sum to less than 2.5."""
    return 2.5 - sum(other.x for other in system.get_agents('target'))


def test_interest_rate_rule():
    """The interest rate changes only at steps where inflation exceeds the target."""
    system = System(
        elements=[ShopElement('shops', n_members=20)],
        interactions=[InflationInteraction('pricing', target='shops'), CentralBankInteraction('bank', phase='policy')],
        solver=MesaSolver(phases={'policy': {}}),
    )
    observables = [Observable('price_level', group='shops', variable='price')]
    trajectory = system.set_params(random_state=0, observables=observables).prepare().simulate(horizon=40)
    rate, inflation = trajectory.get_values('bank.rate'), trajectory.get_values('bank.inflation')
    changed = np.diff(rate) != 0
    assert changed.any()
    assert not changed.all()
    np.testing.assert_array_equal(changed, inflation[1:] > 0.02)
    assert np.isnan(inflation[0])


@pytest.mark.slow
def test_digital_market_closes_shops_and_lowers_prices():
    """Test that shopping online leaves fewer shops, a larger leader, and lower prices than shopping in person."""
    local = ShopsSystem(online=0.0, random_state=0).prepare().simulate(horizon=100)
    digital = ShopsSystem(online=1.0, random_state=0).prepare().simulate(horizon=100)
    assert digital.get_values('open_shops')[-1] < local.get_values('open_shops')[-1]
    assert digital.get_values('concentration')[-1] > 2 * local.get_values('concentration')[-1]
    assert digital.get_values('mean_price')[50:].mean() < local.get_values('mean_price')[50:].mean()


def test_price_adjustment_steps_multiplicatively_up_to_the_bound():
    """Test that the multiplicative stepping moves by the relative step towards the sign of the signal, in bounds."""
    search = PriceAdjustmentInteraction(
        'search',
        target='quote',
        state='x',
        signal=lambda s: s.target.goal - s.target.x,
        step=0.5,
        upper=2.0,
    )
    assert _run(QuoteElement('quote'), search, 3).get_values('quote.x').tolist() == [1.0, 1.5, 2.0, 2.0]


def test_price_adjustment_steps_additively_and_stops_at_a_zero_signal():
    """Test that the additive stepping steps by the step and stays where the signal is zero."""
    search = PriceAdjustmentInteraction(
        'search',
        target='quote',
        state='x',
        signal=lambda s: s.target.goal - s.target.x,
        step=0.5,
        stepping='additive',
    )
    assert _run(QuoteElement('quote', x=3.0), search, 3).get_values('quote.x').tolist() == [3.0, 2.5, 2.0, 2.0]


def test_price_adjustment_schedule_steps_every_agent_within_its_bound():
    """Test that a rule of a schedule steps every agent by its own step and keeps it above its lower bound."""
    quotes = QuoteElement('quotes', x=[1.0, 4.0], goal=[0.0, 8.0], n_members=2)
    search = PriceAdjustmentInteraction(
        'search',
        target='quotes',
        state='x',
        signal=lambda agent, system: agent.goal - agent.x,
        step=lambda agent, system: 0.5,
        lower=lambda agent, system: 0.8,
        schedule='synchronous',
    )
    trajectory = _run(quotes, search, 2)
    assert trajectory.get_agents('quotes', 1).values['x'].tolist() == pytest.approx([0.8, 6.0])
    assert trajectory.get_agents('quotes', 2).values['x'].tolist() == pytest.approx([0.8, 9.0])


@pytest.mark.parametrize(
    ('schedule', 'expected'),
    [('synchronous', [2.0, 2.0]), ('sequential', [2.0, 0.0]), ('member', [0.0, 2.0])],
)
def test_price_adjustment_agent_schedules_read_the_states_set_before(schedule, expected):
    """Test that sequential and member steps read the quotes earlier agents set, while synchronous steps do not."""
    quotes = QuoteElement('quotes', x=[1.0, 1.0], n_members=2)
    search = PriceAdjustmentInteraction(
        'search',
        target='quotes',
        state='x',
        signal=_crowded,
        step=1.0,
        stepping='additive',
        schedule=schedule,
    )
    values = _run(quotes, search, 1).get_agents('quotes', 1).values['x'].tolist()
    assert sorted(values) == sorted(expected)
    if schedule == 'sequential':
        assert values == expected


@pytest.mark.parametrize(
    'arguments',
    [{'stepping': 'power'}, {'signal': 1.0}, {'schedule': 'parallel'}],
)
def test_check_rejects_invalid_arguments(arguments):
    """Test that an unknown stepping or schedule, or a signal that is not callable, fails."""
    settings = {'signal': lambda s: 1, **arguments}
    with pytest.raises(ValidationError):
        PriceAdjustmentInteraction('search', target='quote', state='x', **settings).prepare()
