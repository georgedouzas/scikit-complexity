"""Test the `_policy_rule` module of `skcomplex.systems.economics.common.policy`."""

import numpy as np
import pytest

from skcomplex.core.components import Observable
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.errors import SimulationError, ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Role
from skcomplex.systems.economics.common.policy import PolicyRuleInteraction


class CountInteraction(Interaction):
    """Counting of counters whose level rises by one every step."""

    def __init__(self, label: str, *, target: Role = 'counters') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context=None):
        """Set the counting rule."""
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self.count)]

    def count(self, agent, system):
        """Raise the level by one."""
        agent.level += 1


class ControllerInteraction(PolicyRuleInteraction):
    """Feedback that raises its rate whenever the total level exceeds the target."""

    reports = ('total',)

    def __init__(
        self,
        label: str,
        *,
        rule=None,
        phase: str | None = None,
        rate: float = 0.0,
        target: float = 5.0,
    ) -> None:
        super().__init__(label, rule=rule, phase=phase)
        self.rate = rate
        self.target = target

    def act(self, system):
        """Report the total and raise the rate when it exceeds the target."""
        total = system.get_observable('total')
        system.report('total', total)
        if total > self.target:
            system.set_parameter('rate', system.get_parameter('rate') + 1.0)


def _report_total(system):
    """Report an undeclared value."""
    system.report('total', 1.0)


def test_act_changes_a_parameter_only_above_the_target():
    """Test that the rate changes only at the rounds where the observable exceeds the target."""
    system = System(
        elements=[Element('counters', values={'level': 0.0}, size=1)],
        interactions=[CountInteraction('count'), ControllerInteraction('controller')],
    )
    observables = [Observable('total', group='counters', variable='level', reduce='sum')]
    trajectory = system.set_params(random_state=0, observables=observables).prepare().simulate(until=10)
    totals = trajectory.get_values('controller.total')[1:]
    changes = np.diff(trajectory.get_values('controller.rate'))
    np.testing.assert_array_equal(changes, (totals > 5.0).astype(float))


def test_act_raises_for_an_undeclared_report():
    """Test that reporting a name the feedback does not declare raises an error."""
    system = System(
        elements=[Element('participants', values={'level': 0.0}, size=1)],
        interactions=[
            CountInteraction('count', target='participants'),
            PolicyRuleInteraction('reader', rule=_report_total),
        ],
    )
    with pytest.raises(SimulationError, match='declare'):
        system.prepare().simulate(until=1)


def test_act_raises_without_a_rule():
    """Test that a feedback with neither a rule nor its own `act` raises an error."""
    system = System(
        elements=[Element('participants', values={'level': 0.0}, size=1)],
        interactions=[CountInteraction('count', target='participants'), PolicyRuleInteraction('reader')],
    )
    with pytest.raises(ValidationError, match='no rule'):
        system.prepare().simulate(until=1)
