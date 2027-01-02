"""Test the `agents` module."""

from skcomplex.engine.compile._agents import AgentsPass
from skcomplex.systems import Element, Interaction


def test_agents_pass_runs_no_rules_of_plain_components():
    """Test that a plain element and an interaction run no rules of their own."""
    assert not AgentsPass._runs_rules(Element('walker', constants={'x': 0.0}))
    assert not AgentsPass._runs_rules(Interaction('walk'))
