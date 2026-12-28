"""Test the `_agents_problem` module of `skcomplex.engine.compile`."""

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import BackendError
from skcomplex.systems import Element, Interaction, System


def _turn(agent, system):
    """Turn the complex value of an agent by a quarter."""
    agent.z = agent.z * 1j


def test_mesa_backend_rejects_complex_agent_state():
    """Test that an agent type with a complex state names the state and the Mesa backend."""
    walkers = Element('walkers', values={'z': np.zeros(3, dtype=complex)}, n_members=3)
    rule = Interaction(
        'turn',
        roles={'target': 'walkers'},
        laws=lambda s: [DynamicLaw(target=s.get_value('walkers'), update=_turn)],
    )
    with pytest.raises(BackendError, match=r'walkers.*complex state z.*Mesa'):
        System(components=[walkers, rule]).prepare()
