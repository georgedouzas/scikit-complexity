"""Test the `_monte_carlo_kernel` module of `skcomplex.engine.problems`."""

import numpy as np

from skcomplex.components.laws import StaticLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import Element, Interaction, System


def _driven(s):
    """Return the objective of a spin in a field that turns from down to up at `t = 1.5`, over the temperature."""
    return [
        StaticLaw(
            objective=-s.get_value('ring.s') * (s.get_value('time') - 1.5) / s.get_value('ring.T'),
            over=s.get_value('ring.s'),
        ),
    ]


def test_monte_carlo_kernel_objective_reads_the_time():
    """Test that a field that turns up at `t = 1.5` holds every spin down at first and up afterwards."""
    ring = Element('ring', values={'s': np.ones(16), 'T': 0.01}, space=LatticeSpace(16))
    field = Interaction('field', roles={'target': 'ring'}, laws=_driven)
    solver = MetropolisSolver(moves={'ring.s': 'flip'})
    system = System(components=[ring, field], solver=solver, random_state=0).prepare()
    spins = system.simulate(horizon=3).get_values('ring.s')
    assert np.all(spins[1] == -1.0)
    assert np.all(spins[3] == 1.0)
