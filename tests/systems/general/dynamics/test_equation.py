"""Test the `_equation` module of `skcomplex.systems.general.dynamics`."""

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.systems import System
from skcomplex.systems.general.dynamics import EquationInteraction


def test_equations_of_several_states_share_their_parameters():
    """Test that two rates that read one parameter compile it once, and `set_params` moves it."""
    equations = EquationInteraction(
        'equations',
        target='pair',
        equations={'x': lambda s: -s.k * s.target.x, 'y': lambda s: -s.k * s.target.y},
        params={'k': 0.5},
    )
    system = System(elements=[Element('pair', values={'x': 1.0, 'y': 2.0})], interactions=[equations])
    assert system.prepare().parameters_ == ('equations.k',)
    trajectory = system.set_params(equations__k=1.0).prepare().simulate(horizon=np.arange(2.0))
    assert trajectory.get_values('pair.y')[-1] == pytest.approx(2.0 * np.exp(-1.0), rel=1e-5)


def test_equations_take_a_noise_and_a_next_value():
    """Test that a noise makes the rates stochastic, and that a discrete equation is an update."""
    noisy = EquationInteraction('equations', target='bead', equations={'x': lambda s: -s.target.x}, noises={'x': 0.1})
    assert noisy.get_tags().system_tags.laws == frozenset({'rate', 'noise'})
    step = EquationInteraction('equations', target='bead', equations={'x': lambda s: s.target.x / 2}, time='discrete')
    system = System(elements=[Element('bead', values={'x': 1.0})], interactions=[step])
    assert system.prepare().simulate(horizon=2).get_values('bead.x').tolist() == [1.0, 0.5, 0.25]
