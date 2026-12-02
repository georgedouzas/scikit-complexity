"""Test the `_cyclic` module of `skcomplex.systems.chemistry.kinetics`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.chemistry.kinetics import CyclicCellularAutomatonSystem

from .conftest import _run


def test_cyclic_cellular_automaton_advances_around_the_cycle():
    """Test that every cell of the cyclic automaton stays or moves to the following level."""
    trajectory = _run(CyclicCellularAutomatonSystem(shape=(20, 20), n_levels=8, random_state=0), until=30, dt=1)
    levels = trajectory.get_lattice('cells.level')
    steps = np.mod(levels[1:] - levels[:-1], 8)
    assert set(np.unique(steps)) <= {0.0, 1.0}
    assert steps[-1].sum() > 0


@pytest.mark.parametrize(('name', 'value'), [('shape', (0, 4)), ('n_levels', 1), ('threshold', 0)])
def test_cyclic_cellular_automaton_rejects_a_bad_parameter(name, value):
    """Test that a bad shape, number of levels, or threshold fails at prepare, naming the system and the parameter."""
    system = CyclicCellularAutomatonSystem(label='spirals', random_state=0).set_params(**{name: value})
    with pytest.raises(ValidationError, match=f"{name}.*'spirals'"):
        system.prepare()
