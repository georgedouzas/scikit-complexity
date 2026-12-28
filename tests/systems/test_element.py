"""Test the element, the system of the states and constants of a thing or group."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Element, System


def test_lone_element_runs():
    """Test that a lone element simulates, and a state that no law changes keeps its start value."""
    trajectory = Element('ball', states={'x': 10.0}).prepare().simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('ball.x'), 10.0)


def _decay(system):
    """Return the decay of the atoms of the element that holds the law, by short paths."""
    return [DynamicLaw(target=system.get_value('n', order=1), rate=-system.get_value('k') * system.get_value('n'))]


def test_element_holds_its_own_laws():
    """Test that a lone element runs the laws it holds, which name its values by short paths."""
    atoms = Element('atoms', states={'n': 1000.0}, constants={'k': 0.1}, laws=_decay).prepare()
    trajectory = atoms.simulate(horizon=10.0)
    np.testing.assert_allclose(trajectory.get_values('atoms.n')[-1], 1000.0 * np.exp(-1.0), rtol=1e-4)
    assert (atoms.states_, atoms.constants_) == (('atoms.n',), ('atoms.k',))


def test_element_law_reads_its_surroundings():
    """Test that a law of an element reads another element, and the plant grows faster where the light is higher."""
    plant = Element(
        'plant',
        states={'size': 0.0},
        laws=lambda system: [
            DynamicLaw(target=system.get_value('size', order=1), rate=system.get_value('weather.light')),
        ],
    )
    weather = Element(
        'weather',
        states={'light': 0.0},
        constants={'c': 1.0},
        laws=lambda system: [DynamicLaw(target=system.get_value('light', order=1), rate=system.get_value('c'))],
    )
    trajectory = System(components=[plant, weather]).prepare().simulate(horizon=np.arange(4.0))
    growth = np.diff(trajectory.get_values('plant.size'))
    assert np.all(np.diff(growth) > 0)
