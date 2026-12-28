"""Test the element, the system of the states and constants of a thing or group."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.errors import ParamError, ValidationError
from skcomplex.systems import Element, Interaction, System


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


def test_element_declares_its_states_and_constants():
    """Test that an element names its states and constants by kind before any system prepares it."""
    ball = Element('ball', states={'x': 10.0}, constants={'m': 1.0})
    assert list(ball.get_states()) == ['x']
    assert {name: fields['kind'] for name, fields in ball.get_declarations().items()} == {
        'x': 'state',
        'm': 'constant',
    }


def test_declared_state_with_no_law_keeps_its_start_value():
    """Test that a state no law changes is a state with a trajectory that keeps its start value."""
    gravity = Interaction(
        'gravity',
        constants={'g': 9.81},
        laws=lambda system: [
            DynamicLaw(target=system.get_value('ball.x', order=2), rate=-system.get_value('gravity.g')),
        ],
    )
    system = System(components=[Element('ball', states={'x': 10.0, 'y': 3.0}), gravity]).prepare()
    assert set(system.states_) == {'ball.x', "ball.x'", 'ball.y'}
    trajectory = system.simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('ball.y'), 3.0)
    np.testing.assert_allclose(trajectory.get_values("ball.x'")[-1], -9.81, rtol=1e-4)


def test_law_that_changes_a_constant_raises_an_error():
    """Test that a law changing a value given in `constants` raises an error that names the law and the fix."""
    loss = Interaction(
        'loss',
        laws=lambda system: [DynamicLaw(target=system.get_value('ball.m', order=1), rate=-0.1)],
    )
    ball = Element('ball', states={'x': 1.0}, constants={'m': 1.0})
    with pytest.raises(ParamError, match=r"laws of loss change ball\.m.*Move 'm' into states"):
        System(components=[ball, loss]).prepare()


def _breed(agent, system):
    """Create one offspring of an agent."""
    agent.create()


def test_number_of_members_is_a_state_that_rules_change():
    """Test that a group whose number of members is a state doubles when every member has one offspring a step."""
    herd = Element('herd', states={'n_members': 10})
    breeding = Interaction(
        'breeding',
        roles={'target': 'herd'},
        laws=lambda system: [DynamicLaw(target=system.get_value('herd'), update=_breed)],
    )
    trajectory = System(components=[herd, breeding], random_state=0).prepare().simulate(horizon=3)
    assert trajectory.get_values('herd.n_members').tolist() == [10.0, 20.0, 40.0, 80.0]


def test_number_of_members_comes_from_the_sites():
    """Test that a value per site gives one member per site, and a value of another length raises an error."""
    lattice = Element('lattice', states={'u': [0.0, 1.0, 2.0, 3.0, 4.0]}, space=LatticeSpace((5,))).prepare()
    assert lattice.states_ == ('lattice.u[i]',)
    group = Element('group', states={'a': [0.0, 1.0, 2.0], 'b': [1.0, 2.0]}, constants={'n_members': 3})
    with pytest.raises(ValidationError, match="has 3 members but its value 'b' has 2 entries"):
        group.prepare()


def test_element_reads_its_surroundings():
    """Test that an element grows by a law that reads the light of another element, faster where the light is higher."""

    def grow(system):
        return [DynamicLaw(target=system.get_value('plant.size', order=1), rate=system.get_value('weather.light'))]

    weather = Element('weather', states={'light': 0.0})

    def brighten(system):
        return [DynamicLaw(target=system.get_value('weather.light', order=1), rate=1.0)]

    plant = Element('plant', states={'size': 0.0}, laws=grow)
    trajectory = System(components=[weather, Element('sun', laws=brighten), plant]).prepare().simulate(horizon=2.0)
    size = np.asarray(trajectory.get_values('plant.size'), dtype=float)
    assert np.all(np.diff(np.diff(size)) > 0)


def test_a_molecule():
    """Test that an element of atom elements binds a role as an element, and a path reads an atom through it."""
    atoms = [Element(name, states={'x': float(place)}) for place, name in enumerate(('o', 'h1', 'h2'))]
    water = Element('water', components=atoms)

    def pull(system):
        return [DynamicLaw(target=system.get_value('water.h1.x', order=1), rate=-system.get_value('water.h1.x'))]

    system = System(components=[water, Interaction('pull', roles={'body': 'water'}, laws=pull)]).prepare()
    assert set(system.states_) == {'water__o.x', 'water__h1.x', 'water__h2.x'}
    trajectory = system.simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('water__h1.x')[-1], np.exp(-1.0), rtol=1e-3)
