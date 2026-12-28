"""Test the interaction, the system of laws that change the values of elements."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.spaces import NetworkSpace
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import PerMember


def test_lone_interaction_runs():
    """Test that a lone interaction with constants has a static run that lists its constants."""
    field = Interaction('field', constants={'g': 9.81}).prepare()
    assert field.constants_ == ('field.g',)
    assert field.states_ == ()


@pytest.mark.parametrize(
    ('component', 'held', 'other'),
    [
        (Element('ball', states={'x': 1.0}, components=[Interaction('gravity')]), 'element', 'interaction'),
        (Interaction('forces', components=[Element('ball', states={'x': 1.0})]), 'interaction', 'element'),
    ],
)
def test_named_use_rejects_a_component_of_another_kind(component, held, other):
    """Test that an element holds elements only and an interaction interactions only, with an error naming both."""
    pattern = rf"holds the {other} .*, but an {held} holds {held}s only\. A System holds components of every kind"
    with pytest.raises(ValidationError, match=pattern):
        component.prepare()


def _predation(system):
    """Return the growth of the foxes that eat the rabbits."""
    rate = system.get_value('a') * system.get_value('rabbits.n') * system.get_value('foxes.n')
    return [DynamicLaw(target=system.get_value('foxes.n', order=1), rate=rate)]


def test_participants_come_from_the_paths():
    """Test that the participants of an interaction are the components its laws name, in sorted order."""
    predation = Interaction('predation', constants={'a': 0.1}, laws=_predation)
    rabbits, foxes = Element('rabbits', states={'n': 10.0}), Element('foxes', states={'n': 2.0})
    System(components=[rabbits, foxes, predation]).prepare()
    assert predation.participants_ == ('foxes', 'rabbits')


def test_field_has_no_participants():
    """Test that an interaction whose laws name no other component has no participants."""
    assert Interaction('field', constants={'g': 9.81}).prepare().participants_ == ()


def test_contacts_end_with_a_person_and_the_people_go_on():
    """Test that the contacts at the edges of a removed person end in the same step, and the others go on."""
    space = NetworkSpace(nx.complete_graph(6))
    people = Element('people', values={'x': [1.0] * 6}, space=space)
    contacts = Element('contacts', space=space, on='edges')
    removal = Interaction(
        'removal',
        roles={'target': 'people'},
        laws=lambda system: [UpdateTerm(None, 0.2, request='remove-node')],
    )
    system = System(components=[people, contacts, removal], random_state=0).prepare()
    trajectory = system.simulate(horizon=np.arange(6))
    alive = np.asarray(trajectory.get_values('people._active')).sum(axis=1)
    edges = np.asarray(trajectory.get_values('contacts._active')).sum(axis=1)
    assert alive[-1] < alive[0]
    np.testing.assert_array_equal(edges, alive * (alive - 1) / 2)


def _logistic(system):
    """Return the logistic map of every member of the group `map` at its own rate `r`."""
    x = system.get_value('map.x')
    return [DynamicLaw(target=x, update=system.get_value('r') * x * (1 - x))]


def test_constant_per_member_holds_one_value_per_member():
    """Test that a `PerMember` entry of `constants` gives each member its own value and stays one under `set_params`."""
    logistic = Interaction('logistic', constants={'r': PerMember('map', [2.5, 3.2, 3.9])}, laws=_logistic)
    maps = Element('map', states={'x': [0.2] * 3}, constants={'n_members': 3})
    system = System(components=[maps, logistic]).prepare()
    end = system.simulate(horizon=1).get_values('map.x')[-1]
    np.testing.assert_allclose(end, [r * 0.2 * 0.8 for r in (2.5, 3.2, 3.9)])
    system.set_params(logistic__r=[3.0, 3.0, 3.0])
    assert logistic.constants == {'r': PerMember('map', [3.0, 3.0, 3.0])}
