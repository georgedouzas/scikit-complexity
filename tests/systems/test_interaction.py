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
    people = Element('people', states={'x': [1.0] * 6}, space=space)
    contacts = Element('contacts', space=space.get_cells('edges'))
    removal = Interaction(
        'removal',
        constants={'p': PerMember('people', 0.2)},
        laws=lambda system: [UpdateTerm(None, system.get_value('p'), request='remove-node')],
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


def _hebb(system):
    """Return the growth of a synapse by the product of the activities at its two ends."""
    activity = system.get_value('neurons.x', at='source') * system.get_value('neurons.x', at='target')
    return [DynamicLaw(target=system.get_value('w', order=1), rate=activity)]


def test_synapse_strength():
    """Test that an interaction on the edges of a network holds one state per edge, named through its label."""
    network = NetworkSpace(nx.path_graph(4))
    neurons = Element('neurons', states={'x': [1.0, 1.0, 0.0, 0.0]}, space=network)
    synapse = Interaction('synapse', states={'w': 0.0}, space=network.get_cells('edges'), laws=_hebb)
    trajectory = System(components=[neurons, synapse]).prepare().simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('synapse.w')[-1], [1.0, 0.0, 0.0])


def _caution(system):
    """Return the caution that rises with the infected and the infection that it slows."""
    infected, caution = system.get_value('people.i'), system.get_value('caution')
    return [
        DynamicLaw(target=system.get_value('caution', order=1), rate=system.get_value('rise') * infected),
        DynamicLaw(target=system.get_value('people.i', order=1), rate=infected / (1 + caution)),
    ]


def test_interaction_holds_a_state_and_a_constant():
    """Test that an interaction holds one state and one constant, read by their names alone or through its label."""
    behaviour = Interaction('behaviour', states={'caution': 0.0}, constants={'rise': 2.0}, laws=_caution)
    system = System(components=[Element('people', states={'i': 1.0}), behaviour]).prepare()
    assert 'behaviour.caution' in system.states_
    trajectory = system.simulate(horizon=1.0)
    assert trajectory.get_values('behaviour.caution')[-1] > 0.0
    assert trajectory.get_values('people.i')[-1] < np.exp(1.0)


def test_interaction_with_a_state_runs_alone():
    """Test that an interaction that holds its own state simulates with no other component."""

    def decay(system):
        return [DynamicLaw(target=system.get_value('n', order=1), rate=-system.get_value('n'))]

    trajectory = Interaction('decay', states={'n': 1.0}, laws=decay).prepare().simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('decay.n')[-1], np.exp(-1.0), rtol=1e-3)


def test_a_force_field():
    """Test that an interaction of interactions gives its constants to the laws of its components by name alone."""

    def attract(system):
        return [
            DynamicLaw(
                target=system.get_value('gas.x', order=1),
                rate=-system.get_value('cutoff') * system.get_value('gas.x'),
            ),
        ]

    field = Interaction(
        'force_field',
        constants={'cutoff': 1.2},
        components=[Interaction('lennard_jones', laws=attract)],
    )
    trajectory = System(components=[Element('gas', states={'x': 1.0}), field]).prepare().simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('gas.x')[-1], np.exp(-1.2), rtol=1e-3)


def _count_while_present(system):
    """Return a count that adds the value of the third person every step."""
    n = system.get_value('watcher.n')
    return [DynamicLaw(target=n, update=n + system.get_value('people.x', member=2))]


def _remove_people(system):
    """Return the removal of a random person with the probability `p` every step."""
    return [UpdateTerm(None, system.get_value('p'), request='remove-node')]


def _count_steps(system):
    """Return a count of the steps that reads the third person and adds one every step."""
    n, person = system.get_value('n'), system.get_value('people.x', member=2)
    return [DynamicLaw(target=n, update=n + 1 + 0 * person)]


def test_interaction_ends_with_the_member_it_reads():
    """Test that an interaction that reads one member stops when that member is removed, and an element goes on."""
    people = Element('people', states={'x': [1.0] * 6}, space=NetworkSpace(nx.complete_graph(6)))
    removal = Interaction('removal', constants={'p': PerMember('people', 0.3)}, laws=_remove_people)
    watcher = Element('watcher', states={'n': 0.0})
    keeper = Element('keeper', states={'n': 0.0}, laws=_count_steps)
    watch = Interaction('watch', laws=_count_while_present)
    system = System(components=[people, removal, watcher, keeper, watch], random_state=0).prepare()
    trajectory = system.simulate(horizon=np.arange(12))
    active = np.asarray(trajectory.get_values('people._active'))[:, 2]
    assert active[-1] == 0.0
    np.testing.assert_array_equal(np.diff(trajectory.get_values('watcher.n')), active[:-1])
    np.testing.assert_array_equal(np.diff(trajectory.get_values('keeper.n')), np.ones(11))


def test_a_bare_label_reads_the_whole_component():
    """Test that a path of a label alone gives the component, whose values a law reads as attributes."""
    growth = Interaction(
        'growth',
        constants={'r': 0.5},
        laws=lambda s: [DynamicLaw(target=s.get_value('prey').x.diff(s.get_value('time')), rate=s.get_value('r'))],
    )
    trajectory = System(components=[Element('prey', states={'x': 1.0}), growth]).prepare().simulate(horizon=1.0)
    np.testing.assert_allclose(trajectory.get_values('prey.x')[-1], 1.5)
