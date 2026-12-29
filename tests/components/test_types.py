"""Test the `types` module of `skcomplex.components`."""

import dataclasses
import typing
from types import SimpleNamespace

import pytest
from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.spaces import LatticeSpace
from skcomplex.components.types import AgentViewProtocol, Process, RequirementsResult, SystemViewProtocol, Target
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role


def test_targets_are_symbolic_expressions_or_vectors():
    """Test that a law targets a symbolic expression or a vector of them."""
    assert typing.get_args(Target.__value__) == (Expression, FreeModuleElement)


def test_processes_may_be_nothing():
    """Test that a process may be nothing."""
    assert type(None) in typing.get_args(Process.__value__)


def test_agent_views_have_an_id_a_location_and_a_life():
    """Test that an object with the id, location, and moves of an agent is an agent view, and an id alone is not."""
    names = (
        'get_neighbor_cells',
        'get_neighbors',
        'get_agents_here',
        'get_regions_here',
        'get_displacement_to',
        'get_distance_to',
        'move_to',
        'remove',
        'create',
        'get_referenced',
        'get_lags',
        'get_value',
        'set_value',
    )
    view = SimpleNamespace(
        id=1,
        member=0,
        group='walkers',
        group_label='walkers',
        location=(0, 0),
        location_key=(0, 0),
        alive=True,
        **dict.fromkeys(names, print),
    )
    assert isinstance(view, AgentViewProtocol)
    assert not isinstance(SimpleNamespace(id=1), AgentViewProtocol)


def test_views_of_the_agent_stepper_offer_every_member_of_the_protocols() -> None:
    """Test that a rule typed by the protocols reads the members the system and agent views offer."""
    readings: list[tuple[object, ...]] = []

    def read(system: SystemViewProtocol) -> None:
        """Record what the system view and the view of the first walker offer."""
        walker = system.get_agents('walkers')[0]
        readings.append(
            (
                isinstance(system, SystemViewProtocol),
                isinstance(walker, AgentViewProtocol),
                system.round,
                system.count('walkers'),
                walker.group_label,
                walker.get_displacement_to(walker).tolist(),
                dict(system.constants),
                dict(system.inputs),
                system.get_random_empty_cell() not in {(0, 0), (1, 1)},
            ),
        )

    walkers = Element('walkers', states={'x': [0, 1], 'y': [0, 1]}, constants={'n_members': 2})
    census = Interaction('census', laws=lambda s: [DynamicLaw(target=s, update=read)])
    system = System(components=[walkers, census], space=LatticeSpace((3, 3)), random_state=0)
    system.prepare().simulate(horizon=1)
    assert readings == [(True, True, 0, 2, 'walkers', [0.0, 0.0], {}, {}, True)]


def test_empty_requirements_accept_any_time_and_space():
    """Test that an empty result accepts any time and space, and holds no roles and no laws."""
    assert RequirementsResult() == RequirementsResult(roles={}, laws=())


def test_requirements_are_frozen():
    """Test that a result cannot be changed."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        RequirementsResult().laws = ()


def test_law_and_interaction_return_requirements():
    """Test that an interaction returns a result, and a law gives its times in its tags instead."""

    class GrowthInteraction(Interaction):
        def __init__(self, label, *, target: Role = 'rabbits'):
            super().__init__(label)
            self.target = target

        def _prepare(self, s):
            super()._prepare(s)
            self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.n'), rate=1.0)]

    interaction = GrowthInteraction('growth').get_requirements()
    assert isinstance(interaction, RequirementsResult)
    assert UpdateTerm.get_tags().law_tags.time == {'discrete'}
    assert list(interaction.roles) == ['target']
