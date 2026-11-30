"""Test the `_requirements_result` module of `skcomplex.core.components.laws`."""

import dataclasses

import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw, RequirementsResult, UpdateLaw


def test_empty_requirements_accept_any_time_and_space():
    """Test that an empty result accepts any time and space, and holds no roles and no laws."""
    assert RequirementsResult() == RequirementsResult(roles={}, laws=())


def test_requirements_are_frozen():
    """Test that a result cannot be changed."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        RequirementsResult().laws = ()


def test_law_and_interaction_return_requirements():
    """Test that an interaction returns a result, and a law gives its times in its tags instead."""
    growth = Interaction('growth', roles={'target': 'rabbits'}, laws=lambda s: [RateLaw(var('n'), 1.0)])
    interaction = growth.get_requirements()
    assert isinstance(interaction, RequirementsResult)
    assert UpdateLaw.get_tags().law_tags.time == {'discrete'}
    assert list(interaction.roles) == ['target']
