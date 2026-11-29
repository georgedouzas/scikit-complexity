"""Test the `_requirements_result` module of `skcomplex.core.components.laws`."""

import dataclasses

import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw, RequirementsResult, UpdateLaw
from skcomplex.core.components.spaces import LatticeSpace


def test_empty_requirements_accept_any_time_and_space():
    """Test that an empty result accepts any time and space, and holds no roles and no laws."""
    assert RequirementsResult() == RequirementsResult(time=(), space=(), sites=False, roles={}, laws=())
    assert RequirementsResult(space=(LatticeSpace,)).space == (LatticeSpace,)


def test_requirements_are_frozen():
    """Test that a result cannot be changed."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        RequirementsResult().sites = True


def test_law_and_interaction_return_requirements():
    """Test that a law and an interaction both return a result, whose roles are empty for the law."""
    law = UpdateLaw.get_requirements()
    growth = Interaction('growth', roles={'target': 'rabbits'}, laws=lambda s: [RateLaw(var('n'), 1.0)])
    interaction = growth.get_requirements()
    assert isinstance(law, RequirementsResult)
    assert isinstance(interaction, RequirementsResult)
    assert (law.roles, law.laws) == ({}, ())
    assert list(interaction.roles) == ['target']
