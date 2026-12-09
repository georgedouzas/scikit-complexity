"""Test the `_relaxation` module of `skcomplex.systems.general.dynamics`."""

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.kinetics import CompartmentElement, MichaelisMentenInteraction
from skcomplex.systems.biology.neuroscience import LeakyIntegrationInteraction
from skcomplex.systems.chemistry.kinetics import MassExchangeInteraction
from skcomplex.systems.economics.resources import PartialAdjustmentInteraction
from skcomplex.systems.engineering.common.traffic import SpeedAdaptationInteraction
from skcomplex.systems.general.dynamics import RelaxationInteraction
from skcomplex.systems.physics.fluids import RelaxationTimeInteraction

from ....conftest import _horizon

FIELD_CLASSES = (
    LeakyIntegrationInteraction,
    MassExchangeInteraction,
    PartialAdjustmentInteraction,
    RelaxationTimeInteraction,
    SpeedAdaptationInteraction,
)


def _stock(interaction):
    """Return a system of one stock at 0 that the interaction relaxes."""
    return System(elements=[Element('stock', values={'x': 0.0})], interactions=[interaction])


def test_relaxation_follows_the_exponential_approach():
    """Test that a constant goal and time give `goal (1 - exp(-t / time))`."""
    trajectory = (
        _stock(RelaxationInteraction('relax', target='stock', goal=2.0, time=0.5)).prepare().simulate(_horizon(1, 0.5))
    )
    np.testing.assert_allclose(trajectory.get_values('stock.x'), 2.0 * (1 - np.exp(-trajectory.times / 0.5)), rtol=1e-5)


@pytest.mark.parametrize('interaction_class', [RelaxationInteraction, *FIELD_CLASSES])
def test_relaxation_reads_a_number_goal_as_its_parameter(interaction_class):
    """Test that a sweep of the dotted path of a number goal changes the run, as `set_params` does."""
    system = _stock(interaction_class('relax', target='stock', goal=2.0, time=1.0))
    dotted = sweep(system, [{'relax.goal': 2.0}, {'relax.goal': 4.0}], horizon=np.arange(3) * 0.5)['score_stock.x']
    nested = sweep(system, [{'relax__goal': 2.0}, {'relax__goal': 4.0}], horizon=np.arange(3) * 0.5)['score_stock.x']
    np.testing.assert_allclose(dotted, nested)
    assert dotted[1] == pytest.approx(2 * dotted[0])


def test_michaelis_menten_reads_a_number_vmax_as_its_parameter():
    """Test that a sweep of the dotted path of a number `vmax` changes the run, as `set_params` does."""
    uptake = MichaelisMentenInteraction('uptake', target='cell', reactants={'x': 1}, vmax=1.0, km=10.0)
    system = System(elements=[CompartmentElement('cell', x=50.0)], interactions=[uptake])
    dotted = sweep(system, [{'uptake.vmax': 1.0}, {'uptake.vmax': 2.0}], horizon=np.arange(3) * 0.5)['score_cell.x']
    nested = sweep(system, [{'uptake__vmax': 1.0}, {'uptake__vmax': 2.0}], horizon=np.arange(3) * 0.5)['score_cell.x']
    np.testing.assert_allclose(dotted, nested)
    assert dotted[0] != pytest.approx(dotted[1])


@pytest.mark.parametrize('interaction_class', FIELD_CLASSES)
def test_field_relaxations_are_the_general_one(interaction_class):
    """Test that every field relaxation is the general relaxation under the name of its field."""
    assert issubclass(interaction_class, RelaxationInteraction)


def test_relaxation_rejects_a_goal_that_is_no_function_or_number():
    """Test that a goal of a string raises an error that names the goal."""
    with pytest.raises(ValidationError, match='goal'):
        _stock(RelaxationInteraction('relax', target='stock', goal='high')).prepare()
