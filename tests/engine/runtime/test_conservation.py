"""Test the `_conservation` module of `skcomplex.engine.runtime`."""

from dataclasses import replace
from typing import Annotated

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import step, where
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.errors import SimulationError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Quantity


class TubElement(Element):
    """Tub of water, a quantity that flows in and out."""

    def __init__(self, label: str, water: Annotated[float, Quantity('water')] = 50.0) -> None:
        super().__init__(label)
        self.water = water


def test_conservation_observer_keeps_the_totals():
    """Test that the conservation observer tracks the total of every quantity of a balanced run."""
    observer = ConservationObserver()
    faucet = Interaction(
        'faucet',
        roles={'target': 'tub'},
        laws=lambda s: [
            DynamicLaw(
                target={s.get_value('tub.water'): +1},
                rate=5.0 * step(s.get_value('time'), 5.0),
                label='faucet',
            ),
        ],
    )
    drain = Interaction(
        'drain',
        roles={'source': 'tub'},
        laws=lambda s: [
            DynamicLaw(
                target={s.get_value('tub.water'): -1},
                rate=where(s.get_value('tub.water') > 0, 5.0, 0),
                label='drain',
            ),
        ],
    )
    system = System(components=[TubElement('tub'), faucet, drain]).prepare()
    system.simulate(observers=[observer], horizon=np.arange(11.0))
    assert observer.totals_['water'] == pytest.approx(25.0)
    assert observer.initial_ is not None


def test_conservation_observer_needs_a_transfer_network():
    """Test that a problem without a transfer network, such as a partitioned one, cannot be monitored."""
    problem = System(components=[Element('a', values={'x': 1.0})]).prepare().simulate(horizon=0).problem
    with pytest.raises(SimulationError, match='transfer network'):
        ConservationObserver().prepare(replace(problem, transfer_network=None))


@pytest.mark.parametrize('settings', [{'rtol': -1.0}, {'atol': 'small'}])
def test_conservation_observer_check_rejects_invalid_tolerances(settings):
    """Test that checking the observer rejects a tolerance that is not a nonnegative number."""
    with pytest.raises(ValidationError, match='nonnegative'):
        ConservationObserver(**settings).prepare()
