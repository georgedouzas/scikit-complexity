"""Test the `_predation` module of `skcomplex.systems.biology.common.populations`."""

from skcomplex.core.systems import System
from skcomplex.systems.biology.common.populations import (
    LogisticGrowthInteraction,
    MortalityInteraction,
    PopulationElement,
    PredationInteraction,
)

from .....conftest import _horizon


def test_lotka_volterra_oscillates():
    """Test that predators and prey cycle without dying out."""
    system = System(
        elements=[PopulationElement('rabbits', x=40), PopulationElement('foxes', x=9)],
        interactions=[
            LogisticGrowthInteraction('growth', target='rabbits', r=1.1, K=1e6),
            PredationInteraction('hunt', predator='foxes', prey='rabbits', a=0.4, b=0.1),
            MortalityInteraction('death', target='foxes', d=0.4),
        ],
    )
    trajectory = system.prepare().simulate(horizon=_horizon(50, 0.1))
    rabbits = trajectory.get_values('rabbits.x')
    assert rabbits.min() > 0
    assert rabbits.max() > 2 * rabbits.min()
