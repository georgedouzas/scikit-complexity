"""Test the `_factories` module of `skcomplex.systems.biology.epidemiology`."""

import numpy as np
import pytest

from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.enums import FormKind
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.kinetics import CompartmentElement
from skcomplex.systems.biology.epidemiology import (
    InfectionInteraction,
    RecoveryInteraction,
    SIRSSystem,
    SIRSystem,
    SISSystem,
    ZombieOutbreakSystem,
)

from ..conftest import _run_until


@pytest.mark.parametrize('mode', ['rate', 'jump'])
def test_sis_settles_at_endemic_equilibrium(mode):
    """Test that the SIS system settles at `I = N - gamma / beta`, in mean for random events."""
    trajectory = _run_until(SISSystem(mode=mode), 300, dt=1.0, random_state=0)
    assert trajectory.get_values('I.x')[100:].mean() == pytest.approx(1000 - 0.1 / 0.0003, rel=0.05)
    assert trajectory.get_values('S.x')[-1] + trajectory.get_values('I.x')[-1] == pytest.approx(1000)


def test_sirs_settles_at_endemic_equilibrium():
    """Test that the SIRS system settles at `S = gamma / beta` and `I = xi (N - S) / (gamma + xi)`."""
    trajectory = _run_until(SIRSSystem(), 1000, dt=1.0)
    susceptible = 0.1 / 0.0003
    assert trajectory.get_values('S.x')[-1] == pytest.approx(susceptible, rel=1e-3)
    assert trajectory.get_values('I.x')[-1] == pytest.approx(0.02 * (1000 - susceptible) / 0.12, rel=1e-3)


@pytest.mark.parametrize('mode', ['rate', 'jump'])
def test_zombies_overrun_humans_and_conserve_the_total(mode):
    """Test Munz et al.: without births the total is conserved and the humans vanish, the doomsday state."""
    trajectory = _run_until(ZombieOutbreakSystem(zombies=5.0, mode=mode), 10, dt=0.5, random_state=1)
    total = trajectory.get_values('S.x') + trajectory.get_values('Z.x') + trajectory.get_values('R.x')
    np.testing.assert_allclose(total, 505.0, rtol=1e-9)
    assert trajectory.get_values('S.x')[-1] < 1.0
    assert trajectory.get_values('Z.x')[-1] > 200.0


def test_epidemic_stochastic_mode_is_jump_process():
    """Test that stochastic infection and recovery give integer counts of a jump process."""
    system = System(
        elements=[CompartmentElement('S', x=990), CompartmentElement('I', x=10), CompartmentElement('R')],
        interactions=[
            InfectionInteraction('infection', susceptible='S', infected='I', beta=0.0005, mode='jump'),
            RecoveryInteraction('recovery', infected='I', recovered='R', gamma=0.1, mode='jump'),
        ],
        random_state=3,
    )
    assert PassCompiler().prepare(system).apply().problem_.form == FormKind.JUMP
    states = system.prepare().simulate(horizon=np.arange(51.0)).states
    assert np.all(states >= 0)
    assert np.all(states == np.round(states))
    assert np.allclose(states.sum(axis=1), 1000)


def test_epidemic_deterministic_mode_conserves_population():
    """Test that the deterministic SIR system keeps the total population."""
    system = System(
        elements=[CompartmentElement('S', x=990), CompartmentElement('I', x=10), CompartmentElement('R')],
        interactions=[
            InfectionInteraction('infection', susceptible='S', infected='I', beta=0.0005),
            RecoveryInteraction('recovery', infected='I', recovered='R', gamma=0.1),
        ],
    )
    states = system.prepare().simulate(horizon=np.arange(51.0)).states
    assert np.allclose(states.sum(axis=1), 1000)


def test_network_sir_spreads_between_cities():
    """Test that travellers carry the infection to several cities, where the infected recover."""
    trajectory = _run_until(
        SIRSystem(mode='agents', mode_params={'tau': 0.1, 'm': 0.1}, random_state=0),
        150,
        random_state=0,
    )
    final = trajectory.get_agents('travellers', 150)
    recovered = final.values['health'] == 3
    assert recovered.sum() > 50
    assert len({final.locations[index] for index in np.flatnonzero(recovered)}) > 5
