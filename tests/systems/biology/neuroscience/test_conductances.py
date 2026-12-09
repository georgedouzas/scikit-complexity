"""Test the `_conductances` module of `skcomplex.systems.biology.neuroscience`."""

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.engine.solvers import RungeKuttaSolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.neuroscience import FitzHughNagumoInteraction, FitzhughNagumoSystem, HodgkinHuxleySystem

from ....conftest import _horizon
from ..conftest import TOLERANCE

HODGKIN_HUXLEY_THRESHOLD = 6.2


def _spike_times(trajectory):
    """Return the times of the spike events of a trajectory."""
    return np.array([event.time for event in trajectory.events if event.label == 'spike'])


def test_hodgkin_huxley_spikes():
    """Test that Hodgkin-Huxley fires periodically above a threshold current within 10% of the published 6.2."""
    trajectory = HodgkinHuxleySystem(I=10.0).prepare().simulate(horizon=_horizon(100, 0.5))
    intervals = np.diff(_spike_times(trajectory))[1:]
    assert len(intervals) >= 4
    assert np.ptp(intervals) < 0.01 * intervals.mean()
    below = (
        HodgkinHuxleySystem(I=(1 - TOLERANCE) * HODGKIN_HUXLEY_THRESHOLD)
        .prepare()
        .system_.prepare()
        .simulate(horizon=_horizon(150, 0.5))
    )
    above = (
        HodgkinHuxleySystem(I=(1 + TOLERANCE) * HODGKIN_HUXLEY_THRESHOLD)
        .prepare()
        .system_.prepare()
        .simulate(horizon=_horizon(150, 0.5))
    )
    assert len(_spike_times(below)) <= 1
    assert len(_spike_times(above)) >= 6


def test_fitzhugh_nagumo_neuron_needs_current_to_oscillate():
    """Test that the FitzHugh-Nagumo neuron oscillates with current and rests without."""
    amplitudes = []
    for current in (0.0, 0.5):
        trajectory = FitzhughNagumoSystem(I=current).prepare().simulate(horizon=_horizon(200, 0.5))
        amplitudes.append(np.ptp(trajectory.get_values('neuron.v')[trajectory.times > 100]))
    assert amplitudes[0] < 0.01
    assert amplitudes[1] > 3


def test_fitzhugh_nagumo_spiral_keeps_medium_active():
    """Test that the broken wave of the FitzHugh-Nagumo medium becomes a spiral that keeps exciting a probe."""
    system = FitzhughNagumoSystem(
        shape=(100, 100),
        w=-0.62,
        epsilon=0.02,
        I=0.0,
        solver=RungeKuttaSolver(dt=0.05),
    )
    trajectory = system.prepare().simulate(horizon=_horizon(400, 5))
    potential = trajectory.get_lattice('medium.v')
    probe = potential[:, 25, 75]
    excitations = np.sum((probe[1:] > 0) & (probe[:-1] <= 0))
    assert potential[-1].max() > 1
    assert excitations >= 3


def test_fitzhugh_nagumo_medium_reads_the_diffusion_of_its_interaction():
    """Test that the diffusion of the medium is a parameter of its interaction that `set_params` changes."""
    system = FitzhughNagumoSystem(shape=(8, 8), D=1.0).prepare()
    assert 'v_diffusion.D' in system.parameters_
    spread = system.simulate(horizon=np.arange(6.0)).get_lattice('medium.v')[-1]
    still = system.set_params(D=0.0).prepare().simulate(horizon=np.arange(6.0)).get_lattice('medium.v')[-1]
    assert not np.allclose(spread, still)


class MembraneElement(Element):
    """Membrane with a potential `u` and a recovery `r`."""

    def __init__(
        self,
        label: str,
        *,
        u: float = -1.2,
        r: float = -0.6,
    ) -> None:
        super().__init__(label)
        self.u = u
        self.r = r


def _run_membrane(current: float) -> np.ndarray:
    """Return the potential of a membrane under a current."""
    kinetics = FitzHughNagumoInteraction('kinetics', target='membrane', fast='u', slow='r', I=current)
    system = System(elements=[MembraneElement('membrane')], interactions=[kinetics])
    trajectory = system.prepare().simulate(horizon=_horizon(200, 0.1))
    return trajectory.get_values('membrane.u')[trajectory.times > 100.0]


def test_fitzhugh_nagumo_interaction_fires_under_current_and_rests_without():
    """Test that a current between the Hopf points makes the membrane oscillate and no current lets it rest."""
    firing, resting = _run_membrane(0.5), _run_membrane(0.0)
    assert firing.max() - firing.min() > 3.0
    assert resting.max() - resting.min() < 1e-3


def test_fitzhugh_nagumo_interaction_rejects_one_state_for_both_variables():
    """Test that the fast and the slow state must differ."""
    kinetics = FitzHughNagumoInteraction('kinetics', target='membrane', fast='u', slow='u')
    with pytest.raises(ValidationError, match='two different names'):
        kinetics.prepare()
