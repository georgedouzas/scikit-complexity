"""Test the `_quantum_spins` module of `skcomplex.systems.physics.statistical_mechanics`."""

import numpy as np
import pytest
import rerun.blueprint as rrb
from scipy.special import jv

from skcomplex.core.engine.viz import ExpectationVisual, RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.systems.physics.common.quantum import QuantumCompiler, operator_measures
from skcomplex.systems.physics.statistical_mechanics import QuantumHeisenbergSystem
from skcomplex.systems.physics.statistical_mechanics._quantum_spins import SpinElement, _get_spin_space

from ....conftest import _horizon


@pytest.mark.extra('physics-quantum')
def test_quantum_heisenberg_ground_state_of_the_ring():
    """Test that the ring of four spins has the ground energy -2."""
    system = QuantumHeisenbergSystem(n_sites=4, J=1.0, delta=1.0, h=0.0).prepare().system_
    energies = operator_measures(system, n_states=1).energies
    assert energies[0] == pytest.approx(-2.0, abs=1e-12)


@pytest.mark.extra('physics-quantum')
def test_quantum_heisenberg_single_magnon_follows_bessel_functions():
    """Test that one flipped spin of the XX ring spreads as J_d(J t)² with a conserved magnetisation."""
    trajectory = QuantumHeisenbergSystem(delta=0.0).prepare().simulate(horizon=_horizon(2, 0.1))
    sz = trajectory.get_values('sz')
    for distance in range(-5, 6):
        expected = jv(abs(distance), trajectory.times) ** 2
        assert np.allclose(0.5 - sz[:, 6 + distance], expected, atol=1e-5)
    assert np.ptp(trajectory.get_values('magnetization')) < 1e-8


@pytest.mark.extra('physics-quantum')
def test_quantum_heisenberg_run_by_name_records_states_and_observables():
    """Test that a run records 21 complex states and the local magnetisation of every site."""
    trajectory = QuantumHeisenbergSystem().prepare().simulate(horizon=_horizon(2, 0.1))
    assert len(trajectory.times) == 21
    assert trajectory.get_values('system.state').shape == (21, 4096)
    assert np.iscomplexobj(trajectory.get_values('system.state'))
    assert trajectory.get_values('sz').shape == (21, 12)


@pytest.mark.extra('physics-quantum')
def test_quantum_heisenberg_dephasing_destroys_coherence():
    """Test that dephasing lowers the purity, which a unitary run keeps at 1, and conserves the magnetisation."""
    trajectory = (
        QuantumHeisenbergSystem(n_sites=6, initial='neel', gamma=0.1).prepare().simulate(horizon=_horizon(4, 0.2))
    )
    values = operator_measures(trajectory, kind='purity').purity
    assert np.all(np.diff(values) <= 1e-10)
    assert values[-1] < 1
    assert np.ptp(trajectory.get_values('magnetization')) < 1e-8


@pytest.mark.extra('physics-quantum')
def test_quantum_heisenberg_starts_from_the_ground_state():
    """Test that the initial state `'ground'` starts the ring at the lowest energy, where it stays."""
    trajectory = QuantumHeisenbergSystem(n_sites=4, initial='ground').prepare().simulate(horizon=_horizon(1, 0.5))
    magnetization = trajectory.get_values('magnetization')
    assert np.ptp(magnetization) < 1e-8
    assert magnetization[0] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.extra('physics-quantum')
@pytest.mark.parametrize(('values', 'message'), [({'boundary': 'twisted'}, 'boundary'), ({'initial': 'x'}, 'x')])
def test_quantum_heisenberg_rejects_unknown_options(values, message):
    """Test that unknown boundaries and initial states raise an error."""
    with pytest.raises(ValidationError, match=message):
        QuantumHeisenbergSystem(**values).prepare()


@pytest.mark.extra('physics-quantum')
def test_quantum_heisenberg_streams_a_light_cone(tmp_path):
    """Test that the chain logs a space-time image of the local magnetisation as its primary view."""
    system = QuantumHeisenbergSystem(initial='domain_wall', boundary='open')
    problem = QuantumCompiler().prepare(system.prepare().system_).apply().problem_
    blueprint = RerunObserver(blueprint='default').prepare(problem).blueprint_
    first = blueprint.root_container.contents[0]
    assert isinstance(first, rrb.Container | rrb.Spatial2DView)
    observer = RerunObserver('light_cone', save_path=tmp_path / 'run.rrd')
    system.simulate(observers=[observer], horizon=_horizon(2, 0.5))
    assert observer.logged_frames_ == 5
    assert repr(ExpectationVisual()) == 'ExpectationVisual()'


@pytest.mark.extra('physics-quantum')
def test_spin_space_has_two_j_plus_one_states():
    """Test that the space of a spin one has three states and a spin element takes it."""
    space = _get_spin_space(1)
    assert space['dimension'] == 3
    assert SpinElement('s', **space).dimension == 3


def test_spin_space_refuses_a_quantum_number_off_the_half_integers():
    """Test that a quantum number that is not a positive multiple of one half is refused."""
    with pytest.raises(ValidationError, match='multiple of one half'):
        _get_spin_space(0.3)
