"""Test the measures of operator systems: spectra, ground states, purity, and entanglement."""

from collections.abc import Mapping
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import CC

from skcomplex.core.errors import AnalysisError, ParameterError, ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.populations import PopulationElement
from skcomplex.systems.physics.common.quantum import SubsystemElement, operator_measures
from skcomplex.systems.physics.statistical_mechanics import QuantumHeisenbergSystem, total_magnetization
from skcomplex.systems.physics.statistical_mechanics._quantum_spins import SPIN_HALF

from .....conftest import _horizon

pytestmark = pytest.mark.extra('physics-quantum')


class SpinsElement(SubsystemElement):
    """Spins one half, one per member."""

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 'up',
        *,
        dimension: int | None = SPIN_HALF['dimension'],
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] | None = SPIN_HALF['operators'],
        basis: Mapping[str, int] | None = SPIN_HALF['basis'],
        display: str | None = SPIN_HALF['display'],
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display


def _operator(kind, source, **settings):
    """Return the operator measures of a source for one kind."""
    return operator_measures(source, kind=kind, **settings)


def test_spectrum_of_the_heisenberg_ring_of_four_spins():
    """Test that the antiferromagnetic ring of four spins has the ground energy -2."""
    assert _operator('spectrum', QuantumHeisenbergSystem(n_sites=4).prepare().system_, n_states=1).energies[
        0
    ] == pytest.approx(
        -2.0,
        abs=1e-12,
    )


def test_spectrum_uses_parameters_and_sectors():
    """Test that spectra take parameter values and a conserved sector, also with the sparse eigensolver."""
    system = QuantumHeisenbergSystem(n_sites=4).prepare().system_
    ferro = _operator('spectrum', system, n_states=1, parameters={'exchange.J': -1.0})
    assert ferro.energies[0] == pytest.approx(-1.0)
    sector = _operator('spectrum', system, n_states=1, sector=(total_magnetization, 2.0))
    assert sector.energies[0] == pytest.approx(1.0)
    large = _operator(
        'spectrum',
        QuantumHeisenbergSystem(n_sites=12).prepare().system_,
        n_states=1,
        sector=(total_magnetization, 0.0),
    )
    assert large.energies[0] / 12 == pytest.approx(0.25 - np.log(2), abs=0.02)


def test_spectrum_rejects_bad_requests():
    """Test that unknown parameters, empty sectors, and classical systems raise errors."""
    system = QuantumHeisenbergSystem(n_sites=4).prepare().system_
    with pytest.raises(ParameterError):
        _operator('spectrum', system, parameters={'exchange.K': 1.0})
    with pytest.raises(AnalysisError, match='eigenvalue'):
        _operator('spectrum', system, sector=(total_magnetization, 7.0))
    with pytest.raises(AnalysisError, match='Give a pair'):
        _operator('spectrum', system, sector=(total_magnetization,))
    with pytest.raises(AnalysisError, match='Give a pair'):
        _operator('spectrum', system, sector=(2.0, total_magnetization))
    with pytest.raises(ValidationError, match='no operator element'):
        _operator('spectrum', System(elements=[PopulationElement('rabbits')]))


def test_ground_state_is_stationary():
    """Test that a run from the ground state keeps every expectation constant."""
    system = QuantumHeisenbergSystem(n_sites=6, initial='ground').prepare()
    ground = _operator('ground-state', system.system_)
    energy, state = ground.energy, ground.state
    assert state.shape == (64,)
    assert system.initial_state_ == {'system.state': 'ground'}
    trajectory = system.simulate(horizon=_horizon(3, 0.5))
    assert np.ptp(trajectory.get_values('energy')) < 1e-8
    assert np.ptp(trajectory.get_values('sz'), axis=0).max() < 1e-8
    assert trajectory.get_values('energy')[0] == pytest.approx(energy)


def test_entanglement_entropy_of_a_singlet_is_log_two():
    """Test that one spin of the singlet has the entropy ln 2, and the pair has none."""
    singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
    system = System(elements=[SpinsElement('pair', n_members=2)]).prepare()
    trajectory = system.prepare({'system.state': singlet}).simulate(horizon=np.arange(2.0))
    assert np.allclose(_operator('entanglement', trajectory, subsystems=['pair[0]']).entropy, np.log(2), atol=1e-12)
    assert np.allclose(_operator('entanglement', trajectory, subsystems=['pair']).entropy, 0, atol=1e-10)
    with pytest.raises(AnalysisError, match='not a subsystem'):
        _operator('entanglement', trajectory, subsystems=['other'])


def test_purity_of_pure_and_dephased_runs():
    """Test that purity is 1 for closed runs and falls under dephasing."""
    closed = QuantumHeisenbergSystem(n_sites=4).prepare().simulate(horizon=_horizon(1, 0.5))
    assert np.allclose(_operator('purity', closed).purity, 1)
    opened = QuantumHeisenbergSystem(n_sites=4, gamma=0.5).prepare().simulate(horizon=_horizon(2, 0.5))
    assert np.all(np.diff(_operator('purity', opened).purity) <= 1e-10)
    assert _operator('purity', opened).purity[-1] < 1
    rabbits = System(elements=[PopulationElement('rabbits')]).prepare().simulate(horizon=np.arange(2.0))
    with pytest.raises(AnalysisError, match='not the trajectory'):
        _operator('purity', rabbits)


def test_settings_the_kind_ignores_are_rejected():
    """Test that the number of states of the purity, which it does not read, is rejected."""
    with pytest.raises(AnalysisError, match='does not read n_states'):
        operator_measures(QuantumHeisenbergSystem(n_sites=2).prepare().system_, kind='purity', n_states=2)
