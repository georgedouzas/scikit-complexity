"""Test the mean rotation frequency and the winding number of phases and of phase-plane angles."""

from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import pi, sin

from skcomplex.analysis import RotationNumberResult, rotation_number
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import mod
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.errors import AnalysisError
from skcomplex.systems import System

from ..conftest import _logistic_growth
from .conftest import _adler, _kuramoto, _van_der_pol


def _circle_map_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the sine circle map `theta' = theta + Omega - K / (2 pi) sin 2 pi theta (mod 1)`."""
    theta = s.target.theta
    return [DynamicLaw(target=theta, update=mod(theta + s.Omega - s.K / (2 * pi) * sin(2 * pi * theta), 1))]


def _circle_map(Omega: float, K: float, until: int = 1000) -> TrajectoryResult:
    """Return a run of the sine circle map."""
    equations = Interaction(
        'equations',
        roles={'target': 'map'},
        constants={'Omega': Omega, 'K': K},
        laws=_circle_map_laws,
    )
    system = System('system', elements=[Element('map', values={'theta': 0.1})], interactions=[equations])
    return system.prepare().simulate(horizon=until)


def test_rotation_number_adler_phase_slips():
    """Test that the phase difference of the Adler equation outside the tongue slips at `sqrt(3)`."""
    trajectory = _adler(detuning=2.0, epsilon=1.0).prepare().simulate(horizon=200.0)
    result = rotation_number(trajectory, variables=['difference.phi'])
    assert isinstance(result, RotationNumberResult)
    assert result.labels == ['difference.phi']
    assert result.frequencies[0] == pytest.approx(np.sqrt(3), abs=1e-2)


def test_rotation_number_adler_locked_phase():
    """Test that the phase difference of the Adler equation inside the tongue does not turn once it has locked."""
    trajectory = _adler(detuning=0.5, epsilon=1.0).prepare().simulate(horizon=200.0)
    result = rotation_number(trajectory, variables=['difference.phi'], kind_params={'transient': 20.0})
    assert result.frequencies[0] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.slow
def test_rotation_number_kuramoto_group():
    """Test that a Kuramoto group far above the critical coupling gives one frequency per oscillator, most locked."""
    critical = 2 * np.sqrt(2 / np.pi)
    trajectory = _kuramoto(n_oscillators=50, K=4 * critical, random_state=0).prepare().simulate(horizon=150.0)
    result = rotation_number(trajectory, kind_params={'transient': 50.0})
    assert result.labels == [f'oscillators.theta[{index}]' for index in range(50)]
    median = np.median(result.frequencies)
    assert np.sum(np.abs(result.frequencies - median) < 1e-2) >= 40


def test_rotation_number_without_phase_states():
    """Test that a trajectory with no phase state and no variables raises an error naming its states."""
    trajectory = _logistic_growth().prepare().simulate(horizon=np.arange(201) * 0.1)
    with pytest.raises(AnalysisError, match=r'no phase state.*population'):
        rotation_number(trajectory)


def test_rotation_number_rigid_rotation():
    """Test that the circle map without nonlinearity winds at its bare rotation."""
    result = rotation_number(_circle_map(0.3, 0.0), variables=['map.theta'], kind_params={'period': 1.0})
    assert result.winding_numbers[0] == pytest.approx(0.3, abs=1e-9)


def test_rotation_number_mode_locking():
    """Test that the circle map locks at the winding numbers 0 and 1/2 inside two tongues."""
    windings = [
        rotation_number(
            _circle_map(Omega, 0.9),
            variables=['map.theta'],
            kind_params={'period': 1.0, 'expected_step': Omega},
        ).winding_numbers[0]
        for Omega in (0.1, 0.5)
    ]
    assert windings == pytest.approx([0.0, 0.5], abs=1e-3)


def test_rotation_number_expected_step():
    """Test that a map turning more than half a turn per step needs its expected step."""
    trajectory = _circle_map(0.6, 0.0)
    settings = {'period': 1.0}
    unwrapped = rotation_number(trajectory, variables=['map.theta'], kind_params={**settings, 'expected_step': 0.6})
    wrapped = rotation_number(trajectory, variables=['map.theta'], kind_params=settings)
    assert unwrapped.winding_numbers[0] == pytest.approx(0.6, abs=1e-9)
    assert wrapped.winding_numbers[0] == pytest.approx(-0.4, abs=1e-9)


def test_rotation_number_ratio_to_a_drive():
    """Test that a reference frequency divides the winding number."""
    times = np.arange(0, 100, 0.1)
    phases = np.mod(1.5 * times, 2 * np.pi)
    result = rotation_number(phases, kind_params={'dt': 0.1, 'reference': 3.0})
    assert result.frequencies[0] == pytest.approx(1.5, abs=1e-6)
    assert result.winding_numbers[0] == pytest.approx(0.5, abs=1e-6)


def test_rotation_number_harmonic_motion():
    """Test that harmonic motion turns clockwise in the phase plane at a positive frequency."""
    times = np.arange(0, 100, 0.01)
    plane = np.column_stack([np.cos(2 * times), -2 * np.sin(2 * times)])
    centred = rotation_number(plane, kind='plane', kind_params={'dt': 0.01, 'center': (0.0, 0.0)})
    assert centred.frequencies[0] == pytest.approx(2.0, abs=1e-4)
    assert centred.winding_numbers[0] == pytest.approx(1 / np.pi, abs=1e-4)
    result = rotation_number(plane, kind='plane', kind_params={'dt': 0.01})
    assert result.frequencies[0] == pytest.approx(2.0, abs=1e-4)


@pytest.mark.slow
def test_rotation_number_van_der_pol():
    """Test that the plane of the Van der Pol oscillator reads its velocity and turns near frequency 1."""
    trajectory = _van_der_pol(mu=0.1).prepare().simulate(horizon=300.0)
    result = rotation_number(trajectory, kind='plane', variables=['oscillator.x'], kind_params={'transient': 100.0})
    assert result.labels == ["oscillator.x, oscillator.x'"]
    assert result.frequencies[0] == pytest.approx(1.0, abs=1e-2)


def test_rotation_number_plane_wrong_number_of_series():
    """Test that the plane of three series raises an error naming the pair it reads."""
    with pytest.raises(AnalysisError, match=r"pair \(x, v\) or one state with a derivative"):
        rotation_number(np.zeros((10, 3)), kind='plane')


def test_rotation_number_rejects_settings():
    """Test that a setting of another kind, a period that is not positive, and a short series raise errors."""
    with pytest.raises(AnalysisError, match="does not read 'center'"):
        rotation_number(np.zeros(10), kind_params={'center': (0, 0)})
    with pytest.raises(AnalysisError, match='period'):
        rotation_number(np.zeros(10), kind_params={'period': 0.0})
    with pytest.raises(AnalysisError, match='two frames'):
        rotation_number(np.zeros(10), kind_params={'transient': 9.0})
