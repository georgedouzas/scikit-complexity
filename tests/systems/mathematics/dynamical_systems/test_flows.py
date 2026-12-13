"""Test the `_flows` module of `skcomplex.systems.mathematics.dynamical_systems`."""

import numpy as np
import pytest

from skcomplex.core.analysis import lyapunov
from skcomplex.core.engine.backends import NumbaBackend
from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.mathematics.dynamical_systems import (
    FiniteTimeBlowUpSystem,
    HyperchaoticRosslerSystem,
    IkedaSystem,
    LangfordSystem,
    LorenzElement,
    LorenzInteraction,
    LorenzSystem,
    NoseHooverSystem,
    RosslerSystem,
    SprottJerkSystem,
    SprottMixedFlowSystem,
    ThomasSystem,
)

from ....conftest import _horizon
from ..conftest import _run


def test_jerk_is_bounded():
    """Test that Sprott's jerk equation stays on its bounded attractor."""
    x = SprottJerkSystem().prepare().simulate(horizon=np.arange(2001) * 0.1).get_values('jerk.x')
    assert np.all(np.isfinite(x))
    assert np.abs(x).max() < 10


def test_finite_time_blow_up_follows_the_hyperbola():
    """Test that `x' = x²` follows `x0 / (1 - x0 t)` towards its singularity at `t = 1 / x0`."""
    assert _run(FiniteTimeBlowUpSystem(x=1.0), 0.9, dt=0.05).get_values('growth.x')[-1] == pytest.approx(10.0, rel=1e-4)


def test_lorenz_attractor_is_bounded_and_visits_both_lobes():
    """Test that the Lorenz system stays bounded for 50 time units and visits both lobes of its attractor."""
    trajectory = LorenzSystem().prepare().simulate(horizon=np.arange(5001) * 0.01)
    x, z = trajectory.get_values('lorenz.x'), trajectory.get_values('lorenz.z')
    assert np.abs(x).max() < 30
    assert z.max() < 60
    late = x[len(x) // 5 :]
    assert (late > 5).any()
    assert (late < -5).any()


def test_nose_hoover_periodic_orbit_closes_and_balances_the_thermostat():
    """Test that the periodic orbit of Datseris and Parlitz returns to its start and every orbit keeps `<y²> = 1`."""
    periodic = _run(NoseHooverSystem(x=0.0, y=1.549934227822898, z=0.0), 100, dt=0.05).get_values('oscillator.y')
    assert np.abs(periodic).max() == pytest.approx(1.549934227822898, rel=1e-4)
    chaotic = _run(NoseHooverSystem(), 1000, dt=0.05).get_values('oscillator.y')
    assert np.mean(chaotic**2) == pytest.approx(1.0, abs=0.05)


def test_sprott_mixed_flow_conserves_volume_on_the_torus_and_contracts_on_the_attractor():
    """Test that the mean volume rate `2(y + z)` is zero from `(1, 0, 0)` and negative from `(2, 0, 0)`."""
    rates = []
    for x in (1.0, 2.0):
        trajectory = _run(SprottMixedFlowSystem(x=x), 1000, dt=0.05)
        rates.append(np.mean(2 * (trajectory.get_values('flow.y') + trajectory.get_values('flow.z'))[2000:]))
    assert abs(rates[0]) < 0.01
    assert rates[1] < -0.1


def test_langford_and_thomas_attractors_are_chaotic():
    """Test that the Langford and Thomas flows have a positive and a zero exponent at Dilão's parameters."""
    for system in (LangfordSystem(), ThomasSystem()):
        exponents = lyapunov(system, kind_params={'until': 1000}).exponents
        assert exponents[0] > 0.01
        assert abs(exponents[1]) < 0.01
        assert exponents[2] < 0


def test_hyperchaotic_rossler_has_two_positive_exponents():
    """Test that the four-dimensional Rössler flow is hyperchaotic, with exponents near 0.11 and 0.02."""
    exponents = lyapunov(HyperchaoticRosslerSystem(), kind_params={'until': 2000}).exponents
    assert exponents[0] == pytest.approx(0.11, abs=0.02)
    assert exponents[1] == pytest.approx(0.02, abs=0.01)
    assert exponents[3] < 0


def test_ikeda_rest_point_loses_stability_at_a_quarter_turn_of_delay():
    """Test that `x' = a sin x(t - tau)` settles at π for `a tau < π / 2` and oscillates about it beyond."""
    settled = _run(IkedaSystem(x=2.0, a=0.5, tau=2.0), 200, dt=0.1).get_values('ikeda.x')
    assert settled[-1] == pytest.approx(np.pi, abs=1e-6)
    oscillating = _run(IkedaSystem(x=2.0, a=1.0, tau=2.0), 200, dt=0.1).get_values('ikeda.x')[-300:]
    assert oscillating.min() < np.pi - 1
    assert oscillating.max() > np.pi + 1


def test_rossler_runs_on_the_backend_it_is_given():
    """Test that the Rössler system given the Numba backend runs on it, with the trajectory of the default backend."""
    system = RosslerSystem(backend=NumbaBackend(), random_state=0).prepare()
    assert isinstance(system.backend_, NumbaBackend)
    assert 'backend' in system.get_params()
    numba = system.simulate(horizon=5.0).get_values('rossler.x')
    assert numba == pytest.approx(
        RosslerSystem(random_state=0).prepare().simulate(horizon=5.0).get_values('rossler.x'),
        rel=1e-6,
    )


def test_lorenz_element_settles_on_a_fixed_point_below_the_first_bifurcation():
    """Test that the Lorenz flow with `rho < 1` decays to the origin."""
    system = System(elements=[LorenzElement('lorenz')], interactions=[LorenzInteraction('flow', rho=0.5)])
    trajectory = system.prepare().simulate(horizon=np.arange(31.0))
    final = [trajectory.get_values(f'lorenz.{name}')[-1] for name in 'xyz']
    np.testing.assert_allclose(final, 0.0, atol=1e-3)


def test_lorenz_element_reaches_the_convection_fixed_point():
    """Test that the Lorenz flow with `1 < rho < 24.74` settles on `x = y = sqrt(beta (rho - 1))`, `z = rho - 1`."""
    system = System(elements=[LorenzElement('lorenz')], interactions=[LorenzInteraction('flow', rho=10.0)])
    trajectory = system.prepare().simulate(horizon=np.arange(61.0))
    beta = 8 / 3
    np.testing.assert_allclose(trajectory.get_values('lorenz.x')[-1], np.sqrt(beta * 9.0), rtol=1e-3)
    np.testing.assert_allclose(trajectory.get_values('lorenz.z')[-1], 9.0, rtol=1e-3)


@pytest.mark.parametrize(('k', 'synchronized'), [(0.5, True), (0.0, False)])
def test_identical_rossler_copies_synchronize_with_strong_coupling(k, synchronized):
    """Test that identical Rössler copies coupled strongly through their second coordinate synchronize completely."""
    system = RosslerSystem(n_oscillators=2, k=k, mismatch=0.0, random_state=0, solver=ScipyODESolver(rtol=1e-8))
    trajectory = system.prepare().simulate(horizon=_horizon(80, 0.5))
    first, second = (np.asarray(trajectory.get_values(name), dtype=float) for name in ('rossler_0.x', 'rossler_1.x'))
    assert (np.abs(first - second)[-20:].max() < 1e-4) == synchronized


def test_rossler_rejects_no_copies():
    """Test that a ring without copies raises an error that names the system and the number of copies."""
    with pytest.raises(ValidationError, match='n_oscillators'):
        RosslerSystem(n_oscillators=0).prepare()
