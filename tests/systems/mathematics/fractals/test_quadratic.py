"""Test the `quadratic` module of `skcomplex.systems.mathematics.fractals`."""

import numpy as np

from skcomplex.systems.mathematics.fractals import InverseJuliaSystem, JuliaSystem, MandelbrotSystem

from ..conftest import _run


def test_mandelbrot_escape_times():
    """Test that `c = 1` escapes at step 3 and that `c = -1`, `c = -2`, and `c = i` never escape in 100 steps."""
    escapes = _run(MandelbrotSystem(shape=(5, 5), window=(-2, 2, -2, 2)), 100).get_lattice('plane.n')[-1]
    assert escapes[2, 3] == 3
    assert escapes[2, 1] == escapes[2, 0] == escapes[1, 2] == 100


def test_julia_set_of_squaring_map_is_unit_disk():
    """Test that the filled Julia set of `z -> z^2` keeps the points inside the unit circle and loses those outside."""
    trajectory = _run(JuliaSystem(c=0.0, shape=(201, 201), window=(-2, 2, -2, 2)), 100)
    modulus, escapes = np.abs(trajectory.get_lattice('plane.z')[0]), trajectory.get_lattice('plane.n')[-1]
    assert np.all(escapes[modulus < 0.99] == 100)
    assert np.all(escapes[modulus > 1.01] < 100)


def test_quadratic_map_reads_the_constants_of_its_interaction():
    """Test that the escape reads its constant per point, and one constant for every point, after `set_params`."""
    system = MandelbrotSystem(shape=(5, 5), window=(-2, 2, -2, 2)).prepare().system_
    assert system.prepare().simulate(horizon=10).get_lattice('plane.n')[-1][2, 3] == 3
    escapes = system.set_params(escape__c=np.zeros(25, dtype=complex)).prepare().simulate(horizon=10)
    assert np.all(escapes.get_lattice('plane.n')[-1] == 10)
    julia = JuliaSystem(c=0.0, shape=(3, 3), window=(-0.5, 0.5, -0.5, 0.5)).prepare().system_
    assert np.all(julia.prepare().simulate(horizon=10).get_lattice('plane.n')[-1] == 10)
    assert np.all(julia.set_params(escape__c=1.0j * 3).prepare().simulate(horizon=10).get_lattice('plane.n')[-1] < 10)


def test_mandelbrot_is_symmetric_about_real_axis():
    """Test that the escape times on a window symmetric about the real axis equal their mirror image."""
    escapes = _run(MandelbrotSystem(shape=(61, 80), window=(-2.2, 0.8, -1.2, 1.2)), 60).get_lattice('plane.n')[-1]
    assert np.array_equal(escapes, escapes[::-1])
    assert escapes.min() < escapes.max()


def test_inverse_julia_points_settle_on_the_unit_circle_for_zero_constant():
    """Test that the random square roots of `z` carry every point onto the Julia set `|z| = 1` of `z²`."""
    z = _run(InverseJuliaSystem(omega=0.0, n_points=200, random_state=0), 30).get_values('points.z')[-1]
    np.testing.assert_allclose(np.abs(z), 1.0, atol=1e-6)


def test_inverse_julia_points_stay_on_the_invariant_set_of_the_rabbit():
    """Test that the points of Douady's rabbit stay bounded under the forward map and spread over the whole set."""
    omega = -0.123 + 0.745j
    z = _run(InverseJuliaSystem(omega=omega, n_points=500, random_state=0), 30).get_values('points.z')[-1]
    forward = z.copy()
    for _ in range(20):
        forward = forward**2 + omega
    assert np.abs(forward).max() < 2
    assert np.ptp(z.real) > 1.5
