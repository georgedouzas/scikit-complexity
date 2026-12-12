"""Test the `_diffusion` module of `skcomplex.systems.physics.soft_matter`."""

import numpy as np
import pytest

from skcomplex.core.engine.solvers import SDESolver
from skcomplex.systems.physics.soft_matter import (
    BrownianMotionSystem,
    DiffusionInASpeckleFieldSystem,
    KramersEscapeSystem,
    MultiplicativeNoiseSystem,
    OpticalTrapSystem,
    ScaledBrownianMotionSystem,
)

from ....conftest import _horizon


def test_brownian_motion_is_ballistic_then_diffusive():
    """Test that inertial Brownian motion is ballistic below `m / gamma` and diffusive above, and overdamped is not."""
    system = BrownianMotionSystem(n_particles=4000, solver=SDESolver(dt=0.001), random_state=0).prepare()
    trajectory = system.simulate(horizon=_horizon(1, 0.05))
    positions = trajectory.get_values('beads.x')[..., 0]
    assert (positions[2] ** 2).mean() == pytest.approx(2 * (0.1 - 1 + np.exp(-0.1)), rel=0.1)
    overdamped = BrownianMotionSystem(
        n_particles=4000,
        inertial=False,
        solver=SDESolver(dt=0.01),
        random_state=0,
    ).prepare()
    trajectory = overdamped.simulate(_horizon(10, 0.5))
    assert (trajectory.get_values('beads.x')[-1] ** 2).mean() == pytest.approx(2 * 10, rel=0.1)


def test_optical_trap_holds_particles_with_the_thermal_variance():
    """Test that trapped particles have the variance `kT / k` along each axis, and that moving traps run."""
    system = OpticalTrapSystem(n_particles=1000).set_params(solver=SDESolver(dt=0.01), random_state=0).prepare()
    trajectory = system.simulate(horizon=np.arange(31.0))
    positions = trajectory.get_values('beads.x')[10:]
    assert positions[..., 0].var() == pytest.approx(1.0, rel=0.1)
    assert positions[..., 1].var() == pytest.approx(4.0, rel=0.1)
    blinking = OpticalTrapSystem(n_particles=100, blink_period=4.0, amplitude=(1.0, 0.0), frequency=0.1, random_state=0)
    moving = blinking.prepare().simulate(horizon=np.arange(11.0))
    assert np.isfinite(moving.get_values('beads.x')).all()


def test_kramers_escape_rate():
    """Test that particles hop between the wells at the Kramers rate within 25%."""
    D, size, until = 0.1, 200, 400
    solver = SDESolver(dt=0.01)
    system = (
        KramersEscapeSystem(n_particles=size, D=D, random_state=0).set_params(solver=solver, random_state=0).prepare()
    )
    trajectory = system.simulate(horizon=np.arange(0.0, until + 0.1 / 2, 0.1))
    positions = trajectory.get_values('particles.x')
    wells = np.sign(positions[0])
    hops = 0
    for row in positions[1:]:
        following = np.where(row > 0.5, 1, np.where(row < -0.5, -1, wells))
        hops += (following != wells).sum()
        wells = following
    expected = np.sqrt(2) / (2 * np.pi) * np.exp(-1 / (4 * D))
    assert hops / (size * until) == pytest.approx(expected, rel=0.25)


@pytest.mark.parametrize(('noise', 'left'), [('ito', 0.75), ('stratonovich', np.log(2) / np.log(3)), ('anti-ito', 0.5)])
def test_multiplicative_noise_conventions_give_their_stationary_densities(noise, left):
    """Test that the fraction in the low-noise half follows the stationary density of each convention."""
    system = MultiplicativeNoiseSystem(n_particles=500, s0=1.0, ds=1.0, L=10.0, convention=noise, random_state=0)
    trajectory = system.prepare().simulate(horizon=_horizon(400, 0.05))
    positions = trajectory.get_values('particles.x')[2000:]
    assert (positions < 5).mean() == pytest.approx(left, abs=0.03)


def test_scaled_brownian_motion_has_the_anomalous_exponent():
    """Test that the mean squared displacement of scaled Brownian motion grows as `t^alpha`."""
    system = (
        ScaledBrownianMotionSystem(n_particles=4000, alpha=0.5)
        .set_params(solver=SDESolver(dt=0.001), random_state=0)
        .prepare()
    )
    trajectory = system.simulate(horizon=_horizon(10, 0.1))
    squared = (trajectory.get_values('walkers.x') ** 2).mean(axis=1)
    exponent = np.polyfit(np.log(trajectory.times[10:]), np.log(squared[10:]), 1)[0]
    assert exponent == pytest.approx(0.5, abs=0.05)


def test_speckle_field_traps_particles():
    """Test that particles diffuse freely without the speckle field and are trapped by a strong one."""
    coefficients = {}
    for strength in (0.0, 1000.0):
        system = DiffusionInASpeckleFieldSystem(
            n_particles=200,
            strength=strength,
            solver=SDESolver(dt=0.01),
            random_state=0,
        )
        trajectory = system.prepare().simulate(horizon=np.arange(51.0))
        positions = trajectory.get_values('beads.x')
        coefficients[strength] = ((positions[-1] - positions[20]) ** 2).sum(axis=-1).mean() / (4 * 30)
    assert coefficients[0.0] == pytest.approx(1.0, rel=0.15)
    assert coefficients[1000.0] < 0.1


def test_speckle_field_defaults_give_anomalous_diffusion():
    """Test that the default field draws the particles in over several frames and lets them escape slowly."""
    system = DiffusionInASpeckleFieldSystem(solver=SDESolver(dt=0.01), random_state=0)
    trajectory = system.prepare().simulate(horizon=np.arange(121) * 0.5)
    positions = np.asarray(trajectory.get_values('beads.x'))
    times = trajectory.times[21:] - trajectory.times[20]
    squared = ((positions[21:] - positions[20]) ** 2).sum(axis=-1).mean(axis=-1)
    exponent = np.polyfit(np.log(times), np.log(squared), 1)[0]
    assert np.linalg.norm(positions[1] - positions[0], axis=-1).mean() < 5
    assert 0.0 < exponent < 0.8
