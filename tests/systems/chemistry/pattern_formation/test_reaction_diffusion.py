"""Test the `_reaction_diffusion` module of `skcomplex.systems.chemistry.pattern_formation`."""

import numpy as np
import pytest

from skcomplex.core.engine.problems import Frame
from skcomplex.core.engine.solvers import RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.systems.chemistry.pattern_formation import BrusselatorSystem, GrayScottSystem, SchnakenbergSystem
from skcomplex.systems.physics.heat import HeatDiffusionSystem

from ....conftest import _horizon


class Images:
    """Recording stand-in that keeps the images logged to it."""

    def __init__(self):
        self.images = []

    def log(self, path, archetype):
        """Keep a logged image with its path."""
        self.images.append((path, type(archetype).__name__))


def _turing_wavelength(a, b, du, dv):
    """Return the wavelength of the fastest growing mode of the Schnakenberg system."""
    u, v = a + b, b / (a + b) ** 2
    jacobian = np.array([[-1 + 2 * u * v, u**2], [-2 * u * v, -(u**2)]])
    wavenumbers = np.linspace(0.01, 2, 4000)
    growth = [np.linalg.eigvals(jacobian - np.diag([du, dv]) * q**2).real.max() for q in wavenumbers]
    return 2 * np.pi / wavenumbers[np.argmax(growth)]


@pytest.mark.slow
def test_turing_spots_have_predicted_wavelength():
    """Test that the Schnakenberg system forms a stationary pattern with the wavelength of the linear prediction."""
    values = (
        SchnakenbergSystem(shape=(256,), random_state=0, solver=RungeKuttaSolver(dt=0.01))
        .prepare()
        .simulate(horizon=_horizon(600, 50))
        .get_values('cells.u')
    )
    wavelengths = [256 / np.argmax(np.abs(np.fft.rfft(row - row.mean()))) for row in values[-5:]]
    changes = np.abs(np.diff(values[-5:], axis=0)).max(axis=1)
    assert len(set(wavelengths)) == 1
    assert wavelengths[0] == pytest.approx(_turing_wavelength(0.1, 0.9, 1.0, 40.0), rel=0.1)
    assert np.all(np.diff(changes) < 0)
    assert changes[-1] < 0.05 * np.ptp(values[-1])


def test_brusselator_in_one_reactor_has_hopf_bifurcation():
    """Test that the Brusselator rests at `(a, b / a)` below `b = 1 + a**2` and oscillates above it."""
    resting = (
        BrusselatorSystem(shape=None, b=1.5, u=1.0, v=1.0, random_state=0).prepare().simulate(horizon=_horizon(60, 0.5))
    )
    assert np.allclose(
        [resting.get_values('reactor.u')[-1], resting.get_values('reactor.v')[-1]],
        [1.0, 1.5],
        atol=1e-3,
    )
    oscillating = (
        BrusselatorSystem(shape=None, u=1.0, v=1.0, random_state=0).prepare().simulate(horizon=_horizon(60, 0.1))
    )
    assert np.ptp(oscillating.get_values('reactor.u')[oscillating.times > 30.0]) > 1.0


@pytest.mark.parametrize(('name', 'value'), [('shape', (8, -1)), ('a', 0.0)])
def test_brusselator_rejects_a_bad_parameter(name, value):
    """Test that a bad shape or supply fails at prepare, naming the system and the parameter."""
    with pytest.raises(ValidationError, match=f"{name} of the system 'brusselator'"):
        BrusselatorSystem(label='brusselator', **{name: value}).prepare()


def test_brusselator_and_heat_stay_bounded():
    """Test that the Brusselator stays bounded and insulated heat keeps its total."""
    values = BrusselatorSystem(shape=(32, 32), random_state=0).prepare().simulate(horizon=np.arange(21.0)).states[-1]
    assert np.all(np.isfinite(values))
    assert values.max() < 20
    trajectory = HeatDiffusionSystem(shape=(32, 32)).prepare().simulate(horizon=_horizon(50, 5))
    assert trajectory.get_values('plate.u').sum(axis=1) == pytest.approx(
        np.full(len(trajectory.times), trajectory.get_values('plate.u')[0].sum()),
    )


def test_gray_scott_holds_its_rates_on_the_flow_and_the_decay():
    """Test that the feed rate is one parameter of the flow and the kill rate the rate constant of the decay."""
    built = GrayScottSystem(shape=(8, 8), F=0.04, k=0.06, random_state=0).prepare().system_
    params = built.get_params()
    assert (params['flow__F'], params['decay__k']) == (0.04, 0.06)
    washed = built.set_params(flow__F=1.0).prepare().simulate(horizon=_horizon(20, 20)).get_values('cells.u')
    assert np.abs(washed[-1] - 1).max() < 1e-3
    activator = built.set_params(decay__k=1.0).prepare().simulate(horizon=_horizon(20, 20)).get_values('cells.v')
    assert np.abs(activator[-1]).max() < np.abs(activator[0]).max()


def test_brusselator_and_schnakenberg_hold_their_supplies_on_the_reactions():
    """Test that the supplies are rate constants of the reactions and the diffusivities of the Brusselator params."""
    brusselator = BrusselatorSystem(shape=(8, 8), a=1.5, b=2.5, Dv=6.0, random_state=0).prepare().system_
    params = brusselator.get_params()
    assert (params['feed__k'], params['conversion__k'], params['v_diffusion__Dv']) == (1.5, 2.5, 6.0)
    assert 'cells__b' not in params
    reactor = BrusselatorSystem(shape=None, u=1.0, v=1.0, random_state=0).prepare().system_
    stopped = reactor.set_params(feed__k=0.0, conversion__k=0.0).prepare().simulate(horizon=_horizon(50, 50))
    assert stopped.get_values('reactor.u')[-1] < stopped.get_values('reactor.u')[0]
    schnakenberg = SchnakenbergSystem(shape=(8, 8), a=0.2, b=0.8, random_state=0).prepare().system_.get_params()
    assert (schnakenberg['production_u__k'], schnakenberg['production_v__k']) == (0.2, 0.8)
    assert 'cells__a' not in schnakenberg


def test_gray_scott_streams_images(tmp_path):
    """Test that both Gray-Scott fields are logged as images every frame."""
    trajectory = (
        GrayScottSystem(shape=(32, 32), solver=RungeKuttaSolver(dt=1.0), random_state=0)
        .prepare()
        .simulate(horizon=_horizon(40, 20))
    )
    problem, recording = trajectory.problem, Images()
    visual = RerunObserver().prepare(problem).visuals_[0].set_params(recording=recording).prepare(problem)
    for step in range(len(trajectory.times)):
        visual.apply(Frame(step, 0.0, trajectory.states[step], trajectory.parameters[-1], problem))
    assert recording.images == [('cells/u', 'Image'), ('cells/v', 'Image')] * 3
    observer = RerunObserver('gray-scott', save_path=tmp_path / 'gray-scott.rrd')
    GrayScottSystem(shape=(32, 32), random_state=0).prepare().simulate(_horizon(40, 20), observers=[observer])
    assert observer.logged_frames_ == 3
