"""Test the solver that steps the linear part of the rates of fields apart."""

import dataclasses
import importlib
import math

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import laplacian
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.problems import Frame
from skcomplex.core.engine.solvers import SplitSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import SolverError, ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Step
from skcomplex.systems.biology.ecology import CometsSystem, LogisticGrowthSystem
from skcomplex.systems.physics.fluids import (
    BurgersSystem,
    DecayingTurbulenceSystem,
    KuramotoSivashinskySystem,
    RayleighBenardSystem,
    ShallowWaterSystem,
)
from skcomplex.systems.physics.heat import HeatLShapeSystem, harmonic
from skcomplex.systems.physics.pattern_formation import SwiftHohenbergSystem

from ....conftest import _horizon


def test_split_solver_linear_part_matches_linear_rates():
    """Test that the linear part of the rates equals the rates of a small perturbation of the coupled convection."""
    problem = PassCompiler().prepare(RayleighBenardSystem(Ra=1000.0, shape=(16, 16)).prepare().system_).apply().problem_
    solver = SplitSolver().prepare(problem)
    solver._build_operator(problem.initial_parameters)
    noise = np.random.default_rng(0).standard_normal((2, 16, 16))
    state = 1e-7 * (noise - np.roll(np.flip(noise, axis=2), 1, axis=2)).ravel()
    rates = problem.drift(0.0, state, problem.initial_parameters)
    assert np.abs(rates - solver._get_linear(state)).max() < 1e-9 * np.abs(rates).max() + 1e-12


@pytest.mark.extra('biology-metabolism')
def test_split_solver_keeps_the_rates_of_a_linear_program_in_the_remainder():
    """Test that a solver prepares on linear programs and that only diffusion enters the linear part of their rates."""
    problem = PassCompiler().prepare(CometsSystem(shape=(3, 3)).prepare().system_).apply().problem_
    solver = SplitSolver().prepare(problem)
    solver._build_operator(problem.initial_parameters)
    assert abs(solver._get_linear(problem.initial_state).sum()) < 1e-9
    assert np.abs(solver._get_remainder(0.0, problem.initial_state, problem.initial_parameters)).max() > 0.0


@pytest.mark.extra('finite-elements')
def test_l_shaped_steady_state_converges_at_second_order():
    """Test that heat on the L-shaped mesh converges at second order away from the re-entrant corner."""
    errors = []
    for refine in (2, 3, 4, 5):
        trajectory = (
            (HeatLShapeSystem(refine=refine).prepare().system_)
            .set_params(solver=SplitSolver(dt=10.0))
            .prepare()
            .simulate(horizon=_horizon(500, 100))
        )
        nodes = importlib.import_module('skfem').MeshTri.init_lshaped().refined(refine).p.T
        away = np.hypot(nodes[:, 0], nodes[:, 1]) > 0.25
        errors.append(np.abs(trajectory.states[-1] - harmonic(nodes[:, 0], nodes[:, 1]))[away].max())
    ratios = np.asarray(errors[:-1]) / np.asarray(errors[1:])
    assert ratios[-1] == pytest.approx(4, rel=0.1)
    assert errors[-1] < 1e-4


def test_imex2_second_call_restarts_history():
    """Test that IMEX2 gives the same state from the same start twice in a row, as a fresh stepper does."""
    problem = PassCompiler().prepare(KuramotoSivashinskySystem().prepare().system_).apply().problem_
    x, p = problem.initial_state, problem.initial_parameters
    stepper, fresh = SplitSolver(method='imex2', dt=0.01), SplitSolver(method='imex2', dt=0.01)
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    fresh.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    first = stepper.apply(Step(0.0, x, p, 0.1)).state_
    second = stepper.apply(Step(0.0, x, p, 0.1)).state_
    assert np.array_equal(first, second)
    assert np.array_equal(second, fresh.apply(Step(0.0, x, p, 0.1)).state_)


def _heat_rod(space: LatticeSpace, solver: object = 'auto', **values: object) -> System:
    """Return a rod on a space whose values `u` diffuse."""
    heat = Interaction(
        'heat',
        roles={'target': 'rod'},
        laws=lambda s: [RateLaw(s.target.u.diff(s.t), laplacian(s.target.u))],
    )
    return System(
        elements=[Element('rod', values={'u': 0.0, **values}, space=space)],
        interactions=[heat],
        solver=solver,
    )


def _diffused(discretization):
    """Return a smooth periodic profile diffused on 64 points and its exact solution."""
    n = 64
    spacing = 2 * math.pi / n
    positions = np.arange(n) * spacing
    initial = np.sin(3 * positions) + 0.5 * np.cos(5 * positions)
    exact = np.exp(-9 * 0.1) * np.sin(3 * positions) + 0.5 * np.exp(-25 * 0.1) * np.cos(5 * positions)
    space = LatticeSpace(n, spacing=spacing, discretization=discretization)
    system = _heat_rod(space, SplitSolver(method='crank-nicolson', dt=1e-4), u=initial).prepare()
    values = system.simulate(horizon=_horizon(0.1, 0.1)).states[-1]
    return np.abs(values - exact).max()


def _energies(vorticity):
    """Return the kinetic energy of every frame of a vorticity field on a periodic square of side 2 pi."""
    n = vorticity.shape[1]
    waves = np.fft.fftfreq(n, d=1.0 / n)
    squared = waves[:, None] ** 2 + np.fft.rfftfreq(n, d=1.0 / n)[None, :] ** 2
    squared[0, 0] = 1.0
    weights = np.ones(squared.shape)
    weights[:, 1:] = 2
    modes = np.abs(np.fft.rfftn(vorticity, axes=(1, 2))) ** 2 / squared
    modes[:, 0, 0] = 0
    return 0.5 * (weights * modes).sum(axis=(1, 2))


@pytest.mark.slow
def test_spectral_accuracy():
    """Test that spectral diffusion on 64 points is at least 1000 times more accurate than finite differences."""
    assert _diffused('spectral') * 1000 <= _diffused('finite-difference')


@pytest.mark.slow
def test_kuramoto_sivashinsky_is_fourth_order():
    """Test that ETDRK4 is stable at steps 0.25 and 0.125 and its error shrinks at fourth order."""

    def run(step, until, dt):
        system = KuramotoSivashinskySystem(solver=SplitSolver(method='etdrk4', dt=step)).prepare()
        return system.simulate(horizon=np.arange(0.0, until + dt / 2, dt)).states[-1]

    reference = run(1 / 256, 1.0, 1.0)
    errors = [np.abs(run(step, 1.0, 1.0) - reference).max() for step in (0.25, 0.125)]
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.1)
    for step in (0.25, 0.125):
        values = run(step, 100.0, 10.0)
        assert np.isfinite(values).all()
        assert np.abs(values).max() < 5


@pytest.mark.slow
@pytest.mark.parametrize(
    'stepper',
    [SplitSolver(dt=1e-3), SplitSolver(method='imex2', dt=1e-3), SplitSolver(method='crank-nicolson', dt=1e-3)],
)
def test_implicit_explicit_steppers_agree(stepper):
    """Test that the implicit-explicit steppers converge to the ETDRK4 solution.

    The solution is that of the Kuramoto-Sivashinsky equation.
    """
    reference = (
        KuramotoSivashinskySystem(solver=SplitSolver(method='etdrk4', dt=1 / 64))
        .prepare()
        .simulate(horizon=np.arange(2.0))
    )
    values = KuramotoSivashinskySystem(solver=stepper).prepare().simulate(horizon=np.arange(2.0))
    reference, values = reference.states[-1], values.states[-1]
    tolerance = 1e-2 if stepper.method == 'imex-euler' else 1e-5
    assert np.abs(values - reference).max() < tolerance


def test_steppers_need_linear_terms():
    """Test that split steppers reject problems without linear terms of fields, and ETDRK4 finite differences."""
    with pytest.raises(SolverError, match='no linear terms'):
        LogisticGrowthSystem().prepare().system_.set_params(solver=SplitSolver()).prepare().simulate(horizon=1)
    with pytest.raises(SolverError, match='spectral'):
        _heat_rod(LatticeSpace(8), SplitSolver(method='etdrk4')).prepare().simulate(horizon=np.arange(2.0))


def test_burgers_shock_is_conservative():
    """Test that the Burgers shock keeps its total within 1e-12 and forms no new extrema."""
    trajectory = BurgersSystem().prepare().simulate(horizon=_horizon(2, 0.25))
    values = trajectory.get_values('line.u')
    totals = values.sum(axis=1)
    assert np.abs(totals - totals[0]).max() < 1e-12 * totals[0]
    assert values[-1].min() >= values[0].min() - 1e-12
    assert values[-1].max() <= values[0].max() + 1e-12
    jumps = np.abs(np.diff(values[-1]))
    assert jumps.max() > 0.5


@pytest.mark.slow
def test_dam_break_conserves_water():
    """Test that the dam break conserves its water and keeps the depth between the two initial depths."""
    values = ShallowWaterSystem().prepare().simulate(horizon=_horizon(0.5, 0.05)).get_values('channel.h')
    assert values[-1].sum() == pytest.approx(values[0].sum(), rel=1e-12)
    assert 1.0 - 1e-9 <= values[-1].min() <= values[-1].max() <= 2.0 + 1e-9


@pytest.mark.extra('finite-elements')
def test_mesh_fields_stream_as_meshes(tmp_path):
    """Test that a finite element field logs a colored triangle mesh."""

    class Meshes:
        def __init__(self):
            self.logged = []

        def log(self, path, archetype):
            self.logged.append((path, type(archetype).__name__))

    trajectory = HeatLShapeSystem(refine=1).prepare().simulate(horizon=_horizon(0.1, 0.1))
    problem, recording = trajectory.problem, Meshes()
    visual = RerunObserver().prepare(problem).visuals_[0].set_params(recording=recording).prepare(problem)
    visual.apply(Frame(0, 0.0, trajectory.states[-1], trajectory.parameters[-1], problem))
    assert recording.logged == [('plate/u', 'Mesh3D')]
    observer = RerunObserver('mesh', save_path=tmp_path / 'mesh.rrd')
    HeatLShapeSystem(refine=1).prepare().simulate(observers=[observer], horizon=_horizon(0.2, 0.1))
    assert observer.logged_frames_ == 3


@pytest.mark.slow
def test_decaying_turbulence_loses_energy():
    """Test that decaying turbulence loses energy monotonically and enstrophy faster than energy."""
    vorticity = (
        DecayingTurbulenceSystem(random_state=0).prepare().simulate(horizon=np.arange(21.0)).get_lattice('flow.omega')
    )
    energy = _energies(vorticity)
    enstrophy = 0.5 * (vorticity**2).sum(axis=(1, 2))
    assert np.all(np.diff(energy) < 0)
    assert np.all(np.diff(enstrophy) < 0)
    assert enstrophy[-1] / enstrophy[0] < energy[-1] / energy[0]


@pytest.mark.slow
def test_convection_onset():
    """Test that perturbations decay at Rayleigh number 500 and grow into steady rolls at 1000."""
    amplitudes = {}
    for rayleigh in (500.0, 1000.0):
        trajectory = (
            (RayleighBenardSystem(Ra=rayleigh, shape=(16, 16)).prepare().system_)
            .set_params(solver=SplitSolver(method='etdrk4', dt=0.01))
            .prepare()
            .simulate(horizon=np.arange(11.0))
        )
        amplitudes[rayleigh] = np.abs(trajectory.get_values('flow.theta')).max(axis=1)
    assert amplitudes[500.0][-1] < 1e-6
    assert amplitudes[1000.0][-1] > 0.1
    assert amplitudes[1000.0][-1] == pytest.approx(amplitudes[1000.0][-2], rel=1e-3)
    assert 500 < 27 * math.pi**4 / 4 < 1000


def test_symmetry_needs_periodic_lattice():
    """Test that parities on a lattice with fixed edges are rejected."""
    with pytest.raises(ValidationError, match='periodic lattice'):
        _heat_rod(LatticeSpace(8, boundary='fixed', symmetry={'u': ('odd',)})).prepare()


@pytest.mark.slow
def test_swift_hohenberg_rolls():
    """Test that Swift-Hohenberg above onset forms rolls with a wavelength within 5% of 2 pi."""
    trajectory = (
        (SwiftHohenbergSystem(random_state=0).prepare().system_)
        .set_params(solver=SplitSolver(method='etdrk4', dt=0.5))
        .prepare()
        .simulate(horizon=_horizon(200, 10))
    )
    values = trajectory.get_lattice('cells.u')[-1]
    n, length = values.shape[0], 16 * math.pi
    spectrum = np.abs(np.fft.fft2(values)) ** 2
    spectrum[0, 0] = 0
    waves = 2 * math.pi * np.fft.fftfreq(n, length / n)
    peak = np.hypot(waves[:, None], waves[None, :]).ravel()[np.argmax(spectrum)]
    assert 2 * math.pi / peak == pytest.approx(2 * math.pi, rel=0.05)
    assert np.abs(values).max() > 0.5
