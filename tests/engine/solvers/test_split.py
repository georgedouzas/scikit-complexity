"""Test the solver that steps the linear part of the rates of fields apart."""

import dataclasses
import importlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import divergence, gradient, inverse_helmholtz, laplacian
from skcomplex.components.spaces import CellComplexSpace, LatticeSpace
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.problems import Frame
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver, SplitSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import SolverError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Array, Step, check_random_state

from ...conftest import _horizon, _logistic_growth

FINITE_VOLUME_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


def harmonic(x: Array, y: Array) -> Array:
    """Return the harmonic function `exp(x) sin(y)`, a steady temperature known in closed form."""
    return np.exp(x) * np.sin(y)


def _velocity(omega: object) -> tuple[object, object]:
    """Return the velocity of a vorticity, from its streamfunction `psi` with `laplacian(psi) = -omega`."""
    slopes = gradient(inverse_helmholtz(-omega), 2)
    return slopes[1], -slopes[0]


def _advection(u: object, drift: tuple[object, object]) -> object:
    """Return the rate `-divergence(a u)` of a state carried by a drift, in conservative form."""
    return -divergence([component * u for component in drift])


def _turbulence_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the advection of the vorticity by its own velocity and its viscosity `nu`."""
    omega = s.get_value('flow.omega')
    return [
        DynamicLaw(target=omega, rate=_advection(omega, _velocity(omega))),
        DynamicLaw(target=omega, rate=s.get_value('nu') * laplacian(omega)),
    ]


def _decaying_turbulence(random_state: int, shape: tuple[int, int] = (64, 64), modes: int = 6) -> System:
    """Return a smooth random vorticity on a periodic spectral square of side 2 pi, which decays."""
    rng = check_random_state(random_state)
    spectrum = np.fft.rfftn(rng.standard_normal(shape))
    frequencies = np.meshgrid(
        np.abs(np.fft.fftfreq(shape[0], d=1.0 / shape[0])),
        np.fft.rfftfreq(shape[1], d=1.0 / shape[1]),
        indexing='ij',
    )
    spectrum[np.sqrt(sum(item**2 for item in frequencies)) > modes] = 0
    values = np.fft.irfftn(spectrum, s=shape, axes=range(2))
    vorticity = 5 * values / np.abs(values).max()
    space = LatticeSpace(shape, spacing=(2 * math.pi / shape[0], 2 * math.pi / shape[1]), discretization='spectral')
    flow = Interaction('advection', roles={'target': 'flow'}, constants={'nu': 1e-3}, laws=_turbulence_laws)
    return System(
        components=[Element('flow', values={'omega': vorticity.ravel()}, space=space), flow],
        solver=SplitSolver(method='etdrk4', dt=0.05),
    )


def _convection_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return Boussinesq convection of the vorticity `omega` and the temperature departure `theta`."""
    omega, theta = s.get_value('flow.omega'), s.get_value('flow.theta')
    velocity = _velocity(omega)
    return [
        DynamicLaw(target=omega, rate=_advection(omega, velocity)),
        DynamicLaw(target=omega, rate=s.get_value('Pr') * laplacian(omega)),
        DynamicLaw(
            target=omega.diff(s.get_value('time')),
            rate=s.get_value('Ra') * s.get_value('Pr') * gradient(theta, 2)[0],
        ),
        DynamicLaw(target=theta, rate=_advection(theta, velocity)),
        DynamicLaw(target=theta, rate=velocity[1]),
        DynamicLaw(target=theta, rate=laplacian(theta)),
    ]


def _rayleigh_benard(Ra: float, shape: tuple[int, int]) -> System:
    """Return convection between free-slip walls at a Rayleigh number from a perturbation of the critical mode."""
    width, height = 2 * math.sqrt(2), 2.0
    x = (np.arange(shape[0]) * width / shape[0])[:, None]
    z = (np.arange(shape[1]) * height / shape[1])[None, :]
    temperature = 0.001 * np.cos(math.pi / math.sqrt(2) * x) * np.sin(math.pi * z)
    space = LatticeSpace(
        shape,
        spacing=(width / shape[0], height / shape[1]),
        discretization='spectral',
        symmetry={'omega': (None, 'odd'), 'theta': (None, 'odd')},
    )
    flow = Element('flow', values={'omega': 0.0, 'theta': temperature.ravel()}, space=space)
    convection = Interaction(
        'convection',
        roles={'target': 'flow'},
        constants={'Ra': Ra, 'Pr': 1.0},
        laws=_convection_laws,
    )
    return System(components=[flow, convection], solver=SplitSolver(method='etdrk4', dt=0.005))


def _kuramoto_sivashinsky_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the transport of the flux `u^2 / 2` and the linear rate `-laplacian(u) - laplacian(laplacian(u))`."""
    u = s.get_value('line.u')
    return [
        DynamicLaw(target=u, rate=-divergence([u**2 / 2])),
        DynamicLaw(target=u.diff(s.get_value('time')), rate=-laplacian(u) - laplacian(laplacian(u))),
    ]


def _kuramoto_sivashinsky(solver: BaseSolver | None = None) -> System:
    """Return the Kuramoto-Sivashinsky equation on 128 spectral modes from the start of Kassam and Trefethen."""
    spacing = 32 * math.pi / 128
    positions = np.arange(1, 129) * spacing
    u = np.cos(positions / 16) * (1 + np.sin(positions / 16))
    space = LatticeSpace(128, spacing=spacing, discretization='spectral')
    return System(
        components=[
            Element('line', values={'u': u}, space=space),
            Interaction('equation', roles={'target': 'line'}, laws=_kuramoto_sivashinsky_laws),
        ],
        solver=SplitSolver(method='etdrk4', dt=0.25) if solver is None else solver,
    )


def _burgers() -> System:
    """Return a sine of mean 1.5 and amplitude 1 on 200 finite volumes, which steepens into a shock."""
    spacing = 2 * math.pi / 200
    centers = (np.arange(200) + 0.5) * spacing
    space = LatticeSpace(200, spacing=spacing, discretization='finite-volume')
    transport = Interaction(
        'transport',
        roles={'target': 'line'},
        laws=lambda s: [DynamicLaw(target=s.get_value('line.u'), rate=-divergence([s.get_value('line.u') ** 2 / 2]))],
    )
    line = Element('line', values={'u': 1.5 + np.sin(centers)}, space=space)
    return System(components=[line, transport], solver=FINITE_VOLUME_SOLVER)


def _shallow_water_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the conservation of the depth `h` and of the discharge `q` of shallow water."""
    h, q = s.get_value('channel.h'), s.get_value('channel.q')
    return [
        DynamicLaw(target=h, rate=-divergence([q])),
        DynamicLaw(target=q, rate=-divergence([q**2 / h + s.get_value('g') * h**2 / 2])),
    ]


def _dam_break() -> System:
    """Return still water of depths 2 and 1 on 400 finite volumes of a channel of length 10, released at the middle."""
    depth = np.where(np.arange(400) < 200, 2.0, 1.0)
    space = LatticeSpace(
        400,
        spacing=10.0 / 400,
        boundary={'h': 'zero-flux', 'q': 'zero-flux'},
        discretization='finite-volume',
    )
    channel = Element('channel', values={'h': depth, 'q': np.zeros(400)}, space=space)
    water = Interaction('water', roles={'target': 'channel'}, constants={'g': 9.81}, laws=_shallow_water_laws)
    return System(components=[channel, water], solver=FINITE_VOLUME_SOLVER)


def _swift_hohenberg_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Swift-Hohenberg flow `u_t = r u - (1 + laplacian)^2 u - u^3`."""
    u = s.get_value('cells.u')
    return [
        DynamicLaw(
            target=u.diff(s.get_value('time')),
            rate=s.get_value('r') * u - u - 2 * laplacian(u) - laplacian(laplacian(u)) - u**3,
        ),
    ]


def _swift_hohenberg(random_state: int) -> System:
    """Return the Swift-Hohenberg equation at `r = 0.3` on a spectral square of side 16 pi from small noise."""
    u = 0.01 * check_random_state(random_state).uniform(-1.0, 1.0, size=(64, 64))
    space = LatticeSpace((64, 64), spacing=16 * math.pi / 64, discretization='spectral')
    energy = Interaction('energy', roles={'target': 'cells'}, constants={'r': 0.3}, laws=_swift_hohenberg_laws)
    return System(components=[Element('cells', values={'u': u.ravel()}, space=space), energy])


def _l_shaped_plate(refine: int) -> System:
    """Return heat on the L-shaped mesh of linear finite elements, with the harmonic temperature on its boundary."""
    grid = importlib.import_module('skfem').MeshTri.init_lshaped().refined(refine)
    mesh = CellComplexSpace(points=grid.p, cells=grid.t, boundary={'u': ('fixed', harmonic)})
    conduction = Interaction(
        'conduction',
        roles={'target': 'plate'},
        laws=lambda s: [DynamicLaw(target=s.get_value('plate.u'), rate=laplacian(s.get_value('plate.u')))],
    )
    plate = Element('plate', values={'u': 0.0}, space=mesh)
    return System(components=[plate, conduction], solver=SplitSolver(dt=0.05))


def _colony_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the program of the uptake and growth of the cells, their Michaelis-Menten bound, and their rates."""
    cells, glucose = s.get_value('cells'), s.get_value('medium.glucose')
    return [
        StaticLaw(constraint=cells.growth == 0.1 * cells.uptake),
        StaticLaw(constraint=cells.uptake >= 0),
        StaticLaw(constraint=cells.uptake <= 10 * glucose / (0.015 + glucose), over=cells.uptake),
        StaticLaw(objective=-cells.growth, over=[cells.uptake, cells.growth], objective_params={'infeasible': 'zero'}),
        DynamicLaw(target=cells.biomass, rate=cells.growth * cells.biomass),
        DynamicLaw(target=glucose, rate=-cells.uptake * cells.biomass),
    ]


def _colony(shape: tuple[int, int]) -> System:
    """Return a colony that grows from the middle of a lattice by a program per site, and spreads with its food."""
    space = LatticeSpace(shape)
    biomass = np.zeros(shape)
    biomass[shape[0] // 2, shape[1] // 2] = 1.0
    cells = Element('cells', values={'uptake': 0.0, 'growth': 0.0, 'biomass': biomass.ravel()}, space=space)
    medium = Element('medium', values={'glucose': np.full(math.prod(shape), 5.0)}, space=space)
    spread = Interaction(
        'spread',
        roles={'cells': 'cells', 'medium': 'medium'},
        laws=lambda s: [
            DynamicLaw(target=s.get_value('cells.biomass'), rate=0.1 * laplacian(s.get_value('cells.biomass'))),
            DynamicLaw(target=s.get_value('medium.glucose'), rate=laplacian(s.get_value('medium.glucose'))),
        ],
    )
    colony = Interaction('colony', roles={'cells': 'cells', 'medium': 'medium'}, laws=_colony_laws)
    return System(components=[cells, medium, colony, spread], space=space)


def test_split_solver_linear_part_matches_linear_rates():
    """Test that the linear part of the rates equals the rates of a small perturbation of the coupled convection."""
    problem = PassCompiler().prepare(_rayleigh_benard(1000.0, (16, 16))).apply().problem_
    solver = SplitSolver().prepare(problem)
    solver._build_operator(problem.initial_constants)
    noise = np.random.default_rng(0).standard_normal((2, 16, 16))
    state = 1e-7 * (noise - np.roll(np.flip(noise, axis=2), 1, axis=2)).ravel()
    rates = problem.drift(0.0, state, problem.initial_constants)
    assert np.abs(rates - solver._get_linear(state)).max() < 1e-9 * np.abs(rates).max() + 1e-12


def test_split_solver_keeps_the_rates_of_a_linear_program_in_the_remainder():
    """Test that a solver prepares on linear programs and that only diffusion enters the linear part of their rates."""
    problem = PassCompiler().prepare(_colony((3, 3))).apply().problem_
    solver = SplitSolver().prepare(problem)
    solver._build_operator(problem.initial_constants)
    assert abs(solver._get_linear(problem.initial_state).sum()) < 1e-9
    assert np.abs(solver._get_remainder(0.0, problem.initial_state, problem.initial_constants)).max() > 0.0


@pytest.mark.extra('finite-elements')
def test_l_shaped_steady_state_converges_at_second_order():
    """Test that heat on the L-shaped mesh converges at second order away from the re-entrant corner."""
    errors = []
    for refine in (2, 3, 4, 5):
        trajectory = (
            _l_shaped_plate(refine)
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
    problem = PassCompiler().prepare(_kuramoto_sivashinsky()).apply().problem_
    x, p = problem.initial_state, problem.initial_constants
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
        laws=lambda s: [
            DynamicLaw(target=s.get_value('rod.u').diff(s.get_value('time')), rate=laplacian(s.get_value('rod.u'))),
        ],
    )
    return System(
        components=[Element('rod', values={'u': 0.0, **values}, space=space), heat],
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
        system = _kuramoto_sivashinsky(SplitSolver(method='etdrk4', dt=step)).prepare()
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
        _kuramoto_sivashinsky(SplitSolver(method='etdrk4', dt=1 / 64)).prepare().simulate(horizon=np.arange(2.0))
    )
    values = _kuramoto_sivashinsky(stepper).prepare().simulate(horizon=np.arange(2.0))
    reference, values = reference.states[-1], values.states[-1]
    tolerance = 1e-2 if stepper.method == 'imex-euler' else 1e-5
    assert np.abs(values - reference).max() < tolerance


def test_steppers_need_linear_terms():
    """Test that split steppers reject problems without linear terms of fields, and ETDRK4 finite differences."""
    with pytest.raises(SolverError, match='no linear terms'):
        _logistic_growth(solver=SplitSolver()).prepare().simulate(horizon=1)
    with pytest.raises(SolverError, match='spectral'):
        _heat_rod(LatticeSpace(8), SplitSolver(method='etdrk4')).prepare().simulate(horizon=np.arange(2.0))


def test_burgers_shock_is_conservative():
    """Test that the Burgers shock keeps its total within 1e-12 and forms no new extrema."""
    trajectory = _burgers().prepare().simulate(horizon=_horizon(2, 0.25))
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
    values = _dam_break().prepare().simulate(horizon=_horizon(0.5, 0.05)).get_values('channel.h')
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

    trajectory = _l_shaped_plate(1).prepare().simulate(horizon=_horizon(0.1, 0.1))
    problem, recording = trajectory.problem, Meshes()
    visual = RerunObserver().prepare(problem).visuals_[0].set_params(recording=recording).prepare(problem)
    visual.apply(Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], problem))
    assert recording.logged == [('plate/u', 'Mesh3D')]
    observer = RerunObserver('mesh', save_path=tmp_path / 'mesh.rrd')
    _l_shaped_plate(1).prepare().simulate(observers=[observer], horizon=_horizon(0.2, 0.1))
    assert observer.logged_frames_ == 3


@pytest.mark.slow
def test_decaying_turbulence_loses_energy():
    """Test that decaying turbulence loses energy monotonically and enstrophy faster than energy."""
    vorticity = _decaying_turbulence(0).prepare().simulate(horizon=np.arange(21.0)).get_lattice('flow.omega')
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
            _rayleigh_benard(rayleigh, (16, 16))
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
        _swift_hohenberg(0)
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
