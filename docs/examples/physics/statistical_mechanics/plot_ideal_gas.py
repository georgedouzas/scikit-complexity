"""
# Ideal gas

The molecules fly in straight lines and bounce off the walls of the box. They stay spread uniformly over the box, and
their speeds keep the Maxwell-Boltzmann distribution: slow (purple) and fast (yellow) molecules are mixed everywhere.
"""

# %%
# The molecules are drawn as points colored by speed. The blueprint draws them larger than the system's visual does, so
# they read in the gallery thumbnail.

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import vector
from scipy import stats

from shared.checks import check_system, expect_error
from shared.general.elements import PointElement
from shared.physics.particles import LAMMPS_FIXES, LAMMPS_PAIRS, InertiaInteraction, LangevinThermostatInteraction
from skcomplex.core.analysis import alignment, distribution, fit_law
from skcomplex.core.analysis.types import DataSource
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, LammpsSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import AnalysisError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state


class GasMoleculeElement(PointElement):
    """Molecule of an ideal gas, drawn as a point coloured by its velocity."""

    _visual = ('points', {'position': 'x', 'color_by': "x'", 'states': ()})


class IdealGasSystem(BaseSystem):
    """An ideal gas of non-interacting molecules in a reflecting box.

    Positions are uniform in the box and velocity components are normal with variance `kT / mass`, with the mean
    velocity removed. The molecules need no law: given their starting velocities `x'`, they keep them between the
    walls, as Newton's first law says. The interaction `inertia` holds their mass, which the forces added to the
    system read as `s.inertia.mass`. The molecules are drawn as points colored by speed.

    Args:
        n_molecules:
            The number of molecules.

        kT:
            The temperature in energy units.

        size:
            The side of the box.

        n_dim:
            The number of dimensions.

        mass:
            The mass of every molecule.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Maxwell 1860
    """

    _topics = ('gas', 'ode', 'boundary')

    def __init__(
        self,
        *,
        n_molecules: int = 500,
        kT: float = 1.0,
        size: float = 1.0,
        n_dim: int = 2,
        mass: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_molecules = n_molecules
        self.kT = kT
        self.size = size
        self.n_dim = n_dim
        self.mass = mass

    def _build_system(self) -> System:
        """Return the molecules at uniform positions with thermal velocities."""
        rng = check_random_state(self.random_state)
        velocities = rng.normal(0.0, np.sqrt(self.kT / self.mass), size=(self.n_molecules, self.n_dim))
        velocities -= velocities.mean(axis=0)
        box = ContinuousSpace(extent=[self.size] * self.n_dim, boundary='reflecting')
        molecules = GasMoleculeElement(
            'gas',
            x=rng.uniform(0.0, self.size, size=(self.n_molecules, self.n_dim)),
            values={"x'": velocities},
            n_members=self.n_molecules,
            space=box,
        )
        inertia = InertiaInteraction('inertia', target='gas', mass=self.mass)
        return System(self.label, elements=[molecules], interactions=[inertia], space=box)


SNAPSHOT_DIMENSIONS = 2


@dataclass(frozen=True)
class KineticTemperatureResult:
    """Kinetic temperature of the agents of every frame.

    Args:
        values:
            The velocities, frames by agents by dimensions.

        temperature:
            The kinetic temperature of every frame.
    """

    values: Array
    temperature: Array


def kinetic_temperature(source: DataSource, *, group: str | None = None, mass: float = 1.0) -> KineticTemperatureResult:
    """Return the kinetic temperature `m <|v|²> / d` of the agents of every frame.

    The agents move in `d` dimensions, with `k_B = 1`.

    It is the second moment of the speeds of the agents scaled by the mass over the dimension, as equipartition gives
    `k_B T / 2` per degree of freedom. It reads the velocities of the agents or particles of a trajectory, as the
    alignment of the agents reads them, or an array of velocities of one snapshot, one row per agent, or of one
    snapshot per frame along its first axis.

    Args:
        source:
            The trajectory, or an array of velocities.

        group:
            The path of the agent or particle group of a trajectory, or `None` for the first one.

        mass:
            The mass of every agent.

    Returns:
        result:
            The velocities and the kinetic temperature of every frame.

    Raises:
        AnalysisError:
            The mass is not positive, the source is neither a trajectory nor an array, or the agents have no
            velocities.
    """
    if mass <= 0:
        error_msg = f'kinetic_temperature has mass={mass!r}. Use a positive mass.'
        raise AnalysisError(error_msg)
    velocities = _read_velocities(source, group, 'kinetic_temperature')
    return KineticTemperatureResult(velocities, _kinetic_temperature(velocities, mass))


def _read_velocities(source: DataSource, group: str | None, analysis: str) -> Array:
    """Return the velocities of the agents of a trajectory.

    The source is a trajectory, or an array of one snapshot or of frames.
    """
    if not isinstance(source, TrajectoryResult | np.ndarray | list | tuple):
        error_msg = f'{analysis} reads a trajectory or an array of velocities, not {source!r}.'
        raise AnalysisError(error_msg)
    if not isinstance(source, TrajectoryResult):
        array = np.asarray(source, dtype=float)
        return array[None] if array.ndim == SNAPSHOT_DIMENSIONS else array
    velocities = alignment(source, group=group).vectors
    if velocities is None:
        error_msg = f'The agents of {group or "the first group"} have no velocities. Use moving agents.'
        raise AnalysisError(error_msg)
    return velocities


def _kinetic_temperature(velocities: Array, mass: float) -> Array:
    """Return `m <|v|²> / d` of the velocities of the agents of every frame.

    The agents move in `d` dimensions.
    """
    return mass * np.mean(np.sum(velocities**2, axis=-1), axis=-1) / velocities.shape[-1]


@dataclass(frozen=True)
class MaxwellBoltzmannResult:
    """Kolmogorov-Smirnov test of the speeds of every frame.

    The test compares the speeds with the Maxwell-Boltzmann law.

    Args:
        values:
            The velocities, frames by agents by dimensions.

        temperature:
            The temperature of the tested law at every frame.

        statistic:
            The Kolmogorov-Smirnov statistic of every frame.

        p_value:
            The p-value of every frame.
    """

    values: Array
    temperature: Array
    statistic: Array
    p_value: Array


def maxwell_boltzmann(
    source: DataSource,
    *,
    group: str | None = None,
    mass: float = 1.0,
    temperature: float | None = None,
) -> MaxwellBoltzmannResult:
    """Return the Kolmogorov-Smirnov test of the speeds of every frame.

    The test compares the speeds with the Maxwell-Boltzmann law.

    It is the test of the named law `'maxwell'` of `fit_law`, generalized to `d` dimensions: the speeds of an ideal gas
    at temperature `T` follow a chi law of `d` degrees of freedom and scale `sqrt(T / m)`, the Maxwell law in three
    dimensions and the Rayleigh law in two. The temperature is the kinetic temperature of every frame unless it is
    given. It reads the velocities of the agents or particles of a trajectory, or an array of velocities of one
    snapshot, one row per agent, or of one snapshot per frame along its first axis.

    Args:
        source:
            The trajectory, or an array of velocities.

        group:
            The path of the agent or particle group of a trajectory, or `None` for the first one.

        mass:
            The mass of every agent.

        temperature:
            The temperature of the law, or `None` for the kinetic temperature of every frame.

    Returns:
        result:
            The velocities, the temperature of the law, and the test of every frame.

    Raises:
        AnalysisError:
            The mass or the temperature is not positive, the source is neither a trajectory nor an array, or the agents
            have no velocities.
    """
    if mass <= 0 or (temperature is not None and temperature <= 0):
        error_msg = f'maxwell_boltzmann has mass={mass!r} and temperature={temperature!r}. Use positive values.'
        raise AnalysisError(error_msg)
    velocities = _read_velocities(source, group, 'maxwell_boltzmann')
    tests = [_maxwell_boltzmann(frame, mass, temperature) for frame in velocities]
    temperatures, statistics, p_values = np.asarray(tests).T
    return MaxwellBoltzmannResult(velocities, temperatures, statistics, p_values)


def _maxwell_boltzmann(frame: npt.ArrayLike, mass: float, temperature: float | None) -> tuple[float, float, float]:
    """Return the temperature and the Kolmogorov-Smirnov test of one frame's speeds.

    The test compares the speeds with the chi law.
    """
    velocities = np.asarray(frame, dtype=float)
    chosen = float(_kinetic_temperature(velocities, mass)) if temperature is None else temperature
    speeds = np.linalg.norm(velocities, axis=-1)
    law = stats.chi(df=velocities.shape[-1], scale=math.sqrt(chosen / mass))
    test = stats.kstest(speeds, law.cdf)
    return chosen, float(test.statistic), float(test.pvalue)


SYSTEM = 'ideal_gas'

box = rrb.Spatial2DView(
    origin='/gas',
    name='gas',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(-0.02, 1.02), y_range=(-1.02, 0.02)),
    overrides={'gas': rr.Points2D.from_fields(radii=0.011).visualizer()},
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = IdealGasSystem(n_molecules=800, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.01, observers=[observer])

# %%
# Speeds against the Maxwell-Boltzmann distribution
# -------------------------------------------------
# The temperature is measured from the kinetic energy of the simulated molecules, `kT = m <v^2> / 2` in two dimensions.
# The histogram of the speeds at the end of the run should follow the two-dimensional Maxwell-Boltzmann density
# `f(v) = (m v / kT) exp(-m v^2 / (2 kT))` at that temperature. Walls reverse velocity components without changing
# speeds, so the agreement holds at every frame.

velocities = trajectory.get_values("gas.x'")[-1]
speeds = np.linalg.norm(velocities, axis=1)
kt = float(np.mean(np.sum(velocities**2, axis=1))) / 2
histogram = distribution(speeds, kind='histogram', kind_params={'bins': 25})
edges, density = histogram.edges, histogram.density
grid = np.linspace(0.0, speeds.max(), 200)
fig, ax = plt.subplots(figsize=(6, 4))
ax.stairs(density, edges, fill=True, alpha=0.5, label='simulated speeds')
ax.plot(grid, grid / kt * np.exp(-(grid**2) / (2 * kt)), color='black', label=f'Maxwell-Boltzmann, kT = {kt:.2f}')
ax.set_xlabel('speed')
ax.set_ylabel('probability density')
ax.set_title('Speeds of 800 molecules at the end of the run')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The gas obeys the ideal gas law, its molecules stay inside the
# box and keep their speeds, it starts at its temperature with zero total momentum, and seeded runs repeat. Its kinetic
# temperature is the second moment of its speeds and its velocities follow the Maxwell-Boltzmann law. A Langevin
# thermostat brings the gas to its temperature, and the points the molecules are move by their acceleration.

N_DIM = 2


def _wall_pressure_times_area(run, size):
    """Return the pressure times area measured from wall impulses."""
    velocities = run.get_values("gas.x'")
    flipped = np.sign(velocities[1:]) != np.sign(velocities[:-1])
    impulse = float((2 * np.abs(velocities[1:]) * flipped).sum())
    return impulse / (2 * N_DIM * size * run.times[-1]) * size**2


def _langevin_velocities(rng, particles, temperature):
    """Return velocities of underdamped Langevin particles with friction 1 after relaxing from rest."""
    decay = math.exp(-0.01)
    velocities = np.zeros((particles, 2))
    for _ in range(1000):
        velocities = velocities * decay + math.sqrt(temperature * (1 - decay**2)) * rng.standard_normal(
            velocities.shape,
        )
    return velocities


def _flight(**members):
    """Return points under a uniform pull of 1 along the second axis, the acceleration `x'' = (0, -1)`."""
    gravity = Interaction(
        'gravity',
        roles={'target': 'ball'},
        laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), vector([0, -1]))],
    )
    return System(elements=[PointElement('ball', **members)], interactions=[gravity], space=ContinuousSpace(n_dim=2))


check_system(IdealGasSystem(n_molecules=800, random_state=0))

# The ideal gas law, the box, and the initial state.
for thermal, size in [(1.0, 1.0), (2.0, 3.0)]:
    gas = IdealGasSystem(n_molecules=500, kT=thermal, size=size, random_state=0).prepare()
    run = gas.simulate(horizon=np.arange(0.0, 2 * size + 0.002 * size / 2, 0.002 * size))
    measured = float((run.get_values("gas.x'")[0] ** 2).sum(axis=1).mean()) / N_DIM
    assert math.isclose(_wall_pressure_times_area(run, size), 500 * measured, rel_tol=0.02)
run = IdealGasSystem(n_molecules=100, kT=3.0, random_state=2).prepare().simulate(horizon=5)
positions, velocities = run.get_values('gas.x'), run.get_values("gas.x'")
assert np.all((positions >= 0) & (positions <= 1))
speeds = np.linalg.norm(velocities, axis=2)
assert np.allclose(speeds, speeds[0])
gas = IdealGasSystem(n_molecules=20_000, kT=2.0, mass=4.0, n_dim=3, random_state=3).prepare().system_
velocities = gas.elements[0].values["x'"]
assert np.allclose(velocities.sum(axis=0), 0.0)
assert math.isclose(4.0 * float((velocities**2).mean()), 2.0, rel_tol=0.02)
seeded = IdealGasSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.01).get_values("gas.x'")
again = IdealGasSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.01).get_values("gas.x'")
fresh = IdealGasSystem(random_state=None).prepare().simulate(horizon=np.arange(201) * 0.01).get_values("gas.x'")
np.testing.assert_array_equal(seeded, again)
assert not np.array_equal(seeded, fresh)

# The kinetic temperature.
for dimension in (2, 3):
    run = IdealGasSystem(n_dim=dimension, random_state=0).prepare().simulate(horizon=1.0)
    temperatures = kinetic_temperature(run, mass=2.0).temperature
    assert np.ptp(temperatures) < 1e-10
    speeds = distribution(run, kind='moments')
    np.testing.assert_allclose(temperatures, 2.0 * (speeds.variance + speeds.mean**2) / dimension)
velocities = _langevin_velocities(np.random.default_rng(3), 2000, 1.5)
assert math.isclose(kinetic_temperature(velocities).temperature[0], 1.5, rel_tol=0.03)
with expect_error(AnalysisError, 'positive mass'):
    kinetic_temperature(velocities, mass=-1.0)

# The Maxwell-Boltzmann law.
for dimension in (2, 3):
    run = IdealGasSystem(n_dim=dimension, random_state=0).prepare().simulate(horizon=1.0)
    test = maxwell_boltzmann(run)
    temperatures = kinetic_temperature(run).temperature
    np.testing.assert_array_equal(test.temperature, temperatures)
    velocities = np.asarray(run.get_values("gas.x'"), dtype=float)
    assert maxwell_boltzmann(velocities[-1]).p_value[0] > 0.05
    assert test.p_value.shape == temperatures.shape
with expect_error(AnalysisError, 'positive values'):
    maxwell_boltzmann(velocities, temperature=0.0)
velocities = np.random.default_rng(0).standard_normal((2000, 3)) * 1.5
test = maxwell_boltzmann(velocities)
fit = fit_law(np.linalg.norm(velocities, axis=-1), kind='maxwell', kind_params={'fixed': {'loc': 0}}, random_state=0)
assert test.p_value[0] > 0.05
assert fit.p_value > 0.05
assert math.isclose(fit.parameters['scale'] ** 2, test.temperature[0], rel_tol=0.05)

# The Langevin thermostat, with the native solver and with LAMMPS.
gas = IdealGasSystem(n_molecules=2000, kT=0.5, size=40.0, random_state=0).prepare().system_
for solver in (SDESolver(dt=0.005), LammpsSolver(dt=0.01, pairs=LAMMPS_PAIRS, fixes=LAMMPS_FIXES)):
    bath = System(
        elements=gas.elements,
        interactions=[*gas.interactions, LangevinThermostatInteraction('bath', target='gas', temperature=2.0)],
        space=gas.space,
        solver=solver,
        random_state=0,
    )
    velocities = bath.prepare().simulate(horizon=np.arange(21.0)).get_values("gas.x'")
    assert math.isclose((velocities[-5:] ** 2).sum(axis=2).mean() / 2, 2.0, rel_tol=0.05)

# The point, the element of every molecule.
flight = _flight(x=np.array([0.0, 0.0]), values={"x'": np.array([1.0, 2.0])}).prepare().simulate(horizon=np.arange(3.0))
assert np.allclose(flight.get_values('ball.x')[-1], [2.0, 2.0], rtol=1e-6, atol=1e-12)
assert np.allclose(flight.get_values("ball.x'")[-1], [1.0, 0.0], rtol=1e-6, atol=1e-12)
assert _flight(x=np.zeros((3, 2)), n_members=3).prepare().states_ == (
    'ball.x[i, 0]',
    'ball.x[i, 1]',
    "ball.x'[i, 0]",
    "ball.x'[i, 1]",
)
assert PointElement._visual == ('points', {'position': 'x'})
