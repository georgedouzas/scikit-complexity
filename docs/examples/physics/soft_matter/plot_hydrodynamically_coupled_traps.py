"""
# Hydrodynamically coupled traps

Two colloidal spheres held by optical tweezers a few micrometres apart are released together and caught again, over
and over. While they are free, the force of every thermal kick on one sphere moves the fluid around the other, so the
two diffuse together. The view shows the two spheres of radius 1 um, 3 um apart, as their traps blink.
"""

# %%
# The example builds `HydrodynamicallyCoupledTrapsSystem` with traps of stiffness 0.2 pN/um that stay on for 0.3 s and
# off for 0.1 s, and spheres of radius 1 um in water at room temperature. Every step of 5 ms is an Ermak-McCammon step
# of Brownian dynamics, whose random displacements have the covariance `2 kT M dt` of the Rotne-Prager-Yamakawa mobility
# `M`, so the system runs in discrete time and its frames count steps. The observer saves every tenth step with the
# default blueprint.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import matrix, oo, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.physics.particles import StokesianMobilityInteraction
from shared.physics.particles._stokesian_mobility import _mobility_matrix, _mobility_product, _source_flows
from skcomplex.components.laws.utils import pulse_train
from skcomplex.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable, PerMember, Role

SPHERES = ('points', {'position': 'x', 'radius': 1.0})


class TrappedSphereElement(Element):
    """Colloidal sphere at the position `x`, held by an optical trap.

    The traps hold the centre of every trap.

    The sphere has no friction of its own. A mobility interaction moves it through the fluid it shares with the other
    spheres, and its trap is one of the forces the mobility turns into velocities.

    Args:
        label:
            The label of the sphere or the group.

        x:
            The initial position.

        n_members:
            The number of spheres, or `None` for one.

        space:
            The continuous space of the spheres, or `None` for none.
    """

    _visual = SPHERES

    def __init__(
        self,
        label: str,
        *,
        x: npt.ArrayLike = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x


class BlinkingTrapsInteraction(StokesianMobilityInteraction):
    """Blinking optical traps on spheres that move through a shared fluid.

    The spheres move in steps of Brownian dynamics.

    Every sphere feels the harmonic force `-k (x - center)` of its own trap while the traps are on, for `on_time` of
    every period `on_time + off_time`, and no force while they are off. The mobility turns the forces on all spheres
    into their velocities, and the thermal energy `temperature` adds Brownian displacements whose correlations between
    spheres follow the same mobility, so spheres released from their traps diffuse together (Batchelor 1976). Every
    step lasts `dt`, and the time of the system counts steps.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of spheres.

        k:
            The stiffness of every trap.

        on_time:
            The time the traps stay on in every period.

        off_time:
            The time the traps stay off in every period.

        tensor:
            `'free-draining'`, `'oseen'`, or `'rotne-prager-yamakawa'`.

        root:
            `'cholesky'` or `'lanczos'`.

        radius:
            The radius of the spheres.

        viscosity:
            The viscosity of the fluid.

        temperature:
            The thermal energy `kT`.

        dt:
            The length of a step.

        center:
            The centre of the trap of every sphere, one row per sphere.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        on_time: float = 1.0,
        off_time: float = 0.0,
        tensor: str = 'rotne-prager-yamakawa',
        root: str = 'cholesky',
        radius: Annotated[float, RealSet.open(0, oo)] = 1.0,
        viscosity: Annotated[float, RealSet.open(0, oo)] = 1.0,
        temperature: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        dt: Annotated[float, RealSet.open(0, oo)] = 0.01,
        center: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(
            label,
            target=target,
            tensor=tensor,
            form='map',
            force=self._get_trap_force,
            root=root,
            radius=radius,
            viscosity=viscosity,
            temperature=temperature,
            dt=dt,
        )
        self.k = k
        self.on_time = on_time
        self.off_time = off_time
        self.center = center

    def _get_trap_force(self, namespace: SimpleNamespace) -> FreeModuleElement:
        """Return the force of the trap of a sphere.

        The trap is switched off for `off_time` of every period.
        """
        s = namespace
        step = s.get_value('time') * s.get_value('dt')
        on = 1 if self.off_time == 0 else pulse_train(step, self.on_time + self.off_time, self.on_time)
        return -s.get_value('k') * on * (s.get_value(f'{self.target}.x') - s.get_value('center'))


class HydrodynamicallyCoupledTrapsSystem(BaseSystem):
    """Two Brownian spheres in blinking optical traps.

    The free motion of the spheres is correlated through the fluid.

    The traps hold the spheres at a distance `separation` along `x`, and switch off for `off_time` after every
    `on_time`. While they are off the spheres diffuse freely, and the force on one moves the other through the mobility,
    so their displacements correlate as `M_12 / M_11`. That is about `3 a / (2 r)` along the line of centres and `3 a /
    (4 r)` across it. The units are micrometres, seconds, and piconewtons, so the defaults are spheres of radius 1 um in
    water at room temperature, and each step of the system lasts `step` seconds. The system has the positions
    `spheres.x`, while the traps `tweezers` hold the centre `center` of every trap.

    Args:
        separation:
            The distance between the centres of the traps.

        tensor:
            `'free-draining'`, `'oseen'`, or `'rotne-prager-yamakawa'`.

        root:
            `'cholesky'` or `'lanczos'`.

        radius:
            The radius of the spheres.

        viscosity:
            The viscosity of the fluid.

        kT:
            The thermal energy.

        k:
            The stiffness of the traps.

        on_time:
            The time the traps stay on in every period.

        off_time:
            The time the traps stay off in every period.

        step:
            The length of a step, in seconds.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Argun et al. 2021
        - Batchelor 1976
        - Rotne and Prager 1969
        - Magazzù et al. 2019
    """

    _topics = ('brownian motion', 'hydrodynamics', 'optical tweezers', 'blinking traps', 'correlated noise')

    def __init__(
        self,
        *,
        separation: float = 3.0,
        tensor: str = 'rotne-prager-yamakawa',
        root: str = 'cholesky',
        radius: float = 1.0,
        viscosity: float = 0.001,
        kT: float = 0.0041,
        k: float = 0.2,
        on_time: float = 0.3,
        off_time: float = 0.1,
        step: float = 0.005,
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
        self.separation = separation
        self.tensor = tensor
        self.root = root
        self.radius = radius
        self.viscosity = viscosity
        self.kT = kT
        self.k = k
        self.on_time = on_time
        self.off_time = off_time
        self.step = step

    def _build_system(self) -> System:
        """Return two spheres in blinking traps that share one fluid."""
        centers = [[-self.separation / 2, 0.0], [self.separation / 2, 0.0]]
        plane = ContinuousSpace(n_dim=2)
        spheres = TrappedSphereElement('spheres', x=centers, n_members=2, space=plane)
        traps = BlinkingTrapsInteraction(
            'tweezers',
            target='spheres',
            k=self.k,
            on_time=self.on_time,
            off_time=self.off_time,
            tensor=self.tensor,
            root=self.root,
            radius=self.radius,
            viscosity=self.viscosity,
            temperature=self.kT,
            dt=self.step,
            center=centers,
        )
        return System(self.label, components=[spheres, traps], space=plane)


SYSTEM = 'hydrodynamically_coupled_traps'
DT, ON, OFF = 5e-3, 0.3, 0.1

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
system = HydrodynamicallyCoupledTrapsSystem(random_state=0).prepare()
simulation = system.simulate(observers=[observer], horizon=2000)

# %%
# Released and caught again
# -------------------------
# While the traps are on, each sphere fluctuates about its centre with the variance `kT / k`. When they switch off the
# spheres wander away, and when they switch on again the traps pull them back within `gamma / k = 0.09 s`.

times = simulation.times * DT
positions = simulation.get_values('spheres.x')
fig, ax = plt.subplots(figsize=(7, 3.5))
for start in np.arange(ON, times[-1], ON + OFF):
    ax.axvspan(start, start + OFF, color='0.9')
ax.plot(times, positions[:, 0, 0] + 1.5, label='left sphere')
ax.plot(times, positions[:, 1, 0] - 1.5, label='right sphere')
ax.set_xlim(0, 4)
ax.set_xlabel('time (s)')
ax.set_ylabel('displacement along x (um)')
ax.set_title('Traps off in the grey windows')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# The correlation of free motion follows the mobility
# ---------------------------------------------------
# Batchelor showed that the steps of two free spheres correlate as the ratio `M_12 / M_11` of their mobilities. The
# Rotne-Prager-Yamakawa tensor gives `3 a / (2 r) - a^3 / r^3` along the line of centres and `3 a / (4 r) + a^3 /
# (2 r^3)` across it, and the Oseen tensor its leading terms. The steps of the spheres while the traps are off should
# follow these curves at every separation, and should not correlate at all without the hydrodynamic coupling.

separations = np.array([2.2, 2.5, 3.0, 4.0, 6.0, 8.0])


def free_correlations(separation, tensor, seed):
    """Return the correlations of the free steps of the spheres along and across their line of centres."""
    system = HydrodynamicallyCoupledTrapsSystem(separation=separation, tensor=tensor, random_state=seed)
    trajectory = system.prepare().simulate(horizon=10000)
    free = (trajectory.times[:-1] * DT) % (ON + OFF) >= ON - 1e-9
    steps = np.diff(trajectory.get_values('spheres.x'), axis=0)[free]
    return [np.corrcoef(steps[:, 0, axis], steps[:, 1, axis])[0, 1] for axis in (0, 1)]


coupled = np.array([free_correlations(r, 'rotne-prager-yamakawa', seed) for seed, r in enumerate(separations)])
uncoupled = np.array([free_correlations(r, 'free-draining', seed) for seed, r in enumerate(separations)])
grid = np.linspace(2.0, 8.5, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(grid, 1.5 / grid - 1 / grid**3, color='tab:blue', label='RPY, along')
ax.plot(grid, 0.75 / grid + 0.5 / grid**3, color='tab:orange', label='RPY, across')
ax.plot(grid, 1.5 / grid, color='tab:blue', linestyle=':', label='Oseen, along')
ax.plot(grid, 0.75 / grid, color='tab:orange', linestyle=':', label='Oseen, across')
ax.plot(separations, coupled[:, 0], 'o', color='tab:blue', label='simulation, along')
ax.plot(separations, coupled[:, 1], 's', color='tab:orange', label='simulation, across')
ax.plot(separations, uncoupled[:, 0], 'x', color='tab:gray', label='free-draining, along')
ax.axhline(0.0, color='black', linewidth=0.5)
ax.set_xlabel(f'distance between the centres (um), radius {1.0:.0f} um')
ax.set_ylabel('correlation of the free steps')
ax.set_title('Hydrodynamic correlation of two released spheres')
ax.legend(ncol=2, fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, released spheres move together as the mobility predicts,
# free-draining ones independently, and the traps hold them with the thermal variance. The checks of
# `StokesianMobilityInteraction` of `shared.physics.particles` follow: Stokes drag, the pair tensors, rotlets and
# stresslets, Brownian steps, and the errors it reports.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(HydrodynamicallyCoupledTrapsSystem(random_state=0))


def _free_steps(tensor, root='cholesky', separation=3.0):
    """Return the steps of both spheres while the traps are off, one row per step."""
    system = HydrodynamicallyCoupledTrapsSystem(separation=separation, tensor=tensor, root=root, random_state=0)
    trajectory = system.prepare().simulate(horizon=10000)
    steps = trajectory.times[:-1] * 5e-3
    free = (steps % 0.4) >= 0.3 - 1e-9
    return np.diff(trajectory.get_values('spheres.x'), axis=0)[free]


# Check that released spheres correlate along and across their line of centres as `M_12 / M_11` of RPY.
for root in ['cholesky', 'lanczos']:
    steps = _free_steps('rotne-prager-yamakawa', root)
    along = 6 * math.pi * (1 / (4 * math.pi * 3.0) - 1 / (6 * math.pi * 27.0))
    across = 6 * math.pi * (1 + 2 / 27) / (8 * math.pi * 3.0)
    np.testing.assert_allclose(np.corrcoef(steps[:, 0, 0], steps[:, 1, 0])[0, 1], along, rtol=0, atol=0.06)
    np.testing.assert_allclose(np.corrcoef(steps[:, 0, 1], steps[:, 1, 1])[0, 1], across, rtol=0, atol=0.06)
    diffusion = 4.1e-3 / (6 * math.pi * 1e-3)
    np.testing.assert_allclose(steps[:, 0].var(axis=0) / (2 * diffusion * 5e-3), [1.0, 1.0], rtol=0.1)

# Check that without hydrodynamic coupling the released spheres do not correlate.
steps = _free_steps('free-draining')
assert abs(np.corrcoef(steps[:, 0, 0], steps[:, 1, 0])[0, 1]) < 0.06

# Check that the spheres stay near their trap centres with the variance `kT / k` of the traps.
system = HydrodynamicallyCoupledTrapsSystem(off_time=0.0, random_state=0)
positions = system.prepare().simulate(horizon=10000).get_values('spheres.x')
np.testing.assert_allclose(positions[:, 0].mean(axis=0), [-1.5, 0.0], rtol=0, atol=0.05)
np.testing.assert_allclose(positions[:, 0].var(axis=0), np.full(2, 4.1e-3 / 0.2), rtol=0.25)


class SphereElement(Element):
    """Spheres with a position, an orientation, and a force and a trap centre of their own."""

    def __init__(
        self,
        label: str,
        *,
        x: npt.ArrayLike = 0.0,
        p: npt.ArrayLike = 0.0,
        f: npt.ArrayLike = 0.0,
        c: npt.ArrayLike = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.p = p
        self.f = f
        self.c = c


def _system(interaction, positions, *, orientations=None, forces=None, centers=None):
    """Return a system of spheres with given positions and per-sphere forces or trap centres."""
    positions = np.asarray(positions, dtype=float)
    size, dimension = positions.shape
    space = ContinuousSpace(n_dim=dimension)
    spheres = SphereElement(
        'spheres',
        x=positions,
        p=np.zeros_like(positions) if orientations is None else orientations,
        f=np.zeros_like(positions) if forces is None else forces,
        c=positions if centers is None else centers,
        n_members=size,
        space=space,
    )
    return System(components=[spheres, interaction], space=space)


def _velocities(interaction, positions, **kwargs):
    """Return the velocities of the spheres over a short run of the rate form."""
    system = _system(interaction, positions, **kwargs)
    trajectory = system.prepare().simulate(horizon=_horizon(1e-06, 1e-06))
    return (trajectory.get_values('spheres.x')[-1] - trajectory.get_values('spheres.x')[0]) / 1e-6


def _external(s):
    """Return the force of a sphere, its constant `f`."""
    return s.get_value('spheres.f')


# Check that a lone sphere moves at `F / (6 pi eta a)`.
stokes = StokesianMobilityInteraction('stokes', target='spheres', force=_external, radius=0.5, viscosity=2.0)
velocity = _velocities(stokes, [[0.0, 0.0, 0.0]], forces=[[3.0, 0.0, -1.0]])
np.testing.assert_allclose(velocity[0], np.array([3.0, 0.0, -1.0]) / (6 * math.pi * 2.0 * 0.5), rtol=1e-6)

# Check that a force on one sphere moves the other as the Oseen and Rotne-Prager-Yamakawa tensors give.
for tensor, along, across in [
    ('oseen', 1 / (4 * math.pi * 3.0), 1 / (8 * math.pi * 3.0)),
    (
        'rotne-prager-yamakawa',
        1 / (4 * math.pi * 3.0) - 1 / (6 * math.pi * 27.0),
        (1 + 2 / 27) / (8 * math.pi * 3.0),
    ),
    ('free-draining', 0.0, 0.0),
]:
    stokes = StokesianMobilityInteraction('stokes', target='spheres', force=_external, tensor=tensor)
    velocity = _velocities(stokes, [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], forces=[[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(velocity[1], [along, across, 0.0], rtol=1e-5, atol=1e-12)

# Check that positions in the plane move as the plane `z = 0` of the three-dimensional tensor.
stokes = StokesianMobilityInteraction('stokes', target='spheres', force=_external)
planar = _velocities(stokes, [[0.0, 0.0], [3.0, 0.0]], forces=[[1.0, 1.0], [0.0, 0.0]])
spatial = _velocities(stokes, [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], forces=[[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
np.testing.assert_allclose(planar, spatial[:, :2], rtol=1e-9)

# Check that the grand mobility is symmetric, positive definite for RPY overlaps, and equal to the product.
rng = np.random.default_rng(0)
x = rng.uniform(0, 3, size=(6, 3))
matrix_ = _mobility_matrix(x, (1.0, 1.0), 2)
np.testing.assert_allclose(matrix_, matrix_.T, rtol=1e-6, atol=1e-12)
assert np.linalg.eigvalsh(matrix_).min() > 0
load = rng.standard_normal(36)
velocity, angular = _mobility_product(
    x,
    load[:18].reshape(6, 3).copy(),
    load[18:].reshape(6, 3).copy(),
    (1.0, 1.0),
    2,
)
np.testing.assert_allclose(np.concatenate([velocity.ravel(), angular.ravel()]), matrix_ @ load, rtol=1e-6, atol=1e-12)

# Check that a torque moves another sphere as the rotlet and a force spins it by half the vorticity.
x = np.array([[0.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
torque = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
velocity, angular = _mobility_product(x, np.zeros((2, 3)), torque, (1.0, 1.0), 1)
np.testing.assert_allclose(velocity[1], np.cross(torque[0], x[1]) / (8 * math.pi * 64), rtol=1e-6, atol=1e-12)
np.testing.assert_allclose(angular[1], -torque[0] / (16 * math.pi * 64), rtol=1e-6, atol=1e-12)
force = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
velocity, angular = _mobility_product(x, force, np.zeros((2, 3)), (1.0, 1.0), 1)
np.testing.assert_allclose(angular[1], np.cross(force[0], x[1]) / (8 * math.pi * 64), rtol=1e-6, atol=1e-12)

# Check that the stresslet `sigma (e e - I / 3)` draws a sphere on its axis in at `sigma / (4 pi eta r^2)`.
x = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
stresslet = np.zeros((3, 3, 3))
stresslet[0] = 2.0 * (np.outer([1, 0, 0], [1, 0, 0]) - np.eye(3) / 3)
velocity, angular = _source_flows(x, stresslet, np.zeros((3, 3)), 1.0)
np.testing.assert_allclose(velocity[1], [-2.0 / (4 * math.pi * 9), 0.0, 0.0], rtol=1e-6, atol=1e-12)
np.testing.assert_allclose(velocity[2], [0.0, 2.0 / (8 * math.pi * 9), 0.0], rtol=1e-6, atol=1e-12)
np.testing.assert_allclose(angular[1], np.zeros(3), rtol=1e-6, atol=1e-12)
dipole = np.zeros((3, 3))
dipole[0] = [1.0, 0.0, 0.0]
velocity, _ = _source_flows(x, np.zeros((3, 3, 3)), dipole, 1.0)
np.testing.assert_allclose(velocity[1], [2.0 / 27, 0.0, 0.0], rtol=1e-6, atol=1e-12)
np.testing.assert_allclose(velocity[2], [-1.0 / 27, 0.0, 0.0], rtol=1e-6, atol=1e-12)

# Check that a constant torque turns the orientation about it at `T / (8 pi eta a^3)`.
spin = StokesianMobilityInteraction(
    'spin',
    target='spheres',
    orientation='p',
    torque=lambda s: vector([0.0, 0.0, 1.0]),
)
system = _system(spin, [[0.0, 0.0, 0.0]], orientations=[[1.0, 0.0, 0.0]])
turn = (
    system.prepare()
    .simulate(horizon=np.append(np.arange(0.0, 16 * math.pi**2, 0.1), 16 * math.pi**2))
    .get_values('spheres.p')
)
np.testing.assert_allclose(turn[-1, 0], [1.0, 0.0, 0.0], rtol=0, atol=1e-4)
np.testing.assert_allclose(np.linalg.norm(turn[:, 0], axis=1), 1.0, rtol=0, atol=1e-4)

# Check that an intrinsic velocity adds to the mobility and a planar torque is a number about `z`.
swim = StokesianMobilityInteraction(
    'swim',
    target='spheres',
    orientation='p',
    velocity=lambda s: 2 * s.get_value('spheres.p'),
    torque=lambda s: 8 * math.pi,
)
system = _system(swim, [[0.0, 0.0]], orientations=[[1.0, 0.0]])
trajectory = system.prepare().simulate(horizon=np.append(np.arange(0.0, math.pi / 2, 0.01), math.pi / 2))
np.testing.assert_allclose(trajectory.get_values('spheres.p')[-1, 0], [0.0, 1.0], rtol=0, atol=1e-4)
np.testing.assert_allclose(trajectory.get_values('spheres.x')[-1, 0], [2.0, 2.0], rtol=0, atol=1e-3)

# Check that a pair potential of the distance pushes overlapping spheres apart within its cutoff only.
repulsion = StokesianMobilityInteraction(
    'repulsion',
    target='spheres',
    potential=lambda s, r: s.get_value('radius') * (3 - r) ** 2,
    cutoff=3.0,
    tensor='free-draining',
)
velocity = _velocities(repulsion, [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
np.testing.assert_allclose(velocity[1, 0], 2.0 / (6 * math.pi), rtol=1e-4)
np.testing.assert_allclose(velocity[0, 0], -2.0 / (6 * math.pi), rtol=1e-4)
np.testing.assert_allclose(velocity[2], np.zeros(3), rtol=1e-6, atol=1e-12)


def _trap(s):
    """Return the harmonic force of stiffness 10 towards the centre of a sphere."""
    return -10 * (s.get_value('spheres.x') - s.get_value('spheres.c'))


# Check that free Brownian steps correlate as `M_12 / M_11` and trapped spheres reach the variance `kT / k`.
for root in ['cholesky', 'lanczos']:
    stokes = StokesianMobilityInteraction(
        'stokes',
        target='spheres',
        force=_trap,
        form='map',
        temperature=0.01,
        dt=0.05,
        root=root,
    )
    system = _system(stokes, [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    positions = system.set_params(random_state=0).prepare().simulate(horizon=4000).get_values('spheres.x')
    steps = np.diff(positions, axis=0)
    along = 6 * math.pi * (1 / (4 * math.pi * 2.5) - 1 / (6 * math.pi * 2.5**3))
    across = 6 * math.pi * (1 + 2 / (3 * 2.5**2)) / (8 * math.pi * 2.5)
    np.testing.assert_allclose(np.corrcoef(steps[:, 0, 0], steps[:, 1, 0])[0, 1], along, rtol=0, atol=0.05)
    np.testing.assert_allclose(np.corrcoef(steps[:, 0, 1], steps[:, 1, 1])[0, 1], across, rtol=0, atol=0.05)
    np.testing.assert_allclose(positions[:, 0].var(axis=0), np.full(3, 0.001), rtol=0.3)

# Check that rotational Brownian steps decorrelate an orientation as `exp(-2 D_r t)` and keep it a unit vector.
stokes = StokesianMobilityInteraction(
    'stokes',
    target='spheres',
    orientation='p',
    form='map',
    temperature=1.0,
    dt=0.01,
)
size = 50
rng = np.random.default_rng(1)
positions = rng.uniform(0, 1000, size=(size, 3))
orientations = np.tile([0.0, 0.0, 1.0], (size, 1))
system = _system(stokes, positions, orientations=orientations)
turned = system.set_params(random_state=0).prepare().simulate(horizon=100).get_values('spheres.p')
rotation = 1 / (8 * math.pi)
np.testing.assert_allclose(turned[-1, :, 2].mean(), math.exp(-2 * rotation), rtol=0, atol=0.08)
np.testing.assert_allclose(np.linalg.norm(turned[-1], axis=1), 1.0, rtol=1e-6, atol=1e-12)

# Check that noise from an Oseen mobility of overlapping spheres raises an error that suggests RPY.
stokes = StokesianMobilityInteraction('stokes', target='spheres', tensor='oseen', form='map', temperature=1.0)
system = _system(stokes, [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]])
with expect_error(ValidationError, 'rotne-prager-yamakawa'):
    system.set_params(random_state=0).prepare().simulate(horizon=2)

# Check that unknown variants, functions that are not callable, and noise in the rate form are reported.
for arguments, message in [
    ({'tensor': 'stokeslet'}, 'Unknown tensor'),
    ({'form': 'flow'}, 'Unknown form'),
    ({'root': 'eigen'}, 'Unknown root'),
    ({'force': 1.0}, 'Give a function'),
    ({'temperature': 1.0}, "form='map'"),
]:
    with expect_error(ValidationError, message):
        StokesianMobilityInteraction('stokes', target='spheres', **arguments).prepare()

# Check that a stresslet whose shape does not match the positions is reported when the laws are built.
stokes = StokesianMobilityInteraction(
    'stokes',
    target='spheres',
    stresslet=lambda s: matrix([[1.0, 0.0], [0.0, -1.0]]),
)
with expect_error(ValidationError, '3 by 3'):
    _system(stokes, [[0.0, 0.0, 0.0]]).prepare().simulate(horizon=np.arange(1) * 0.1)
