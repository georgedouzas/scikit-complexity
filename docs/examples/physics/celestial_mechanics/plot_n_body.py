"""
# N-body

Three equal stars chase each other along one figure-eight curve, the periodic orbit of Chenciner and Montgomery: each
star crosses the middle in turn, and after one period every star is back where it started.
"""

# %%
# The preset `'figure_eight'` gives the masses, positions, and velocities of the orbit, with period 6.3259 for
# `G = 1`. The run covers one period, and the default blueprint shows the stars in the plane with their paths.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import InertiaInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

type Preset = tuple[float, list[float], list[list[float]], list[list[float]]]

FIGURE_EIGHT: Preset = (
    1.0,
    [1.0, 1.0, 1.0],
    [[-0.97000436, 0.24308753], [0.97000436, -0.24308753], [0.0, 0.0]],
    [[0.466203685, 0.43236573], [0.466203685, 0.43236573], [-0.93240737, -0.86473146]],
)


INNER_SOLAR_SYSTEM: Preset = (
    4 * math.pi**2,
    [1.0, 1.66e-7, 2.45e-6, 3.0e-6, 3.23e-7],
    [[0.0, 0.0], [0.387, 0.0], [0.723, 0.0], [1.0, 0.0], [1.524, 0.0]],
    [
        [0.0, 0.0],
        [0.0, 2 * math.pi / math.sqrt(0.387)],
        [0.0, 2 * math.pi / math.sqrt(0.723)],
        [0.0, 2 * math.pi],
        [0.0, 2 * math.pi / math.sqrt(1.524)],
    ],
)


PRESETS = {'figure_eight': FIGURE_EIGHT, 'inner_solar_system': INNER_SOLAR_SYSTEM}


class GravityInteraction(Interaction):
    """Newtonian gravity between two particles.

    The energy is `-G * m_first * m_second / |x_first - x_second|`, and its gradient moves both particles: the first
    follows `x_first'' = -G m_second (x_first - x_second) / |x_first - x_second|³` and the second the opposite pull
    `x_second'' = G m_first (x_first - x_second) / |x_first - x_second|³`, with the masses of the interactions
    `inertia`.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first particle.

        second:
            The path of the second particle.

        G:
            The gravitational constant.

        inertia:
            The labels of the interactions that hold the masses of the first and of the second particle, such as
            an `InertiaInteraction`.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        G: Annotated[float, RealSet.open(0, oo)] = 1.0,
        inertia: tuple[str, str] = ('first_inertia', 'second_inertia'),
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.G = G
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the accelerations of the positions `x` of both particles.

        Args:
            context:
                The namespace of the particles, the time `t`, and the parameters.
        """
        super()._prepare(context)
        first, second = context.first, context.second
        gap = first.x - second.x
        pull = context.G * gap / sqrt(gap.dot_product(gap)) ** 3
        t = context.t
        first_mass, second_mass = (getattr(context, label).mass for label in self.inertia)
        self.laws_ = [
            DynamicLaw(target=first.x.diff(t, 2), rate=-second_mass * pull),
            DynamicLaw(target=second.x.diff(t, 2), rate=first_mass * pull),
        ]


class NBodySystem(BaseSystem):
    """Bodies in the plane that attract each other pairwise by Newtonian gravity.

    The preset `'figure_eight'` is the periodic orbit of three equal masses found by Chenciner and Montgomery, with
    period 6.3259 for `G = 1`. The preset `'inner_solar_system'` is the Sun with Mercury, Venus, the Earth, and Mars on
    circular orbits, in astronomical units and years, with `G = 4 π²`. Masses, positions, velocities, or `G` given
    explicitly replace those of the preset. The system has the particles `body_<i>` in two dimensions, and the
    interaction `inertia_<i>` holds the mass of `body_<i>`.

    Args:
        preset:
            `'figure_eight'` or `'inner_solar_system'`.

        masses:
            The masses of the bodies, or `None` for those of the preset.

        positions:
            The initial positions of the bodies, or `None` for those of the preset.

        velocities:
            The initial velocities of the bodies, or `None` for those of the preset.

        G:
            The gravitational constant, or `None` for that of the preset.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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

    Raises:
        ValidationError:
            The preset is unknown.

    References:
        - Argun et al. 2021
        - Dilão 2023
        - Chenciner and Montgomery 2000
    """

    _topics = ('mechanics', 'ode', 'gravity', 'chaos')

    def __init__(
        self,
        *,
        preset: str = 'figure_eight',
        masses: Sequence[float] | None = None,
        positions: Sequence[Sequence[float]] | None = None,
        velocities: Sequence[Sequence[float]] | None = None,
        G: float | None = None,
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
        self.preset = preset
        self.masses = masses
        self.positions = positions
        self.velocities = velocities
        self.G = G

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The preset is unknown, named in the message.
        """
        super()._check()
        if self.preset not in PRESETS:
            error_msg = (
                f'The preset of {self._get_owner()} is {self.preset!r}. Use one of {", ".join(sorted(PRESETS))}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of bodies in the plane that attract pairwise by Newtonian gravity."""
        preset_G, preset_masses, preset_positions, preset_velocities = PRESETS[self.preset]
        masses = preset_masses if self.masses is None else self.masses
        positions = preset_positions if self.positions is None else self.positions
        velocities = preset_velocities if self.velocities is None else self.velocities
        G = preset_G if self.G is None else self.G
        bodies = [
            Element(f'body_{index}', values={'x': list(position), "x'": list(velocity)})
            for index, (position, velocity) in enumerate(zip(positions, velocities, strict=True))
        ]
        inertias = [
            InertiaInteraction(f'inertia_{index}', target=f'body_{index}', mass=mass)
            for index, mass in enumerate(masses)
        ]
        attractions = [
            GravityInteraction(
                f'gravity_{first}_{second}',
                first=f'body_{first}',
                second=f'body_{second}',
                G=G,
                inertia=(f'inertia_{first}', f'inertia_{second}'),
            )
            for first, second in itertools.combinations(range(len(bodies)), 2)
        ]
        return System(
            self.label,
            elements=bodies,
            interactions=[*inertias, *attractions],
            space=ContinuousSpace(n_dim=2),
        )


SYSTEM = 'n_body'
PERIOD = 6.3259

system = NBodySystem(preset='figure_eight')
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = system.prepare().simulate(observers=[observer], horizon=PERIOD)

# %%
# Return after one period
# -----------------------
# Over three periods, the distance of the configuration from its initial state should fall back to almost zero at
# every multiple of the period, and the three stars should share a single figure-eight path.

run = NBodySystem(preset='figure_eight').prepare().simulate(horizon=np.arange(0.0, 3 * PERIOD + 0.005 / 2, 0.005))
positions = np.stack([np.asarray(run.get_values(f'body_{index}.x')) for index in range(3)], axis=1)
distance = np.linalg.norm(positions - positions[0], axis=(1, 2))
fig, (paths, returns) = plt.subplots(1, 2, figsize=(10, 4))
for index in range(3):
    paths.plot(positions[:, index, 0], positions[:, index, 1], linewidth=1, label=f'star {index}')
paths.set_aspect('equal')
paths.set_xlabel('x')
paths.set_ylabel('y')
paths.set_title('One shared figure-eight path')
paths.legend()
returns.plot(run.times, distance)
for multiple in range(1, 4):
    returns.axvline(multiple * PERIOD, linestyle='--', color='grey')
returns.set_xlabel('time')
returns.set_ylabel('distance from the initial configuration')
returns.set_title('Periodic return, dashed lines at multiples of 6.3259')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, gravity keeps a light planet on its circular orbit, the three
# bodies of the figure eight come back after one period with no total momentum, and the Earth of the inner solar system
# goes around the Sun once a year.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(NBodySystem(preset='figure_eight'))
circular = System(
    elements=[
        Element('sun', values={'x': [0.0, 0.0]}),
        Element('planet', values={'x': [10.0, 0.0], "x'": [0.0, 10.0]}),
    ],
    interactions=[
        InertiaInteraction('sun_inertia', target='sun', mass=1000.0),
        InertiaInteraction('planet_inertia', target='planet', mass=1e-6),
        GravityInteraction('gravity', first='sun', second='planet', G=1.0, inertia=('sun_inertia', 'planet_inertia')),
    ],
    space=ContinuousSpace(n_dim=2),
    solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
)
orbit = circular.prepare().simulate(horizon=_horizon(6, 0.5))
radius = np.linalg.norm(orbit.get_values('planet.x') - orbit.get_values('sun.x'), axis=1)
assert np.allclose(radius, 10.0, rtol=1e-4)
eight = _run(NBodySystem(), 6.32591398, 6.32591398 / 100)
for index in range(3):
    position = _series(eight, f'body_{index}.x')[0]
    assert np.allclose(position[-1], position[0], atol=1e-4)
momentum = sum(_series(eight, f"body_{index}.x'")[0] for index in range(3))
assert np.abs(momentum).max() < 1e-8
solar = _run(NBodySystem(preset='inner_solar_system'), 1.0, 0.01)
sun, earth = _series(solar, 'body_0.x', 'body_3.x')
np.testing.assert_allclose(np.linalg.norm(earth - sun, axis=1), 1.0, rtol=1e-3)
assert np.allclose(earth[-1] - sun[-1], [1.0, 0.0], atol=0.01)
