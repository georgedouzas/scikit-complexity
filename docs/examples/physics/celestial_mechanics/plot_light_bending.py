"""
# Light bending

A light ray that grazes a mass bends towards it by twice the angle Newton's gravity gives a particle at the speed of
light, the effect the solar eclipse of 1919 measured.
"""

# %%
# The ray follows a null geodesic of the Schwarzschild metric of the mass `M = 1`, in units with `G = c = 1`. It starts
# 2000 units behind the mass, offset by the impact parameter `b = 20`, and runs along the axis. The default blueprint
# draws the ray in the plane of its path.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from shared.checks import check_system, expect_error
from shared.physics.geodesics import EQUATOR, GEODESIC_SOLVER, GeodesicParticleElement, SchwarzschildSpace
from shared.physics.relativity import GeodesicInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class LightBendingSystem(BaseSystem):
    """A light ray that passes a static mass and is deflected towards it.

    The ray follows a null geodesic of the Schwarzschild spacetime `SchwarzschildSpace`, in units with `G = c = 1`, with
    the affine parameter as the time of the system. It starts at the distance `D` along the axis behind the mass, offset
    by the impact parameter `b`, aimed parallel to the axis, with the energy `E = 1` and the angular momentum `L = b`.
    Far from the mass the ray bends by `4 M / b`, twice the Newtonian deflection of a particle at the speed of light, as
    the eclipse of 1919 measured for starlight that grazes the Sun. The system has the position `photon.x = (t, r,
    theta, phi)` and the tangent `photon.x'`.

    Args:
        impact_parameter:
            The impact parameter `b`, the distance of the unbent ray from the mass.

        distance:
            The distance `D` along the axis from which the ray starts.

        mass:
            The mass `M` of the central body.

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
            The ray would be captured by the mass, its impact parameter being at most `3 √3 M`, or it starts closer
            than its impact parameter.

    References:
        - Schwichtenberg 2020
        - Satz 2022
        - Einstein 1915
        - Dyson, Eddington, and Davidson 1920
    """

    _topics = ('general relativity', 'ode', 'second order', 'gravity', 'geodesics', 'light')
    _extras = ('physics-relativity',)

    def __init__(
        self,
        *,
        impact_parameter: float = 20.0,
        distance: float = 2000.0,
        mass: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = GEODESIC_SOLVER,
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
        self.impact_parameter = impact_parameter
        self.distance = distance
        self.mass = mass

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The impact parameter lets the mass capture the ray, or the distance is not larger than the impact
                parameter, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        if self.impact_parameter <= 3 * math.sqrt(3) * self.mass:
            error_msg = (
                f'The impact_parameter of {owner} is {self.impact_parameter!r}, at most 3 √3 M = '
                f'{3 * math.sqrt(3) * self.mass}, so the mass captures the ray. Give a larger impact parameter.'
            )
            raise ValidationError(error_msg)
        if self.distance <= self.impact_parameter:
            error_msg = (
                f'The distance of {owner} is {self.distance!r}, not larger than the impact parameter '
                f'{self.impact_parameter}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a light ray that passes a static mass and is deflected towards it."""
        radius = math.hypot(self.distance, self.impact_parameter)
        lapse = 1 - 2 * self.mass / radius
        radial = -math.sqrt(1 - lapse * self.impact_parameter**2 / radius**2)
        photon = GeodesicParticleElement(
            'photon',
            x=[0.0, radius, EQUATOR, math.atan2(self.impact_parameter, -self.distance)],
            values={"x'": [1 / lapse, radial, 0.0, -self.impact_parameter / radius**2]},
        )
        space = SchwarzschildSpace(mass=self.mass)
        geodesic = GeodesicInteraction('geodesic', target='photon', space=space)
        return System(
            self.label,
            elements=[photon],
            interactions=[geodesic],
            space=space,
        )


SYSTEM = 'light_bending'

system = LightBendingSystem(impact_parameter=20.0, distance=2000.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-10)
simulation = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(1001) * 4, observers=[observer])

# %%
# Deflection against the impact parameter
# ---------------------------------------
# The direction of the ray after it passes the mass gives its deflection, close to `4 M / b` with a correction of order
# `(M / b)²`. Rays of several impact parameters show the deflection falling as `1 / b`.

impacts = np.array([10.0, 20.0, 40.0, 80.0])
deflections = []
for impact in impacts:
    ray = LightBendingSystem(impact_parameter=impact, distance=2000.0)
    trajectory = ray.set_params(solver=solver).prepare().simulate(horizon=np.arange(1001) * 4.0)
    x = np.asarray(trajectory.get_values('photon.x'))[-1]
    u = np.asarray(trajectory.get_values("photon.x'"))[-1]
    vx = u[1] * np.cos(x[3]) - x[1] * np.sin(x[3]) * u[3]
    vy = u[1] * np.sin(x[3]) + x[1] * np.cos(x[3]) * u[3]
    deflections.append(-np.arctan2(vy, vx))
x = np.asarray(simulation.get_values('photon.x'))
fig, (path, angle) = plt.subplots(1, 2, figsize=(10, 4))
path.plot(x[:, 1] * np.cos(x[:, 3]), x[:, 1] * np.sin(x[:, 3]))
path.plot(0, 0, '*', color='black', markersize=10)
path.set_xlim(-300, 300)
path.set_ylim(-60, 60)
path.set_title('The ray bends towards the mass')
angle.loglog(impacts, deflections, 'o', label='simulated')
angle.loglog(impacts, 4 / impacts, '--', color='black', label='4 M / b')
angle.set_xlabel('impact parameter b')
angle.set_ylabel('deflection (rad)')
angle.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the ray turns by the exact deflection of a null geodesic, `4 M /
# b` to first order, and stays null, and captured rays and starts too close are rejected.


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


GEODESIC = ScipyODESolver(method='DOP853', rtol=1e-11, atol=1e-11)


def _norm(mass, x, u):
    """Return `g_(mu nu) u^mu u^nu` of four-velocities in the Schwarzschild metric in the equatorial plane."""
    lapse = 1 - 2 * mass / x[:, 1]
    return -lapse * u[:, 0] ** 2 + u[:, 1] ** 2 / lapse + x[:, 1] ** 2 * u[:, 3] ** 2


check_system(LightBendingSystem(impact_parameter=20.0, distance=2000.0))
impact, distance = 100.0, 1e5
x, u = _series(
    _run(LightBendingSystem(impact_parameter=impact, distance=distance), 2 * distance, 50.0, GEODESIC),
    'photon.x',
    "photon.x'",
)
vx = u[:, 1] * np.cos(x[:, 3]) - x[:, 1] * np.sin(x[:, 3]) * u[:, 3]
vy = u[:, 1] * np.sin(x[:, 3]) + x[:, 1] * np.cos(x[:, 3]) * u[:, 3]
deflection = -math.atan2(vy[-1], vx[-1])
assert math.isclose(deflection, 4 / impact + 15 * math.pi / (4 * impact**2), rel_tol=0.01)
np.testing.assert_allclose(_norm(1.0, x, u), 0.0, atol=1e-8)
turning = brentq(lambda inverse: 1 / impact**2 - inverse**2 + 2 * inverse**3, 0.0, 1 / impact * 1.1)


def _integrand(root):
    """Return the turning rate of the ray at `1/r = turning (1 - root²)`, regular at the closest approach."""
    inverse = turning * (1 - root**2)
    return 2 * turning * root / math.sqrt(1 / impact**2 - inverse**2 + 2 * inverse**3)


exact = 2 * quad(_integrand, 0.0, 1.0)[0] - math.pi
assert math.isclose(exact, 4 / impact + 15 * math.pi / (4 * impact**2), rel_tol=1e-2)
assert math.isclose(deflection, exact, rel_tol=2e-3)
for arguments, message in [({'impact_parameter': 5.0}, 'captures'), ({'distance': 10.0}, 'not larger')]:
    with expect_error(ValidationError, message):
        LightBendingSystem(**arguments).prepare()
