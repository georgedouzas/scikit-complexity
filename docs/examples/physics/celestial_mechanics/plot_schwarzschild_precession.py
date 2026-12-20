"""
# Schwarzschild precession

A planet on a bound orbit around a static mass does not retrace its ellipse: in general relativity its closest
approach advances a little every turn, so the orbit draws a rosette.
"""

# %%
# The planet follows a timelike geodesic of the Schwarzschild metric, whose Christoffel symbols the space derives from
# the symbolic metric. Units have `G = c = 1` and the mass `M = 1`. The orbit has the semi-major axis `a = 100` and the
# eccentricity `e = 0.5`, and the run covers about three turns of its proper time. The default blueprint draws the
# planet in the equatorial plane with its path.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, diagonal_matrix, function, matrix, sin
from sklearn.base import clone

from shared.checks import check_system, expect_error
from shared.physics.geodesics import EQUATOR, GEODESIC_SOLVER, GeodesicParticleElement, SchwarzschildSpace
from shared.physics.relativity import GeodesicInteraction, SpacetimeSpace
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import SpaceError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class SchwarzschildPrecessionSystem(BaseSystem):
    """A massive particle on a bound orbit around a static mass.

    Its perihelion advances every turn.

    The particle follows a timelike geodesic of the Schwarzschild spacetime `SchwarzschildSpace`, in units with `G = c =
    1` and with its proper time as the time of the system. It starts at the periapsis `r₁ = a (1 - e)` of an orbit whose
    apoapsis is `r₂ = a (1 + e)`, with the energy `E` and the angular momentum `L` for which both are turning points of
    `E² = (1 - 2M/r) (1 + L²/r²) + (dr/dτ)²`. Unlike a Kepler ellipse, the orbit does not close: the periapsis advances
    by `6 π M / (a (1 - e²))` per turn when the orbit is far from the horizon, or `6 π G M / (c² a (1 - e²))` in other
    units, which accounts for the anomalous 43 arcseconds per century of Mercury. The system has the position
    `particle.x = (t, r, theta, phi)` and the four-velocity `particle.x'`.

    Args:
        semi_major_axis:
            The semi-major axis `a` of the orbit.

        eccentricity:
            The eccentricity `e` of the orbit, in `[0, 1)`.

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
            The eccentricity is outside `[0, 1)`, or the orbit comes closer than the innermost stable circular orbit.

    References:
        - Schwichtenberg 2020
        - Satz 2022
        - Schwarzschild 1916
        - Einstein 1915
        - Carroll 2004
    """

    _topics = ('general relativity', 'ode', 'second order', 'gravity', 'geodesics')
    _extras = ('physics-relativity',)

    def __init__(
        self,
        *,
        semi_major_axis: float = 100.0,
        eccentricity: float = 0.5,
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
        self.semi_major_axis = semi_major_axis
        self.eccentricity = eccentricity
        self.mass = mass

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The eccentricity is outside `[0, 1)`, or the orbit comes closer than the innermost stable circular
                orbit, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        if not 0 <= self.eccentricity < 1:
            error_msg = (
                f'The eccentricity of {owner} is {self.eccentricity!r}. Give a value in [0, 1) for a bound orbit.'
            )
            raise ValidationError(error_msg)
        periapsis = self.semi_major_axis * (1 - self.eccentricity)
        if periapsis <= 6 * self.mass:
            error_msg = (
                f'The semi_major_axis and eccentricity of {owner} put the periapsis {periapsis} inside the innermost '
                f'stable circular orbit at 6 M = {6 * self.mass}. Give a larger semi-major axis or a smaller '
                'eccentricity.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a massive particle on a bound orbit around a static mass."""
        periapsis, apoapsis = self.semi_major_axis * (1 - self.eccentricity), self.semi_major_axis * (
            1 + self.eccentricity
        )
        lapses = [1 - 2 * self.mass / radius for radius in (periapsis, apoapsis)]
        if self.eccentricity == 0:
            momentum_squared = self.mass * periapsis**2 / (periapsis - 3 * self.mass)
        else:
            momentum_squared = (lapses[1] - lapses[0]) / (lapses[0] / periapsis**2 - lapses[1] / apoapsis**2)
        energy = math.sqrt(lapses[0] * (1 + momentum_squared / periapsis**2))
        particle = GeodesicParticleElement(
            'particle',
            x=[0.0, periapsis, EQUATOR, 0.0],
            values={"x'": [energy / lapses[0], 0.0, 0.0, math.sqrt(momentum_squared) / periapsis**2]},
        )
        space = SchwarzschildSpace(mass=self.mass)
        geodesic = GeodesicInteraction('geodesic', target='particle', space=space)
        return System(
            self.label,
            elements=[particle],
            interactions=[geodesic],
            space=space,
        )


SYSTEM = 'schwarzschild_precession'

system = SchwarzschildPrecessionSystem(semi_major_axis=100.0, eccentricity=0.5)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-10)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(2001) * 10, observers=[observer])

# %%
# Advance of the periapsis
# ------------------------
# Far from the horizon the periapsis advances by `6 π M / (a (1 - e²))` per turn, about 0.25 radians here. The angles
# where the radial velocity turns positive, less whole turns, should step by about that much.

x = np.asarray(trajectory.get_values('particle.x'))
u = np.asarray(trajectory.get_values("particle.x'"))
radius, angle = x[:, 1], x[:, 3]
index = np.flatnonzero((u[:-1, 1] < 0) & (u[1:, 1] >= 0))
advances = np.diff(np.concatenate([[0.0], angle[index]])) - 2 * np.pi
fig, (orbit, steps) = plt.subplots(1, 2, figsize=(10, 4))
orbit.plot(radius * np.cos(angle), radius * np.sin(angle))
orbit.plot(0, 0, '*', color='black', markersize=10)
orbit.set_aspect('equal')
orbit.set_title('A rosette instead of an ellipse')
steps.bar(np.arange(1, len(advances) + 1), advances, label='simulated')
steps.axhline(6 * np.pi / (100 * 0.75), color='black', linestyle='--', label='6 π M / (a (1 - e²))')
steps.set_xlabel('turn')
steps.set_ylabel('advance of the periapsis (rad)')
steps.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a wide orbit advances its periapsis by the Einstein precession
# and stays timelike, a circular orbit keeps its radius, unbound and too close orbits and negative masses are rejected,
# and the spacetime of `shared.physics.relativity` derives its connection and curvature and moves points along its
# geodesics.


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


def _periapsis_angles(x, u):
    """Return the angles where the radial velocity turns from negative to positive, interpolated linearly."""
    radial, angle = u[:, 1], x[:, 3]
    index = np.flatnonzero((radial[:-1] < 0) & (radial[1:] >= 0))
    fraction = -radial[index] / (radial[index + 1] - radial[index])
    return angle[index] + fraction * (angle[index + 1] - angle[index])


check_system(SchwarzschildPrecessionSystem(semi_major_axis=100.0, eccentricity=0.5))
semi_major_axis, eccentricity = 1000.0, 0.5
period = 2 * math.pi * semi_major_axis**1.5
wide = SchwarzschildPrecessionSystem(semi_major_axis=semi_major_axis, eccentricity=eccentricity)
x, u = _series(_run(wide, 2.2 * period, period / 4000, GEODESIC), 'particle.x', "particle.x'")
angles = _periapsis_angles(x, u)
expected = 6 * math.pi / (semi_major_axis * (1 - eccentricity**2))
assert len(angles) == 2
np.testing.assert_allclose(np.diff(np.concatenate([[0.0], angles])) - 2 * math.pi, expected, rtol=0.02)
np.testing.assert_allclose(_norm(1.0, x, u), -1.0, atol=1e-8)
np.testing.assert_allclose(x[:, 2], math.pi / 2, rtol=1e-6)
circular = SchwarzschildPrecessionSystem(semi_major_axis=20.0, eccentricity=0.0)
x, _ = _series(_run(circular, 2000.0, 20.0, GEODESIC), 'particle.x', "particle.x'")
np.testing.assert_allclose(x[:, 1], 20.0, rtol=1e-7)
for arguments, message in [({'eccentricity': 1.0}, 'bound orbit'), ({'semi_major_axis': 10.0}, 'innermost stable')]:
    with expect_error(ValidationError, message):
        SchwarzschildPrecessionSystem(**arguments).prepare()
with expect_error(ValidationError, 'Give a positive mass'):
    SchwarzschildSpace(mass=-1.0).prepare()
defaults = SchwarzschildPrecessionSystem().prepare().simulate(horizon=np.arange(2001) * 10)
assert np.asarray(defaults.get_values('particle.x')).shape[1] == 4


def _geodesic_run(space, x, tangent, until):
    """Return the positions and tangents of a point that follows the geodesics of a space."""
    point = Element('point', values={'x': x, "x'": tangent})
    geodesic = GeodesicInteraction('geodesic', target='point', space=space)
    system = System(elements=[point], interactions=[geodesic], space=space, solver=GEODESIC).prepare()
    trajectory = system.simulate(horizon=np.arange(0.0, until + until / 50 / 2, until / 50))
    return np.hstack([trajectory.get_values('point.x'), trajectory.get_values("point.x'")])


def _check_spacetime():
    """Check `SpacetimeSpace` and `GeodesicInteraction` of `shared.physics.relativity`."""
    t, r, theta, phi, M = SR.var('t r theta phi M')
    lapse = 1 - 2 * M / r
    metric = diagonal_matrix(SR, [-lapse, 1 / lapse, r**2, r**2 * sin(theta) ** 2])

    def schwarzschild():
        return SpacetimeSpace(metric, (t, r, theta, phi))

    for space, message in [
        (SpacetimeSpace(), 'not variables'),
        (SpacetimeSpace(matrix(SR, [[1, 0], [0, 1]]), ('r', 'r')), 'repeat'),
        (SpacetimeSpace(matrix(SR, [[1, 0], [0, 1]]), ('r',)), 'one row per coordinate'),
        (SpacetimeSpace(matrix(SR, [[1, r], [0, 1]]), ('r', 'phi')), 'not symmetric'),
        (SpacetimeSpace(matrix(SR, [[1, 0], [0, 0]]), ('r', 'phi')), 'degenerate'),
        (SpacetimeSpace(None, ('r', 'phi')), 'no metric'),
    ]:
        with expect_error(ValidationError, message):
            space.prepare()
    space = SpacetimeSpace([[1, 0], [0, r**2]], ('r', 'phi')).prepare()
    assert isinstance(space, ContinuousSpace)
    assert (space.n_dim_, space.size_, space.shape_, space.periodic_, space.extent_) == (2, None, (), False, ())
    assert space.coordinates_ == (r, phi)
    assert clone(space).get_params()['coordinates'] == ('r', 'phi')
    space = SpacetimeSpace(matrix(SR, [[1, 0], [0, sin(theta) ** 2]]), (theta, phi)).prepare()
    assert bool((space.christoffel_[0][1][1] + sin(theta) * SR('cos(theta)')).simplify_full() == 0)
    assert bool((space.christoffel_[1][0][1] - SR('cot(theta)')).simplify_full() == 0)
    assert space.ricci_scalar_ == 2
    assert bool((space.riemann_[0][1][0][1] - sin(theta) ** 2).simplify_full() == 0)
    space = schwarzschild().prepare()
    assert all(bool(SR(entry).simplify_full() == 0) for entry in space.ricci_.list())
    assert all(bool(SR(entry).simplify_full() == 0) for entry in space.einstein_.list())
    assert bool((space.christoffel_[1][0][0] - M * (r - 2 * M) / r**3).simplify_full() == 0)
    assert bool((space.christoffel_[0][0][1] - M / (r * (r - 2 * M))).simplify_full() == 0)
    space = schwarzschild().set_params(curvature=False).prepare()
    assert space.christoffel_[2][1][2] == 1 / r
    assert (space.riemann_, space.ricci_, space.ricci_scalar_, space.einstein_) == (None, None, None, None)
    E = function('E')(r)
    space = SpacetimeSpace(diagonal_matrix(SR, [1 + 2 * E, r**2]), (r, phi)).prepare()
    assert bool((space.christoffel_[0][0][0] - E.diff(r) / (1 + 2 * E)).simplify_full() == 0)
    a = function('a')(t)
    friedmann = diagonal_matrix(SR, [-1, a**2, a**2 * r**2, a**2 * r**2 * sin(theta) ** 2])
    space = SpacetimeSpace(friedmann, (t, r, theta, phi)).prepare()
    mixed = space.inverse_metric_ * space.einstein_
    assert bool((mixed[0, 0] + 3 * a.diff(t) ** 2 / a**2).simplify_full() == 0)
    assert bool((mixed[1, 1] + (2 * a * a.diff(t, 2) + a.diff(t) ** 2) / a**2).simplify_full() == 0)
    space = schwarzschild().set_params(curvature=False).prepare()
    christoffel = space.christoffel_
    assert space.prepare().christoffel_ is christoffel
    assert space.set_params(curvature=True).prepare().christoffel_ is not christoffel
    assert space.ricci_ is not None
    plane = SpacetimeSpace([[1, 0], [0, r**2]], ('r', 'phi')).prepare()
    assert plane.set_params(metric=[[1, 0], [0, 4 * r**2]]).prepare().christoffel_[0][1][1] == -4 * r
    plane = SpacetimeSpace(matrix(SR, [[1, 0], [0, r**2]]), (r, phi))
    states = _geodesic_run(plane, [1.0, 0.0], [0.0, 1.0], 3.0)
    x, y = states[:, 0] * np.cos(states[:, 1]), states[:, 0] * np.sin(states[:, 1])
    np.testing.assert_allclose(x, 1.0, atol=1e-8)
    np.testing.assert_allclose(np.diff(y), 3.0 / 50, atol=1e-8)
    sphere = SpacetimeSpace(matrix(SR, [[1, 0], [0, sin(theta) ** 2]]), (theta, phi))
    states = _geodesic_run(sphere, [0.5, 0.3], [1.0, 0.0], 2.0)
    assert math.isclose(states[-1, 0], 2.5, abs_tol=1e-8)
    np.testing.assert_allclose(states[:, 1], 0.3, atol=1e-10)
    minkowski = SpacetimeSpace(matrix(SR, [[-(r**2), 0], [0, 1]]), (t, r))
    states = _geodesic_run(minkowski, [0.0, 1.0], [1.0, 1.0], 1.0)
    np.testing.assert_allclose(-(states[:, 1] ** 2) * states[:, 2] ** 2 + states[:, 3] ** 2, 0.0, atol=1e-8)
    assert states[-1, 1] > 1.0
    space = GeodesicInteraction('geodesic', target='point', space=plane).prepare().space.prepare()
    assert GeodesicInteraction._law_classes == (RateLaw,)
    assert space.christoffel_[0][1][1] == -r
    assert math.isclose(float(space.christoffel_[1][0][1].subs(r=2.0)), 0.5)
    for geodesic, error, message in [
        (GeodesicInteraction('geodesic', target='point', state='1x'), ValidationError, 'name of a state'),
        (GeodesicInteraction('geodesic', target='point', space=ContinuousSpace(n_dim=2)), SpaceError, 'Spacetime'),
        (GeodesicInteraction('geodesic', target='point'), SpaceError, 'Spacetime'),
    ]:
        with expect_error(error, message):
            geodesic.prepare()
    point = Element('point', values={'x': [1.0, 0.0, 0.0]})
    geodesic = GeodesicInteraction('geodesic', target='point', space=plane)
    system = System(elements=[point], interactions=[geodesic], space=ContinuousSpace(n_dim=3))
    with expect_error(ValidationError, '3 components for the 2 coordinates'):
        system.prepare()


_check_spacetime()
