"""
# Kerr frame dragging

A particle dropped without angular momentum towards a spinning mass does not fall straight in: the spin drags space
around with it, and the particle turns faster the deeper it falls.
"""

# %%
# The particle follows a timelike geodesic of the Kerr metric of the mass `M = 1` and the spin `a = 0.9`, in units with
# `G = c = 1`, starting at rest at the radius 10 in the equatorial plane. The default blueprint draws its path.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import QQ, SR, Expression, cos, matrix, sin
from sage.structure.element import Matrix

from shared.checks import check_system, expect_error
from shared.physics.geodesics import EQUATOR, GEODESIC_SOLVER, GeodesicParticleElement
from shared.physics.relativity import GeodesicInteraction, SpacetimeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class KerrSpace(SpacetimeSpace):
    """Spacetime outside a spinning mass `M`, the Kerr metric.

    The mass has the angular momentum `M a`, and the metric is in Boyer-Lindquist coordinates.

    With `Σ = r² + a² cos²θ` and `Δ = r² - 2 M r + a²`, the line element in `(t, r, theta, phi)` is
    `ds² = -(1 - 2Mr/Σ) dt² - (4 M a r sin²θ / Σ) dt dφ + Σ/Δ dr² + Σ dθ² + (r² + a² + 2 M a² r sin²θ / Σ) sin²θ dφ²`,
    in units with `G = c = 1`. The term in `dt dφ` drags the frames of free particles around the spin axis. The mass and
    the spin enter the metric as exact rationals, which keeps the symbolic derivation fast.

    Args:
        mass:
            The mass `M`.

        spin:
            The spin parameter `a`, the angular momentum per unit mass, between `-M` and `M`.

        curvature:
            Whether `prepare` derives the curvature tensors besides the Christoffel symbols, which takes long.

        label:
            The label of the space in its system.

    Raises:
        ValidationError:
            The mass is not positive, or the spin exceeds the mass.
    """

    def __init__(
        self,
        mass: float = 1.0,
        spin: float = 0.5,
        *,
        curvature: bool = False,
        label: str = 'space',
    ) -> None:
        super().__init__(curvature=curvature, label=label)
        self.mass = mass
        self.spin = spin

    def _get_coordinates(self) -> tuple[Expression, ...]:
        """Return the coordinates `(t, r, theta, phi)`."""
        return tuple(SR.var(name) for name in ('t', 'r', 'theta', 'phi'))

    def _get_metric(self) -> Matrix:
        """Return the Kerr metric of the mass and the spin.

        Returns:
            metric:
                The metric in the coordinates `(t, r, theta, phi)`.

        Raises:
            ValidationError:
                The mass is not positive, or the spin exceeds the mass.
        """
        if not self.mass > 0 or not abs(self.spin) <= self.mass:
            error_msg = (
                f'{type(self).__name__} has the mass {self.mass!r} and the spin {self.spin!r}. Give a positive mass '
                'and a spin no larger than it.'
            )
            raise ValidationError(error_msg)
        _, r, theta, _ = self._get_coordinates()
        mass, spin = QQ(self.mass), QQ(self.spin)
        sigma = r**2 + spin**2 * cos(theta) ** 2
        delta = r**2 - 2 * mass * r + spin**2
        drag = -2 * mass * spin * r * sin(theta) ** 2 / sigma
        return matrix(
            SR,
            4,
            4,
            {
                (0, 0): -(1 - 2 * mass * r / sigma),
                (0, 3): drag,
                (3, 0): drag,
                (1, 1): sigma / delta,
                (2, 2): sigma,
                (3, 3): (r**2 + spin**2 + 2 * mass * spin**2 * r * sin(theta) ** 2 / sigma) * sin(theta) ** 2,
            },
        )


class KerrFrameDraggingSystem(BaseSystem):
    """A particle without angular momentum that falls into a spinning mass.

    The mass drags the particle around it.

    The particle follows a timelike geodesic of the Kerr spacetime `KerrSpace` in the equatorial plane, in units with `G
    = c = 1`, with its proper time as the time of the system. It starts at rest in the radius at `r₀`, with zero angular
    momentum `L = g_tφ dt/dτ + g_φφ dφ/dτ = 0`. A particle without angular momentum around a static mass falls straight
    in, but the spin drags the frames around it: the particle turns with the angular velocity `dφ/dt = -g_tφ / g_φφ = 2
    M a / (r³ + a² r + 2 M a²)` of the frames at its radius, faster as it falls. The system has the position `particle.x
    = (t, r, theta, phi)` and the four-velocity `particle.x'`.

    Args:
        radius:
            The initial radius `r₀`.

        mass:
            The mass `M` of the central body.

        spin:
            The spin parameter `a`, between `-M` and `M`.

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
            The particle starts inside the ergosphere, at a radius of at most `2 M`.

    References:
        - Schwichtenberg 2020
        - Kerr 1963
        - Bardeen, Press, and Teukolsky 1972
    """

    _topics = ('general relativity', 'ode', 'second order', 'gravity', 'geodesics', 'frame dragging')
    _extras = ('physics-relativity',)

    def __init__(
        self,
        *,
        radius: float = 10.0,
        mass: float = 1.0,
        spin: float = 0.9,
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
        self.radius = radius
        self.mass = mass
        self.spin = spin

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The radius is inside the ergosphere, named in the message.
        """
        super()._check()
        if self.radius <= 2 * self.mass:
            error_msg = (
                f'The radius of {self._get_owner()} is {self.radius!r}, inside the ergosphere at 2 M = '
                f'{2 * self.mass}. Give a larger radius.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a particle without angular momentum that falls into a spinning mass."""
        space = KerrSpace(mass=self.mass, spin=self.spin)
        g_tt = -(1 - 2 * self.mass / self.radius)
        g_tphi = -2 * self.mass * self.spin / self.radius
        g_phiphi = self.radius**2 + self.spin**2 + 2 * self.mass * self.spin**2 / self.radius
        omega = -g_tphi / g_phiphi
        rate = 1 / math.sqrt(-(g_tt + 2 * g_tphi * omega + g_phiphi * omega**2))
        particle = GeodesicParticleElement(
            'particle',
            x=[0.0, self.radius, EQUATOR, 0.0],
            values={"x'": [rate, 0.0, 0.0, omega * rate]},
        )
        geodesic = GeodesicInteraction('geodesic', target='particle', space=space)
        return System(
            self.label,
            elements=[particle],
            interactions=[geodesic],
            space=space,
        )


SYSTEM = 'kerr_frame_dragging'

system = KerrFrameDraggingSystem(radius=10.0, spin=0.9)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-10)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(221) * 0.15, observers=[observer])

# %%
# Angular velocity of the frames
# ------------------------------
# A particle without angular momentum turns with the frames at its radius, at the angular velocity
# `dφ/dt = 2 M a / (r³ + a² r + 2 M a²)` that the term `g_tφ` of the metric sets.

x = np.asarray(trajectory.get_values('particle.x'))
u = np.asarray(trajectory.get_values("particle.x'"))
radius, angle = x[:, 1], x[:, 3]
fig, (path, rate) = plt.subplots(1, 2, figsize=(10, 4))
path.plot(radius * np.cos(angle), radius * np.sin(angle))
path.add_patch(plt.Circle((0, 0), 1 + np.sqrt(1 - 0.81), color='black'))
path.set_aspect('equal')
path.set_title('The fall winds around the spin axis')
rate.plot(radius, u[:, 3] / u[:, 0], label='simulated')
rate.plot(radius, 1.8 / (radius**3 + 0.81 * radius + 1.62), '--', color='black', label='frame dragging')
rate.set_xlabel('radius r')
rate.set_ylabel('dφ/dt')
rate.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a particle without angular momentum turns with the frames as it
# falls and falls straight into a mass without spin, and starts inside the ergosphere and spins above the mass are
# rejected.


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


check_system(KerrFrameDraggingSystem(radius=10.0, spin=0.9))
spin = 0.9
x, u = _series(_run(KerrFrameDraggingSystem(radius=10.0, spin=spin), 30.0, 0.5, GEODESIC), 'particle.x', "particle.x'")
r = x[:, 1]
np.testing.assert_allclose(u[:, 3] / u[:, 0], 2 * spin * 1.0 / (r**3 + spin**2 * r + 2 * spin**2), rtol=1e-7)
assert np.all(np.diff(r) < 0)
assert np.all(np.diff(x[:, 3]) > 0)
assert x[-1, 3] > 0.1
x, _ = _series(_run(KerrFrameDraggingSystem(radius=10.0, spin=0.0), 30.0, 0.5, GEODESIC), 'particle.x', "particle.x'")
np.testing.assert_allclose(x[:, 3], 0.0, atol=1e-12)
with expect_error(ValidationError, 'ergosphere'):
    KerrFrameDraggingSystem(radius=1.5).prepare()
with expect_error(ValidationError, 'Give a positive mass'):
    KerrSpace(mass=1.0, spin=2.0).prepare()
