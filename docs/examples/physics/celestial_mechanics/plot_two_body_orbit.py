"""
# Two-body orbit

A light planet around a heavy star traces a closed ellipse with the star at one focus, racing through its closest
approach and crawling at its farthest point, so that the line to the star sweeps equal areas in equal times.
"""

# %%
# The planet moves in its coordinate relative to the star, under the Hamiltonian `H = |p|^2 / 2 - G M / |q|` of the
# Kepler problem. It starts at its closest approach, 10 units from the star, with the speed of an orbit of eccentricity
# 0.6. Its period is `2π sqrt(a^3 / (G M))`, about 24.8 for the semi-major axis `a = 25`, and the run covers one period
# with the symplectic Yoshida solver of fourth order. The default blueprint shows the star and the path of the planet.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, sqrt

from shared.checks import check_system
from shared.physics.mechanics import HamiltonianInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver, SymplecticSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

TWO_BODY_ORBIT_SOLVER = SymplecticSolver(order=4)


def _get_star(**_: float) -> list[list[float]]:
    """Return the position of the star at the origin of the relative coordinate."""
    return [[0.0, 0.0]]


class KeplerBodyElement(Element):
    """Planet at `(x, y)` relative to a heavy star, with canonical momenta `(px, py)`.

    The planet is that of the Kepler problem.

    The star sits at the origin, and its mass and the gravitational constant are parameters of the Hamiltonian.

    Args:
        label:
            The label of the planet.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        px:
            The initial first momentum per unit mass.

        py:
            The initial second momentum per unit mass.
    """

    _visual = ('bodies', {'positions': ('x', 'y'), 'trail': None, 'marks': _get_star})

    def __init__(
        self,
        label: str,
        *,
        x: float = 10.0,
        y: float = 0.0,
        px: float = 0.0,
        py: float = 10.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.px = px
        self.py = py


def _get_kepler_energy(body: SimpleNamespace, params: SimpleNamespace) -> Expression:
    """Return the energy `|p|^2 / 2 - G M / |q|` per unit mass of a planet.

    The planet moves relative to its star, and the parameters hold `G` and the mass `M` of the star.
    """
    return (body.px**2 + body.py**2) / 2 - params.G * params.mass / sqrt(body.x**2 + body.y**2)


def _get_planet_energy(s: SimpleNamespace) -> Expression:
    """Return the energy per unit mass of the planet of a system, from its state and the parameters of the gravity."""
    return _get_kepler_energy(s.planet, s.gravity)


class TwoBodyOrbitSystem(BaseSystem):
    """A light planet orbiting a heavy star under Newtonian gravity.

    The system is the Kepler problem of their separation.

    The planet moves in the coordinate `(x, y)` relative to the star with the canonical momenta `(px, py)` per unit
    mass, under the Hamiltonian `H = (px² + py²) / 2 - G M / sqrt(x² + y²)`, which is separable. The energy and the
    angular momentum `x py - y px` are conserved, and a bound orbit is an ellipse with the star at a focus. The system
    has the coordinates `planet.x` and `planet.y` and the momenta `planet.px` and `planet.py`.

    Args:
        eccentricity:
            The eccentricity of the orbit, between 0 for a circle and 1 for an escape.

        G:
            The gravitational constant.

        mass:
            The mass of the star.

        radius:
            The distance of the planet from the star at its closest approach.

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

    References:
        - Kepler 1609
        - Newton 1687
    """

    _topics = ('mechanics', 'ode', 'gravity', 'hamiltonian')

    def __init__(
        self,
        *,
        eccentricity: float = 0.0,
        G: float = 1.0,
        mass: float = 1000.0,
        radius: float = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('planet.energy', _get_planet_energy),),
        invariants: Mapping[str, float] | None = {'planet.energy': 1e-06},
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TWO_BODY_ORBIT_SOLVER,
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
        self.eccentricity = eccentricity
        self.G = G
        self.mass = mass
        self.radius = radius

    @staticmethod
    def _get_kepler_hamiltonian(s: SimpleNamespace) -> Expression:
        """Return the Hamiltonian of the Kepler problem of the target."""
        return _get_kepler_energy(s.target, s)

    def _build_system(self) -> System:
        """Return the system of a light planet orbiting a heavy star, integrated by the symplectic Yoshida method."""
        speed = float(np.sqrt(self.G * self.mass * (1 + self.eccentricity) / self.radius))
        return System(
            self.label,
            elements=[KeplerBodyElement('planet', x=self.radius, y=0.0, px=0.0, py=speed)],
            interactions=[
                HamiltonianInteraction(
                    'gravity',
                    target='planet',
                    coordinates=('x', 'y'),
                    momenta=('px', 'py'),
                    hamiltonian=self._get_kepler_hamiltonian,
                    params={'G': self.G, 'mass': self.mass},
                ),
            ],
        )


SYSTEM = 'two_body_orbit'

system = TwoBodyOrbitSystem(eccentricity=0.6, mass=1000.0, radius=10.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(497) * 0.05)

# %%
# Kepler's first and second laws
# ------------------------------
# The orbit should lie on the ellipse `r(θ) = p / (1 + e cos θ)` with `p = 10 (1 + e)`, and the areal velocity
# `|x p_y - y p_x| / 2`, half the angular momentum, should stay constant along the orbit.

x, y, px, py = (np.ravel(trajectory.get_values(f'planet.{name}')) for name in ('x', 'y', 'px', 'py'))
areal = np.abs(x * py - y * px) / 2
angles = np.linspace(0, 2 * np.pi, 400)
radius = 10 * 1.6 / (1 + 0.6 * np.cos(angles))
fig, (orbit, area) = plt.subplots(1, 2, figsize=(10, 4))
orbit.plot(radius * np.cos(angles), radius * np.sin(angles), color='black', linewidth=3, alpha=0.3, label='ellipse')
orbit.plot(x, y, label='simulated')
orbit.plot(0, 0, '*', color='orange', markersize=12, label='star')
orbit.set_aspect('equal')
orbit.set_xlabel('x')
orbit.set_ylabel('y')
orbit.set_title('First law: an ellipse with the star at a focus')
orbit.legend(loc='upper left')
area.plot(trajectory.times, areal)
area.set_ylim(0, 1.2 * areal.max())
area.set_xlabel('time')
area.set_ylabel('areal velocity')
area.set_title('Second law: equal areas in equal times')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Kepler orbit keeps its energy and angular momentum for
# ten periods with Kepler's period, and records its energy within its invariant tolerance.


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


def _upward_crossings(times, values):
    """Return the interpolated times where a series crosses zero upwards."""
    times = np.asarray(times)
    index = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
    fraction = -values[index] / (values[index + 1] - values[index])
    return times[index] + fraction * (times[index + 1] - times[index])


def _relative_spread(values):
    """Return the range of a conserved quantity relative to its size."""
    return float(np.ptp(values) / max(np.abs(values).max(), 1e-12))


check_system(TwoBodyOrbitSystem(eccentricity=0.6, mass=1000.0, radius=10.0))
eccentricity, G_, mass, radius = 0.5, 1.0, 1000.0, 10.0
axis = radius / (1 - eccentricity)
period = 2 * math.pi * math.sqrt(axis**3 / (G_ * mass))
kepler = TwoBodyOrbitSystem(eccentricity=eccentricity, G=G_, mass=mass, radius=radius)
run = _run(kepler, 10 * period, period / 100, solver=SymplecticSolver(order=4, dt=period / 4000))
x, y, px, py = _series(run, 'planet.x', 'planet.y', 'planet.px', 'planet.py')
energy = (px**2 + py**2) / 2 - G_ * mass / np.hypot(x, y)
assert _relative_spread(energy) < 1e-8
assert _relative_spread(x * py - y * px) < 1e-8
assert np.hypot(x[-1] - x[0], y[-1] - y[0]) / radius < 1e-6
crossings = _upward_crossings(run.times, y)
assert len(crossings) >= 9
assert math.isclose(np.diff(crossings).mean(), period, rel_tol=1e-6)
recorded = TwoBodyOrbitSystem().prepare().simulate(horizon=np.arange(601) * 0.01)
assert np.ptp(np.asarray(recorded.get_values('planet.energy'), dtype=float)) < 1e-6
