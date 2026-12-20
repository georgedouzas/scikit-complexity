"""
# Relativistic orbit equation

The first relativistic correction to Newton's gravity adds `epsilon u²` to the equation of the inverse radius of a
planet. The ellipse no longer closes: its perihelion advances a little every revolution, and the orbit becomes a
rosette.
"""

# %%
# The correction `epsilon = 0.05` is exaggerated so that the advance is visible after a few turns. The simulation time
# is the polar angle of the planet, and the default blueprint shows the inverse radius `u` along it.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class EinsteinOrbitInteraction(Interaction):
    """Einstein's orbit equation `u'' = alpha + epsilon u² - u` of the inverse radius of a planet.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the planet, whose value `u` is the inverse radius.

        alpha:
            The Newtonian inverse semi-latus rectum.

        epsilon:
            The strength of the relativistic correction.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.open(0, oo)] = 1.0,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the second derivative of the inverse radius along the angle.

        Args:
            context:
                The namespace of the planet, the time `t`, and the parameters.
        """
        super()._prepare(context)
        u = context.target.u
        self.laws_ = [RateLaw(u.diff(context.t, 2), context.alpha + context.epsilon * u**2 - u)]


class RelativisticOrbitSystem(BaseSystem):
    """Einstein's orbit equation `u'' + u = alpha + epsilon u²` of a planet.

    The perihelion of the planet precesses.

    The inverse radius `u = 1 / r` of the planet is a function of its polar angle, which the simulation time stands for,
    so the orbit in the plane is `(cos t / u, sin t / u)`. For `epsilon = 0` the orbit is a closed Newtonian ellipse of
    eccentricity `|u(0) / alpha - 1|` for `u'(0) = 0`. The term `epsilon u²` is the first relativistic correction, and
    with it the orbit is a rosette whose perihelion advances by about `2π epsilon alpha` every revolution. The equation
    has two fixed points, the roots `(1 ∓ sqrt(1 - 4 alpha epsilon)) / (2 epsilon)` of `epsilon u² - u + alpha`. The
    smaller one, close to `alpha`, is a centre, the stable circular orbit, and the larger one is a saddle, the unstable
    circular orbit close to the black hole, beyond which a planet falls in. The system has the inverse radius `planet.u`
    along the angle and its derivative `planet.u'`.

    Args:
        u:
            The initial inverse radius.

        du:
            The initial derivative of the inverse radius along the angle.

        alpha:
            The Newtonian inverse semi-latus rectum.

        epsilon:
            The strength of the relativistic correction.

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
        - Einstein 1915
        - Dilão 2023
    """

    _topics = ('mechanics', 'ode', 'second order', 'gravity', 'general relativity', 'precession')

    def __init__(
        self,
        *,
        u: float = 1.5,
        du: float = 0.0,
        alpha: float = 1.0,
        epsilon: float = 0.05,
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
        self.u = u
        self.du = du
        self.alpha = alpha
        self.epsilon = epsilon

    def _build_system(self) -> System:
        """Return the system of the inverse radius of a planet along its polar angle."""
        planet = Element('planet', values={'u': self.u, "u'": self.du})
        orbit = EinsteinOrbitInteraction('orbit', target='planet', alpha=self.alpha, epsilon=self.epsilon)
        return System(self.label, elements=[planet], interactions=[orbit])


SYSTEM = 'relativistic_orbit'

system = RelativisticOrbitSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(241) * 0.25, observers=[observer])

# %%
# Precessing orbit
# ----------------
# The orbit in the plane is `(cos θ / u, sin θ / u)`. Without the correction it should be a closed ellipse, and with
# it a rosette whose perihelion turns by about `2π epsilon alpha` per revolution.

fig, ax = plt.subplots(figsize=(6, 6))
for epsilon in [0.0, 0.05]:
    run = RelativisticOrbitSystem(epsilon=epsilon).prepare().simulate(horizon=np.arange(3001) * 0.02)
    angle = np.asarray(run.times)
    radius = 1 / np.ravel(run.get_values('planet.u'))
    ax.plot(radius * np.cos(angle), radius * np.sin(angle), label=f'epsilon = {epsilon}')
ax.plot(0, 0, '*', color='orange', markersize=12)
ax.set_aspect('equal')
ax.set_title('Perihelion precession')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the smaller root is a circular orbit and orbits near it advance
# by `2 pi / sqrt(1 - 2 epsilon u)`, and a planet inside the unstable root falls in.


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


check_system(RelativisticOrbitSystem())
alpha, epsilon = 1.0, 0.05
root = (1 - math.sqrt(1 - 4 * alpha * epsilon)) / (2 * epsilon)
circle = _series(_run(RelativisticOrbitSystem(u=root, alpha=alpha, epsilon=epsilon), 20.0, 0.05), 'planet.u')[0]
assert np.ptp(circle) < 1e-9
near = _run(RelativisticOrbitSystem(u=root + 1e-3, alpha=alpha, epsilon=epsilon), 60.0, 0.01)
crossings = _upward_crossings(near.times, _series(near, 'planet.u')[0] - root)
assert math.isclose(np.diff(crossings).mean(), 2 * math.pi / math.sqrt(1 - 2 * epsilon * root), rel_tol=1e-4)
unstable = (1 + math.sqrt(1 - 4 * alpha * epsilon)) / (2 * epsilon)
fall = _run(RelativisticOrbitSystem(u=unstable * 1.1, alpha=alpha, epsilon=epsilon), 3.0, 0.01)
assert _series(fall, 'planet.u')[0][-1] > 2 * unstable
