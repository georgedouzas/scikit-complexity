"""
# Sitnikov problem

A light body bobs up and down through the centre of two equal stars that orbit each other. With circular orbits its
motion is a regular oscillation, but when the stars move on ellipses the bobbing becomes irregular: regular islands
coexist with a chaotic sea.
"""

# %%
# The stars move on ellipses of eccentricity `e = 0.2`, and the body starts at rest at height 0.9, in the chaotic band.
# The default blueprint shows its height and velocity, whose oscillations change their amplitude irregularly.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, cos, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.analysis import section
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class SitnikovBodyElement(Element):
    """Light body at the height `z` on the axis of two equal primaries.

    The axis runs through the centre of mass of the primaries. The vertical velocity is `z'`.

    Args:
        label:
            The label of the body.

        z:
            The initial height.

        values:
            Further values by name, such as an initial velocity named with a prime, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        z: float = 0.5,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.z = z


class SitnikovGravityInteraction(Interaction):
    """Pull of two equal primaries on a light body on their axis, `z'' = -dV/dz`.

    The primaries of mass 1/2 sit at the distance `r(t) = (1 - e cos t) / 2` from the axis, with the eccentricity `e` of
    their orbits, so the body at the height `z` has the potential `V = -1 / sqrt(z² + r(t)²)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the body.

        e:
            The eccentricity of the primaries' orbits.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, e: Annotated[float, RealSet.closed_open(0, oo)] = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.e = e

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the height of the body.

        Args:
            context:
                The namespace of the body, the time `t`, and the eccentricity.
        """
        super()._prepare(context)
        body, t = context.target, context.t
        height = SR.symbol('_z')
        distance = (1 - context.e * cos(t)) / 2
        potential = -1 / sqrt(height**2 + distance**2)
        self.laws_ = [RateLaw(body.z.diff(t, 2), -potential.diff(height).subs({height: body.z}))]


class SitnikovSystem(BaseSystem):
    """A light body moving on the axis through the mass centre of two equal primaries.

    The axis is normal to their orbit.

    The primaries of mass 1/2 orbit their centre of mass with unit mean separation and period `2π`, at distance `r(t) =
    (1 - e cos t) / 2` from it to first order in the eccentricity `e`, and the light body follows `z'' = -z / (z² +
    r(t)²)^(3/2)`. For circular primaries the energy `z'²/2 - 1 / √(z² + 1/4)` is conserved and the motion is
    integrable, and eccentric primaries make bounded orbits chaotic. The system has the height `body.z` and the vertical
    velocity `body.z'`.

    Args:
        z:
            The initial height above the plane of the primaries.

        vz:
            The initial vertical velocity.

        e:
            The eccentricity of the primaries' orbits.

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
        - Dilão 2023
        - Sitnikov 1960
    """

    _topics = ('mechanics', 'ode', 'second order', 'gravity', 'chaos')

    def __init__(
        self,
        *,
        z: float = 0.5,
        vz: float = 0.0,
        e: float = 0.0,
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
        self.z = z
        self.vz = vz
        self.e = e

    def _build_system(self) -> System:
        """Return the system of a light body on the axis of two equal primaries."""
        return System(
            self.label,
            elements=[SitnikovBodyElement('body', z=self.z, values={"z'": self.vz})],
            interactions=[SitnikovGravityInteraction('gravity', target='body', e=self.e)],
        )


SYSTEM = 'sitnikov'

system = SitnikovSystem(z=0.9, vz=0.0, e=0.2)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.05, observers=[observer])

# %%
# Stroboscopic section
# --------------------
# Sampling the body once per period `2π` of the stars gives a map of the plane `(z, z')`. For `e = 0.2` orbits started
# close to the centre should trace closed invariant curves around the fixed point at the origin, and orbits started
# higher up should scatter over a chaotic band, some of them escaping.

fig, ax = plt.subplots(figsize=(6, 5))
for height in np.linspace(0.1, 1.5, 12):
    system = SitnikovSystem(z=height, vz=0.0, e=0.2)
    points = section(
        system.prepare().system_,
        kind='stroboscopic',
        kind_params={'period': 2 * np.pi, 'n_points': 300, 'n_transient': 0},
    )
    z, velocity = points.values['body.z'], points.values["body.z'"]
    near = np.abs(z) < 3
    ax.plot(z[near], velocity[near], '.', markersize=1.5)
ax.set_xlabel('z')
ax.set_ylabel("z'")
ax.set_title('Stroboscopic section of the Sitnikov problem, e = 0.2')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the body conserves its energy above circular primaries and
# oscillates symmetrically.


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


check_system(SitnikovSystem(z=0.9, vz=0.0, e=0.2))
z, speed = _series(_run(SitnikovSystem(z=0.5), 30.0, 0.05), 'body.z', "body.z'")
energy = speed**2 / 2 - 1 / np.sqrt(z**2 + 0.25)
assert np.abs(energy - energy[0]).max() < 1e-6
assert math.isclose(z.min(), -0.5, abs_tol=1e-4)
