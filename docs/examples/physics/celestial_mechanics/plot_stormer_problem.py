"""
# Störmer charge in a dipole field

A charged particle near a magnetized planet spirals along the field lines, bounces between mirror points in the north
and the south, and drifts slowly around the planet. Such trapped orbits form the radiation belts.
"""

# %%
# The particle starts one planet radius from the centre in the equatorial plane, moving slowly along and across the
# field. The default blueprint draws its whole path in three dimensions around the planet, marked at the origin.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, sqrt

from shared.checks import check_system
from shared.physics.mechanics import LagrangianInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class DipoleChargeElement(Element):
    """Charge in the magnetic dipole field of a planet.

    The charge is at the position `(x, y, z)`, and its velocities are `x'`, `y'`, and `z'`.

    Args:
        label:
            The label of the charge.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate, along the dipole.

        values:
            Further values by name, such as initial velocities named with a prime, or `None`.
    """

    _visual = ('bodies', {'positions': ('x', 'y', 'z'), 'trail': None, 'marks': [(0.0, 0.0, 0.0)]})

    def __init__(
        self,
        label: str,
        *,
        x: float = 1.0,
        y: float = 0.0,
        z: float = 0.0,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.x = x
        self.y = y
        self.z = z


class DipoleLorentzInteraction(LagrangianInteraction):
    """Motion of a charge in the magnetic dipole field of a planet.

    The motion is the Euler-Lagrange equations of `|x'|² / 2 + alpha (x y' - y x') / r³`, the kinetic energy and the
    coupling of the velocity to the vector potential of a dipole along the `z` axis, with the product `alpha` of the
    charge and the dipole moment, divided by the mass. It is a proton trapped in the radiation belts, a cosmic ray
    deflected by the Earth, or an electron in a magnetic bottle.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the charge.

        alpha:
            The product of the charge and the dipole moment, divided by the mass.
    """

    def __init__(self, label: str, *, target: Role, alpha: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha

    def _get_coordinates(self, context: SimpleNamespace) -> list[Expression]:
        """Return the coordinates of the charge."""
        return [context.target.x, context.target.y, context.target.z]

    def _get_lagrangian(
        self,
        context: SimpleNamespace,
        positions: list[Expression],
        velocities: list[Expression],
    ) -> Expression:
        """Return the Lagrangian `|x'|² / 2 + alpha (x y' - y x') / r³` of the charge.

        Args:
            context:
                The namespace of the charge, the time `t`, and `alpha`.

            positions:
                The symbols of the coordinates.

            velocities:
                The symbols of the velocities.

        Returns:
            lagrangian:
                The Lagrangian.
        """
        x, y, z = positions
        radius = sqrt(x**2 + y**2 + z**2)
        kinetic = sum(item**2 for item in velocities) / 2
        return kinetic + context.alpha * (x * velocities[1] - y * velocities[0]) / radius**3


class StormerProblemSystem(BaseSystem):
    """A charged particle moving in the magnetic dipole field of a planet.

    This is the Störmer problem.

    The charge follows the Euler-Lagrange equations of `|x'|² / 2 + alpha (x y' - y x') / r³`, the kinetic energy and
    the coupling of the velocity to the vector potential of the dipole, whose Lorentz force gives `x'' = 3 alpha z (y' z
    - z' y) / r⁵ - alpha y' / r³`, `y'' = -3 alpha z (x' z - z' x) / r⁵ + alpha x' / r³`, and `z'' = 3 alpha z (x' y -
    y' x) / r⁵`, with `alpha = q M / m` for a dipole of moment `M` along the `z` axis. The magnetic force does no work,
    so the speed is conserved, and the symmetry about the axis conserves `x y' - y x' + alpha (x² + y²) / r³`. Bounded
    orbits near the planet trace the radiation belts, and many of them are chaotic. The system has the coordinates
    `charge.x`, `charge.y`, and `charge.z`, and the velocities `charge.x'`, `charge.y'`, and `charge.z'`.

    Args:
        x:
            The initial first coordinate, in units of the planet's radius.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate, along the dipole.

        vx:
            The initial first velocity.

        vy:
            The initial second velocity.

        vz:
            The initial third velocity.

        alpha:
            The product of the charge and the dipole moment, divided by the mass.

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
        - Störmer 1955
        - Dilão 2023
    """

    _topics = ('mechanics', 'ode', 'second order', 'magnetism', 'chaos', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 0.0,
        z: float = 0.0,
        vx: float = 0.0,
        vy: float = 0.1,
        vz: float = 0.1,
        alpha: float = 1.0,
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
        self.x = x
        self.y = y
        self.z = z
        self.vx = vx
        self.vy = vy
        self.vz = vz
        self.alpha = alpha

    def _build_system(self) -> System:
        """Return the system of a charged particle moving in the magnetic dipole field of a planet."""
        charge = DipoleChargeElement(
            'charge',
            x=self.x,
            y=self.y,
            z=self.z,
            values={"x'": self.vx, "y'": self.vy, "z'": self.vz},
        )
        return System(
            self.label,
            elements=[charge],
            interactions=[DipoleLorentzInteraction('lorentz', target='charge', alpha=self.alpha)],
        )


SYSTEM = 'stormer_problem'

system = StormerProblemSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=20)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(5001) * 0.02)

# %%
# Conserved quantities
# --------------------
# The magnetic force is perpendicular to the velocity, so the speed should stay at its initial value, and the symmetry
# about the dipole axis should conserve `x y' - y x' + alpha (x² + y²) / r³`. Both curves should stay flat to the
# tolerance of the integrator.

x, y, z = (np.ravel(trajectory.get_values(f'charge.{name}')) for name in 'xyz')
vx, vy, vz = (np.ravel(trajectory.get_values(f"charge.{name}'")) for name in 'xyz')
speed = np.sqrt(vx**2 + vy**2 + vz**2)
momentum = x * vy - y * vx + (x**2 + y**2) / (x**2 + y**2 + z**2) ** 1.5
fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
top.plot(trajectory.times, speed / speed[0] - 1)
top.set_ylabel('relative change of speed')
top.set_title('The magnetic force does no work')
bottom.plot(trajectory.times, momentum - momentum[0])
bottom.set_xlabel('time')
bottom.set_ylabel('change of the axial invariant')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the charge keeps its speed and its canonical angular
# momentum about the axis while it stays trapped.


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


check_system(StormerProblemSystem())
run = _run(StormerProblemSystem(), 20.0, 0.02)
x, y, z, vx, vy, vz = _series(run, *(f'charge.{name}' for name in ('x', 'y', 'z', "x'", "y'", "z'")))
radius = np.sqrt(x**2 + y**2 + z**2)
assert np.ptp(vx**2 + vy**2 + vz**2) < 1e-8
assert np.ptp(x * vy - y * vx + (x**2 + y**2) / radius**3) < 1e-8
assert radius.max() < 2
