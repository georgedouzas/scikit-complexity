"""
# Restricted three-body problem

A spacecraft moving in the field of the Earth and the Moon, seen in the frame that turns with them, loops around the
Earth on a precessing rosette. It can never enter the region forbidden by its Jacobi constant, the one conserved
quantity of the rotating frame, although at this energy a narrow neck towards the Moon is open.
"""

# %%
# The mass ratio is that of the Earth and the Moon, `μ = 0.01215`, with the Earth at `x = -μ` and the Moon at
# `x = 1 - μ`. The spacecraft moves under the Hamiltonian of the rotating frame, whose momenta are `p_x = x' - y` and
# `p_y = y' + x`. The default blueprint draws the two primaries and the whole path of the spacecraft in the plane.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver, ScipyODESolver, SymplecticSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import SolverError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

RESTRICTED_THREE_BODY_SOLVER = RungeKuttaSolver()


def _get_primaries(mu: float, **_: float) -> list[list[float]]:
    """Return the positions of the two primaries in the rotating frame."""
    return [[-mu, 0.0], [1 - mu, 0.0]]


class RotatingFrameBodyElement(Element):
    """Light body at `(x, y)` with canonical momenta `(px, py)` in a rotating frame.

    The frame rotates with two primaries.

    The momenta are `px = x' - y` and `py = y' + x` for the unit angular velocity of the frame. The primaries of masses
    `1 - mu` and `mu` sit at `(-mu, 0)` and `(1 - mu, 0)`, where `mu` is a parameter of
    `RotatingFrameMotionInteraction`.

    Args:
        label:
            The label of the body.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        px:
            The initial first momentum.

        py:
            The initial second momentum.
    """

    _visual = ('bodies', {'positions': ('x', 'y'), 'trail': None, 'marks': _get_primaries})

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.5,
        y: float = 0.0,
        px: float = 0.0,
        py: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.px = px
        self.py = py


def _get_rotating_frame_energy(body: SimpleNamespace, motion: SimpleNamespace) -> Expression:
    """Return the Hamiltonian of a light body in the frame rotating with two primaries.

    The frame rotates at unit angular velocity, and `motion` holds the mass fraction `mu` of the lighter primary.
    """
    mu = motion.mu
    first = sqrt((body.x + mu) ** 2 + body.y**2)
    second = sqrt((body.x - 1 + mu) ** 2 + body.y**2)
    kinetic = (body.px**2 + body.py**2) / 2 + body.y * body.px - body.x * body.py
    return kinetic - (1 - mu) / first - mu / second


def _get_body_energy(s: SimpleNamespace) -> Expression:
    """Return the energy of the light body of a system, from its state and the mass fraction of its motion."""
    return _get_rotating_frame_energy(s.body, s.motion)


class RotatingFrameMotionInteraction(Interaction):
    """Motion of a light body in the frame that rotates with two primaries.

    The coordinates `(x, y)` and the momenta `(px, py)` of the target follow Hamilton's equations `q' = dH/dp` and
    `p' = -dH/dq` of `H = (px² + py²) / 2 + y px - x py - (1 - mu) / r1 - mu / r2`, with the distances `r1` and `r2` to
    the primaries at `(-mu, 0)` and `(1 - mu, 0)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the light body.

        mu:
            The mass of the lighter primary, as a fraction of the total.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, mu: Annotated[float, RealSet.open(0, oo)] = 0.01215) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the coordinates and the momenta of the light body.

        Args:
            context:
                The namespace of the light body and the time `t`.
        """
        super()._prepare(context)
        body = context.target
        t = context.t
        names = ('x', 'y', 'px', 'py')
        values = [getattr(body, name) for name in names]
        symbols = [SR.symbol(f'_{name}') for name in names]
        x, y, px, py = symbols
        hamiltonian = _get_rotating_frame_energy(SimpleNamespace(x=x, y=y, px=px, py=py), context)
        back = dict(zip(symbols, values, strict=True))
        rates = [hamiltonian.diff(px), hamiltonian.diff(py), -hamiltonian.diff(x), -hamiltonian.diff(y)]
        self.laws_ = [
            DynamicLaw(target=value.diff(t), rate=rate.subs(back)) for value, rate in zip(values, rates, strict=True)
        ]


class RestrictedThreeBodySystem(BaseSystem):
    """A light body moving in the plane of two primaries on circular orbits.

    The body moves in the frame that rotates with the primaries.

    The primaries of masses `1 - μ` and `μ` sit at `(-μ, 0)` and `(1 - μ, 0)`, and the light body moves under the
    Hamiltonian `H = (px² + py²) / 2 + y px - x py - (1 - μ) / r1 - μ / r2` of the rotating frame, with the momenta
    `px = x' - y` and `py = y' + x`. Its terms `y px - x py` couple the coordinates and the momenta, so the Hamiltonian
    is not separable. It equals minus half the Jacobi constant `x² + y² + 2 (1 - μ) / r1 + 2 μ / r2 - x'² - y'²`, which
    is conserved. The default `μ` is that of the Earth and the Moon.

    The default start has the Jacobi constant 2.835, below that of the neck towards the Moon, and its orbit is chaotic:
    it passes near the Moon after 3.5 time units and wanders between the two primaries, with a Lyapunov exponent near
    0.2. Starts of a larger constant are confined around the Earth, such as `vy = 0.8` with the constant 3.52, which
    traces a regular precessing rosette. The system has the coordinates `body.x` and `body.y` and the momenta `body.px`
    and `body.py`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        vx:
            The initial first velocity.

        vy:
            The initial second velocity.

        mu:
            The mass of the lighter primary, as a fraction of the total.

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
        - Szebehely 1967
    """

    _topics = ('mechanics', 'ode', 'gravity', 'chaos', 'rotating frame', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 0.5,
        y: float = 0.0,
        vx: float = 0.0,
        vy: float = 1.15,
        mu: float = 0.01215,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('body.energy', _get_body_energy),),
        invariants: Mapping[str, float] | None = {'body.energy': 1e-06},
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = RESTRICTED_THREE_BODY_SOLVER,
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
        self.vx = vx
        self.vy = vy
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of a light body in the frame that rotates with two primaries."""
        body = RotatingFrameBodyElement(
            'body',
            x=self.x,
            y=self.y,
            px=self.vx - self.y,
            py=self.vy + self.x,
        )
        motion = RotatingFrameMotionInteraction('motion', target='body', mu=self.mu)
        return System(self.label, elements=[body], interactions=[motion])


SYSTEM = 'restricted_three_body'
MU = 0.01215


system = RestrictedThreeBodySystem(x=0.5, y=0.0, vx=0.0, vy=1.0, mu=MU)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(2001) * 0.02)

# %%
# Jacobi constant and the forbidden region
# ----------------------------------------
# The Jacobi constant `C = x^2 + y^2 + 2 (1 - μ) / r1 + 2 μ / r2 - v^2` should stay constant along the path, up to the
# error of the solver, and the path should never enter the shaded region where `x^2 + y^2 + 2 (1 - μ) / r1 + 2 μ / r2`
# is below `C`, which would need a negative kinetic energy.


def effective(x, y):
    """Return twice the effective potential of the rotating frame, with the sign that makes it positive."""
    return x**2 + y**2 + 2 * (1 - MU) / np.hypot(x + MU, y) + 2 * MU / np.hypot(x - 1 + MU, y)


x, y = np.ravel(trajectory.get_values('body.x')), np.ravel(trajectory.get_values('body.y'))
px, py = np.ravel(trajectory.get_values('body.px')), np.ravel(trajectory.get_values('body.py'))
vx, vy = px + y, py - x
jacobi = effective(x, y) - vx**2 - vy**2
grid_x, grid_y = np.meshgrid(np.linspace(-1.6, 1.6, 400), np.linspace(-1.6, 1.6, 400))
fig, (plane, drift) = plt.subplots(1, 2, figsize=(10, 4.5))
plane.contourf(grid_x, grid_y, effective(grid_x, grid_y), levels=[0, jacobi[0]], colors=['lightgrey'])
plane.plot(x, y, linewidth=0.8)
plane.plot([-MU, 1 - MU], [0, 0], 'o', color='black')
plane.set_aspect('equal')
plane.set_xlabel('x')
plane.set_ylabel('y')
plane.set_title('Path outside the forbidden region, shaded')
drift.plot(trajectory.times, (jacobi - jacobi[0]) / abs(jacobi[0]))
drift.set_xlabel('time')
drift.set_ylabel('relative change of C')
drift.set_title('The Jacobi constant is conserved')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the light body keeps its Jacobi constant, the Coriolis terms
# rule out the split of the Yoshida solver, and the default body visits the Moon and separates from a neighbour started
# 1e-8 away.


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


check_system(RestrictedThreeBodySystem(x=0.5, y=0.0, vx=0.0, vy=1.0, mu=MU))
first = _run(RestrictedThreeBodySystem(mu=MU), 20.0, 0.02)
x, y, px, py = _series(first, 'body.x', 'body.y', 'body.px', 'body.py')
vx, vy = px + y, py - x
jacobi = x**2 + y**2 + 2 * (1 - MU) / np.hypot(x + MU, y) + 2 * MU / np.hypot(x - 1 + MU, y) - vx**2 - vy**2
assert np.ptp(jacobi) < 1e-8
recorded = RestrictedThreeBodySystem().prepare().simulate(horizon=np.arange(1001) * 0.02)
assert np.ptp(np.asarray(recorded.get_values('body.energy'), dtype=float)) < 1e-6
with expect_error(SolverError, r'rate of body\.p[xy] reads .*body\.p[xy].*RungeKuttaSolver'):
    RestrictedThreeBodySystem(solver=SymplecticSolver(order=4)).prepare().simulate(horizon=0.1)
second = _run(RestrictedThreeBodySystem(x=0.5 + 1e-8), 20.0, 0.02)
other_x, other_y = _series(second, 'body.x', 'body.y')
assert np.hypot(x - 1 + MU, y).min() < 0.2
assert np.hypot(x - other_x, y - other_y)[-1] > 1e-6
