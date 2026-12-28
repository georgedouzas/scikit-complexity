"""
# Mass-spring oscillator with static and Coulomb friction

A mass on a spring slides on a rough floor. Dry friction takes the same amount of energy every swing, so the swings
shrink linearly rather than exponentially, and the mass sticks after finitely many swings anywhere inside a band of
equilibria.
"""

# %%
# The spring has unit stiffness, the kinetic friction is `mu_k = 0.05` and the static friction `mu_s = 0.06`, and the
# mass starts at rest at `x = 1.03`. The default blueprint shows the position and the velocity.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import both, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

FRICTION_OSCILLATOR_SOLVER = RungeKuttaSolver(dt=0.005)


class StickSlipInteraction(Interaction):
    """A linear spring with static, Coulomb, and viscous friction on a mass.

    The mass follows `m x'' + c x' + k x + f = 0`, with the sliding friction `f = mu_k m g sign(x')`. While
    `|x'| <= v_stick` and `|k x| <= mu_s m g`, the static friction holds the mass at rest. The position `x` and the
    velocity `v` of the target are both states, since the position stops while the static friction holds it.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the mass.

        m:
            The mass.

        k:
            The stiffness of the spring.

        c:
            The viscous friction coefficient.

        mu_s:
            The static friction coefficient.

        mu_k:
            The kinetic friction coefficient.

        g:
            The gravitational acceleration.

        v_stick:
            The speed below which the mass counts as at rest.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        m: Annotated[float, RealSet.open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        mu_s: Annotated[float, RealSet.closed_open(0, oo)] = 0.06,
        mu_k: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        g: Annotated[float, RealSet.open(0, oo)] = 1.0,
        v_stick: Annotated[float, RealSet.open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.k = k
        self.c = c
        self.mu_s = mu_s
        self.mu_k = mu_k
        self.g = g
        self.v_stick = v_stick

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the position and the velocity, both zero while the static friction holds the mass.

        Args:
            context:
                The namespace of the mass, the time `t`, and the constants.
        """
        super()._prepare(context)
        t, x, v, m = (
            context.get_value('time'),
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.v'),
            context.get_value('m'),
        )
        force = -context.get_value('k') * x - context.get_value('c') * v
        moving = abs(v) > context.get_value('v_stick')
        direction = where(moving, where(v > 0, 1, -1), where(force > 0, 1, -1))
        stuck = both(
            abs(v) <= context.get_value('v_stick'),
            abs(context.get_value('k') * x) <= context.get_value('mu_s') * m * context.get_value('g'),
        )
        acceleration = where(stuck, 0, (force - context.get_value('mu_k') * m * context.get_value('g') * direction) / m)
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=where(moving, v, 0)),
            DynamicLaw(target=v.diff(t), rate=acceleration),
        ]


class FrictionOscillatorSystem(BaseSystem):
    """A mass on a linear spring with static, Coulomb, and viscous friction.

    The mass follows `m x'' + c x' + k x + f = 0`.

    While the mass slides, the friction `f = mu_k m g sign(x')` opposes its motion, so in each half of the phase plane
    the motion is linear, around the shifted centres `x = ∓ mu_k m g / k`. At rest the static friction holds the mass
    while `|k x| <= mu_s m g`, so the system has a whole segment of equilibria rather than isolated ones. Without
    viscous friction, every half swing ends `2 mu_k m g / k` closer to the origin, and the mass sticks at the first
    turning point inside the segment, after finitely many swings. The friction is discontinuous, so the mass counts as
    at rest below the speed `v_stick`. The system has the position `mass.x` and the velocity `mass.v`.

    Args:
        x:
            The initial position.

        v:
            The initial velocity.

        m:
            The mass.

        k:
            The stiffness of the spring.

        c:
            The viscous friction coefficient.

        mu_s:
            The static friction coefficient.

        mu_k:
            The kinetic friction coefficient.

        g:
            The gravitational acceleration.

        v_stick:
            The speed below which the mass counts as at rest.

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
        - Khalil 2002
        - Trzaska 2023
    """

    _topics = ('mechanics', 'ode', 'friction', 'stick-slip', 'piecewise linear')

    def __init__(
        self,
        *,
        x: float = 1.03,
        v: float = 0.0,
        m: float = 1.0,
        k: float = 1.0,
        c: float = 0.0,
        mu_s: float = 0.06,
        mu_k: float = 0.05,
        g: float = 1.0,
        v_stick: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FRICTION_OSCILLATOR_SOLVER,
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
        self.v = v
        self.m = m
        self.k = k
        self.c = c
        self.mu_s = mu_s
        self.mu_k = mu_k
        self.g = g
        self.v_stick = v_stick

    def _build_system(self) -> System:
        """Return the system of a mass on a spring that sticks and slips under friction."""
        friction = StickSlipInteraction(
            'friction',
            target='mass',
            m=self.m,
            k=self.k,
            c=self.c,
            mu_s=self.mu_s,
            mu_k=self.mu_k,
            g=self.g,
            v_stick=self.v_stick,
        )
        return System(
            self.label,
            components=[Element('mass', values={'x': self.x, 'v': self.v}), friction],
        )


SYSTEM = 'friction_oscillator'

system = FrictionOscillatorSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=20)
trajectory = system.prepare().simulate(horizon=np.arange(4001) * 0.01, observers=[observer])

# %%
# Dry and viscous friction
# ------------------------
# In the phase plane, dry friction should give half ellipses around the shifted centres `x = ∓ mu_k`, every one
# `2 mu_k` smaller than the one before, ending on the segment of equilibria `|x| <= mu_s`, shaded. Viscous friction
# alone should give the familiar spiral that shrinks exponentially and only reaches the origin.

fig, ax = plt.subplots(figsize=(6, 5))
for label, settings in [('dry', {}), ('viscous', {'mu_s': 0.0, 'mu_k': 0.0, 'c': 0.05})]:
    run = FrictionOscillatorSystem(**settings).prepare().simulate(horizon=np.arange(4001) * 0.01)
    ax.plot(np.ravel(run.get_values('mass.x')), np.ravel(run.get_values('mass.v')), label=label)
ax.axvspan(-0.06, 0.06, color='grey', alpha=0.3, label='equilibria')
ax.set_xlabel('x')
ax.set_ylabel('v')
ax.set_title('Stick-slip under dry friction')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, every half swing ends a fixed amplitude closer until the
# mass sticks, and a mass released inside the static band never moves.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(FrictionOscillatorSystem())
swings = FrictionOscillatorSystem().prepare().simulate(horizon=np.arange(4001) * 0.01)
x, v = np.ravel(swings.get_values('mass.x')), np.ravel(swings.get_values('mass.v'))
turns = x[np.flatnonzero(np.sign(v[1:]) != np.sign(v[:-1]))]
np.testing.assert_allclose(turns[:10], [(-1) ** n * (1.03 - 0.1 * n) for n in range(10)], atol=1e-3)
assert abs(x[-1] - 0.03) <= 1e-3
assert np.ptp(x[-100:]) == 0
inside = FrictionOscillatorSystem(x=0.055).prepare().simulate(horizon=_horizon(5, 0.1))
assert np.ptp(np.ravel(inside.get_values('mass.x'))) == 0
