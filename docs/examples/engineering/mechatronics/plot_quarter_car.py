"""
# Quarter car

A body rests on a spring and a damper above a wheel, and a tire spring joins the wheel to the road. When the road steps
up, the wheel responds first and fast, the body follows slowly, and both settle at the height of the step.
"""

# %%
# The road rises by 5 cm at half a second. The default blueprint shows both displacements and the energy of the springs.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.engineering.mechanics import SpringDamperInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.components.laws.utils import step
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import LabelError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

POSITIVE = RealSet.open(0, oo)


class TireInteraction(Interaction):
    """Tire spring between a wheel and a road that steps up to `height` at the time `at`.

    The tire pushes the wheel with the force `kt (road - y)`, which accelerates the wheel divided by its mass, a
    parameter of the suspension of the car, which holds the masses of both coordinates.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element that holds the wheel.

        state:
            The name of the displacement of the wheel.

        mass:
            The parameter of another interaction that holds the mass of the wheel, as `'<interaction>.<name>'`,
            such as `'suspension.m2'`.

        kt:
            The stiffness of the tire.

        height:
            The height of the road step.

        at:
            The time of the road step.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'y2',
        mass: str = 'suspension.m2',
        kt: Annotated[float, POSITIVE] = 160000.0,
        height: float = 0.05,
        at: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.mass = mass
        self.kt = kt
        self.height = height
        self.at = at

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the wheel by the tire.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        wheel, t = getattr(context.target, self.state), context.t
        force = context.kt * (step(t, context.at, context.height) - wheel)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=wheel.diff(t, 2), rate=force / self._read_parameter(context, self.mass)),
        ]


def _get_spring_energy(s: SimpleNamespace) -> Expression:
    """Return the energy of the suspension spring and of the tire on the road step."""
    road = step(s.t, s.tire.at, s.tire.height)
    energy: Expression = s.suspension.k * (s.car.y1 - s.car.y2) ** 2 / 2 + s.tire.kt * (s.car.y2 - road) ** 2 / 2
    return energy


class QuarterCarSystem(BaseSystem):
    """A quarter-car suspension driving over a road step.

    A body of mass `m1` rests on a spring and a damper above a wheel of mass `m2`, and a tire spring joins the wheel to
    the road, which steps to `height` at time `at`. Both displacements settle at the height of the step. The system has
    the displacements `car.y1` of the body and `car.y2` of the wheel.

    Args:
        height:
            The height of the road step.

        at:
            The time of the road step.

        m1:
            The mass of the body.

        m2:
            The mass of the wheel.

        k:
            The stiffness of the suspension.

        b:
            The damping of the suspension.

        kt:
            The stiffness of the tire.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Fritzson 2015
    """

    _topics = ('mechatronics', 'suspension', 'mass spring damper', 'ode', 'second order')
    _observables = (Observable('energy', _get_spring_energy),)

    def __init__(
        self,
        *,
        height: float = 0.05,
        at: float = 0.5,
        m1: float = 250.0,
        m2: float = 30.0,
        k: float = 16000.0,
        b: float = 1000.0,
        kt: float = 160000.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.height = height
        self.at = at
        self.m1 = m1
        self.m2 = m2
        self.k = k
        self.b = b
        self.kt = kt

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        car = Element('car', values={'y1': 0.0, 'y2': 0.0})
        suspension = SpringDamperInteraction(
            'suspension',
            target='car',
            states=('y1', 'y2'),
            m1=self.m1,
            m2=self.m2,
            k=self.k,
            b=self.b,
        )
        tire = TireInteraction('tire', target='car', kt=self.kt, height=self.height, at=self.at)
        return System(self.label, elements=[car], interactions=[tire, suspension])


SYSTEM = 'quarter_car'

system = QuarterCarSystem(height=0.05)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(601) * 0.005)

# %%
# The step response
# -----------------
# The wheel reaches the height of the road first on the stiff tire. The body rises later and overshoots by more than
# half the step, and both oscillate until the damper has taken out the energy.

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(trajectory.times, trajectory.get_values('car.y1'), label='body')
ax.plot(trajectory.times, trajectory.get_values('car.y2'), label='wheel')
ax.axhline(0.05, color='black', linestyle='--', label='road')
ax.set_xlabel('time')
ax.set_ylabel('displacement')
ax.set_title('A road step through the suspension')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the body and the wheel settle at the step while the energy of
# the springs decays, and the forces check the parameter that names their mass.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(QuarterCarSystem(height=0.05))

checked = QuarterCarSystem(height=0.05).prepare().simulate(horizon=_horizon(10, 0.01))
assert np.isclose(checked.get_values('car.y1')[-1], 0.05, rtol=0, atol=1e-4)
assert np.isclose(checked.get_values('car.y2')[-1], 0.05, rtol=0, atol=1e-4)
settled = checked.times > 0.5
suspension = 16000.0 * (checked.get_values('car.y1') - checked.get_values('car.y2')).ravel() ** 2 / 2
tire = 160000.0 * (checked.get_values('car.y2').ravel() - 0.05) ** 2 / 2
energy = (suspension + tire)[settled]
assert energy[-1] < 1e-3 * energy[:100].max()
assert np.mean(energy[-100:]) < np.mean(energy[:100])

built = QuarterCarSystem().prepare().system_
light = built.prepare().simulate(horizon=_horizon(0.52, 0.02)).get_values('car.y2')[-1]
heavy = built.set_params(suspension__m2=10 * built.get_params()['suspension__m2'])
assert heavy.prepare().simulate(horizon=_horizon(0.52, 0.02)).get_values('car.y2')[-1] < light

energy = QuarterCarSystem().prepare().simulate(horizon=_horizon(5, 0.05)).get_values('energy').ravel()
assert energy[0] == 0.0
assert energy[-1] < 1e-3 * energy.max()

for mass, message in [
    ('suspension.m9', "no parameter 'm9'"),
    ('suspensions.m2', 's.suspensions'),
    ('m2', "'<interaction>.<name>'"),
]:
    built = QuarterCarSystem().prepare().system_
    with expect_error(LabelError, message):
        built.set_params(tire__mass=mass).prepare()
