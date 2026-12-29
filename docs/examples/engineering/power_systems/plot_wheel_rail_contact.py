"""
# Wheel-rail contact

Each bogie that passes presses the rail down twice, once per wheel. The rail dips under each wheel, rings briefly on
its pad, and comes back to rest before the next bogie arrives, so the deflection repeats with every bogie.
"""

# %%
# The example builds `WheelRailContactSystem` with wheel loads of 1000 N, one bogie every 10 time units with its
# wheels 3 apart, and a linear ballast, and runs for 60 time units. The default blueprint shows the deflections of the
# rail and the sleeper with their rates.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.engineering.mechanics import SpringDamperInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import pulse_train
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import LabelError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class WheelLoadInteraction(Interaction):
    """Load of the two wheels of passing bogies on a rail.

    Every bogie presses the rail with two rectangular pulses of force `F` and duration `width`, `spacing` apart, once
    per period `T`, and the load accelerates the rail divided by its mass, a constant of the pad between the rail and
    its sleeper, which holds the masses of both.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the rail.

        state:
            The name of the deflection of the rail.

        mass:
            The constant of another interaction that holds the mass of the rail, as `'<interaction>.<name>'`,
            such as `'pad.m1'`.

        F:
            The force of a wheel.

        T:
            The period of the passing bogies.

        width:
            The duration of the load of one wheel.

        spacing:
            The time between the two wheels of a bogie.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'z',
        mass: str = 'pad.m1',
        F: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        T: Annotated[float, RealSet.open(0, oo)] = 10.0,
        width: Annotated[float, RealSet.open(0, oo)] = 1.0,
        spacing: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.mass = mass
        self.F = F
        self.T = T
        self.width = width
        self.spacing = spacing

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the rail by the wheels.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        t, period, width, force, spacing = (context.get_value(name) for name in ('time', 'T', 'width', 'F', 'spacing'))
        load = pulse_train(t, period, width, force) + pulse_train(t, period, width, force, start=spacing)
        z = f'{self.target}.{self.state}'
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(z, order=2), rate=load / self._read_constant(context, self.mass)),
        ]


class BallastInteraction(Interaction):
    """Ballast under a sleeper, a damped spring with an optional nonlinear term.

    The ballast pushes the sleeper with `-bs zs' - ks zs - k2 (alpha zs^2 + beta zs^3)`, which accelerates it divided
    by its mass, a constant of the pad between the rail and the sleeper, which holds the masses of both. The nonlinear
    term is off for `k2 = 0`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the sleeper.

        state:
            The name of the deflection of the sleeper.

        mass:
            The constant of another interaction that holds the mass of the sleeper, as `'<interaction>.<name>'`,
            such as `'pad.m2'`.

        ks:
            The stiffness of the ballast.

        bs:
            The damping of the ballast.

        k2:
            The stiffness of the nonlinear term.

        alpha:
            The quadratic coefficient of the nonlinear term.

        beta:
            The cubic coefficient of the nonlinear term.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'zs',
        mass: str = 'pad.m2',
        ks: Annotated[float, RealSet.closed_open(0, oo)] = 1500.0,
        bs: Annotated[float, RealSet.closed_open(0, oo)] = 520.0,
        k2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        alpha: float = 1.75,
        beta: float = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.mass = mass
        self.ks = ks
        self.bs = bs
        self.k2 = k2
        self.alpha = alpha
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the sleeper by the ballast.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        path = f'{self.target}.{self.state}'
        zs, ks, bs, k2, alpha, beta = (context.get_value(name) for name in (path, 'ks', 'bs', 'k2', 'alpha', 'beta'))
        force = -bs * context.get_value(path, order=1) - ks * zs - k2 * (alpha * zs**2 + beta * zs**3)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=context.get_value(path, order=2), rate=force / self._read_constant(context, self.mass)),
        ]


class WheelRailContactSystem(BaseSystem):
    """A rail segment on a sleeper, loaded by the wheels of passing bogies.

    The rail and the sleeper are lumped masses joined by the pad, a spring and a damper, and the sleeper rests on the
    ballast, `Mr z'' + br (z' - zs') + kr (z - zs) = F(t)` and `Ms zs'' + br (zs' - z') + bs zs' + kr (zs - z) + ks zs +
    k2 (alpha zs^2 + β zs^3) = 0`. The load is two rectangular pulses of force `F` per period `T`, one per wheel of a
    bogie, `spacing` apart. The nonlinear ballast term, with `alpha = 1.75` and `β = -1`, is off for `k2 = 0`. The
    system has the deflections `rail.z` of the rail and `rail.zs` of the sleeper, and their
    velocities `rail.z'` and `rail.zs'`.

    Args:
        F:
            The force of a wheel.

        T:
            The period of the passing bogies.

        width:
            The duration of the load of one wheel.

        spacing:
            The time between the two wheels of a bogie.

        k2:
            The stiffness of the nonlinear ballast term.

        Mr:
            The mass of the rail segment.

        Ms:
            The mass of the sleeper.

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
        - Trzaska 2023
    """

    _topics = ('energy', 'vibration', 'railways', 'pulses', 'ode')

    def __init__(
        self,
        *,
        F: float = 1000.0,
        T: float = 10.0,
        width: float = 1.0,
        spacing: float = 3.0,
        k2: float = 0.0,
        Mr: float = 60.0,
        Ms: float = 156.0,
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
        self.F = F
        self.T = T
        self.width = width
        self.spacing = spacing
        self.k2 = k2
        self.Mr = Mr
        self.Ms = Ms

    def _build_system(self) -> System:
        """Return the rail and its sleeper, the wheels, the pad, and the ballast."""
        rail = Element('rail', states={'z': 0.0, 'zs': 0.0})
        wheels = WheelLoadInteraction(
            'wheels',
            target='rail',
            F=self.F,
            T=self.T,
            width=self.width,
            spacing=self.spacing,
        )
        ballast = BallastInteraction('ballast', target='rail', k2=self.k2)
        pad = SpringDamperInteraction(
            'pad',
            target='rail',
            coordinates=('z', 'zs'),
            m1=self.Mr,
            m2=self.Ms,
            k=6000.0,
            b=300.0,
        )
        return System(self.label, components=[rail, wheels, ballast, pad])


SYSTEM = 'wheel_rail_contact'

system = WheelRailContactSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
trajectory = system.prepare().simulate(horizon=np.arange(1201) * 0.05, observers=[observer])

# %%
# A linear track
# --------------
# With the nonlinear ballast switched off, `k2 = 0`, the deflection should be proportional to the load: the largest
# rail deflection under every load should lie on a line through the origin, and the response to one bogie should have
# two dips, one per wheel.

loads = np.linspace(250.0, 2000.0, 8)
peaks = [
    np.abs(
        WheelRailContactSystem(F=load).prepare().simulate(horizon=np.arange(201) * 0.05).get_values('rail.z'),
    ).max()
    for load in loads
]
fig, (bogie, linear) = plt.subplots(1, 2, figsize=(10, 4))
window = (trajectory.times >= 10) & (trajectory.times < 20)
bogie.plot(trajectory.times[window], trajectory.get_values('rail.z')[window], label='rail')
bogie.plot(trajectory.times[window], trajectory.get_values('rail.zs')[window], label='sleeper')
bogie.set_xlabel('time')
bogie.set_ylabel('deflection')
bogie.set_title('One bogie: one dip per wheel')
bogie.legend()
linear.plot(loads, peaks, 'o', label='simulation')
linear.plot(loads, loads * peaks[-1] / loads[-1], color='black', linewidth=0.8, label='proportional to the load')
linear.set_xlabel('wheel load F (N)')
linear.set_ylabel('largest rail deflection')
linear.set_title('Deflection grows linearly with the load')
linear.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the rail settles on a response with the period of the passing
# bogies, and its forces check the constant of their mass.

check_system(WheelRailContactSystem())

rail = WheelRailContactSystem().prepare().simulate(horizon=np.arange(1201) * 0.05).get_values('rail.z')
assert abs(rail[-1] - rail[-201]) <= 1e-4
assert rail.max() > 0.1

for force in ['wheels', 'ballast']:
    for mass, message in [('pad.m9', "no constant 'm9'"), ('pads.m1', 's.pads'), ('m1', "'<interaction>.<name>'")]:
        composite = WheelRailContactSystem().prepare().system_
        with expect_error(LabelError, message):
            composite.set_params(**{f'{force}__mass': mass}).prepare()
