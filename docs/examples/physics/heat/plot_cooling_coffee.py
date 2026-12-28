"""
# Cooling coffee

A hot cup of coffee cools fast at first and then ever more slowly: its excess temperature over the room decays
exponentially, Newton's law of cooling, and it approaches the room temperature without ever crossing it.
"""

# %%
# The coffee starts at 90 degrees in a room at 20 degrees, with the cooling rate `k = 0.1` per minute. The default
# blueprint shows the temperature over one hour.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class CoffeeCupElement(Element):
    """Cup of coffee at the temperature `T`.

    Args:
        label:
            The label of the cup.

        T:
            The initial temperature of the coffee.
    """

    def __init__(self, label: str, *, T: float = 90.0) -> None:
        super().__init__(label)
        self.T = T


class NewtonCoolingInteraction(Interaction):
    """Newton cooling of a body towards the temperature of the room.

    The temperature `T` of the target follows `T' = -k (T - room)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the body that cools.

        room:
            The temperature of the room.

        k:
            The rate of heat exchange.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        room: float = 20.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.room = room
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the temperature of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        T = context.get_value(f'{self.target}.T')
        self.laws_ = [
            DynamicLaw(
                target=T.diff(context.get_value('time')),
                rate=-context.get_value('k') * (T - context.get_value('room')),
            ),
        ]


class CoolingCoffeeSystem(BaseSystem):
    """A cup of coffee whose temperature relaxes to that of the room.

    The temperature follows `T' = -k (T - T_room)`.

    The heat flow is proportional to the discrepancy between the coffee and the room, a balancing feedback loop, so hot
    coffee cools and iced coffee warms, both exponentially with the time constant `1 / k`. The system has the
    temperature `coffee.T`.

    Args:
        T:
            The initial temperature of the coffee.

        room:
            The temperature of the room.

        k:
            The rate of heat exchange.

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
        - Newton 1701
        - Meadows 2008
    """

    _topics = ('heat', 'ode', 'balancing feedback', 'stocks and flows')

    def __init__(
        self,
        *,
        T: float = 90.0,
        room: float = 20.0,
        k: float = 0.1,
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
        self.T = T
        self.room = room
        self.k = k

    def _build_system(self) -> System:
        """Return the system of a cup of coffee whose temperature relaxes to that of the room."""
        return System(
            self.label,
            components=[
                CoffeeCupElement('coffee', T=self.T),
                NewtonCoolingInteraction('cooling', target='coffee', room=self.room, k=self.k),
            ],
        )


SYSTEM = 'cooling_coffee'

system = CoolingCoffeeSystem(T=90.0, room=20.0, k=0.1)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(121) * 0.5, observers=[observer])

# %%
# Exponential relaxation
# ----------------------
# The solution is `T(t) = T_room + (T0 - T_room) exp(-k t)`, so the excess temperature `T - T_room` should fall on a
# straight line of slope `-k` on a logarithmic axis, for every starting temperature.

times = np.asarray(trajectory.times)
fig, ax = plt.subplots(figsize=(6, 4))
for start in [90.0, 60.0, 40.0]:
    run = CoolingCoffeeSystem(T=start, room=20.0, k=0.1).prepare().simulate(horizon=np.arange(121) * 0.5)
    line = ax.semilogy(times, np.ravel(run.get_values('coffee.T')) - 20.0, label=f'T0 = {start:.0f}')[0]
    ax.semilogy(times, (start - 20.0) * np.exp(-0.1 * times), '--', color=line.get_color())
ax.set_xlabel('time (minutes)')
ax.set_ylabel('T - T_room')
ax.set_title('Excess temperature decays as exp(-k t), dashed')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and an accurate run follows the exponential solution to eight
# digits.

check_system(CoolingCoffeeSystem(T=90.0, room=20.0, k=0.1))
accurate = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)
run = CoolingCoffeeSystem(T=90.0, room=20.0, k=0.1, solver=accurate).prepare().simulate(horizon=np.arange(31.0))
expected = 20.0 + 70.0 * np.exp(-0.1 * np.asarray(run.times))
np.testing.assert_allclose(np.ravel(run.get_values('coffee.T')), expected, rtol=1e-8)
