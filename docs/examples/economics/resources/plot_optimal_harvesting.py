"""
# Optimal harvesting

The owner of a logistic fishery chooses the harvest effort that maximises the discounted profit. The optimal effort is
bang-bang with a singular arc: it fishes at full effort until the stock falls to the level where the yield net of costs
earns the discount rate, holds the stock there with a steady effort, and fishes at full effort again at the end, when
the stock left over has no value.
"""

# %%
# The example builds `OptimalHarvestingSystem` with the growth rate and the capacity 1, the cost 0.2 per unit of
# effort, and the discount rate 0.1, from a full stock. Its tuned collocation solver transcribes the
# problem on 101 nodes over 20 years. The default blueprint shows the stock and the effort in one time series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import integral
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, OptimalControlSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Observable

MAX_EFFORT = 1.0
SOLVER = OptimalControlSolver(method_params={'nodes': 101, 'scheme': 'trapezoidal'})


def _catch(s: SimpleNamespace) -> Expression:
    """Return the catch per unit time, `q E x`, with the catchability of the equations."""
    catch: Expression = s.equations.q * s.resource.effort * s.resource.x
    return catch


OBSERVABLES = (Observable('catch', _catch),)


class OptimalHarvestingSystem(DynamicalSystem):
    """A logistic resource harvested with the effort that maximises its profit.

    The profit is discounted, and the law
    `StaticLaw(objective=integral(-profit), over=[s.get_value('resource.effort')])` maximises it over the effort, which
    lies between 0 and 1. Run with an optimal control solver, the effort starts at a bound, drives the stock to the
    level `x*` where `r (1 - 2 x* / K) + c r (1 - x* / K) / (p q x* - c) = delta`, holds it there with the effort
    `r (1 - x* / K) / q`, and rises to its largest value at the end of the horizon, when the stock left has no value.
    The system has the stock `resource.x`, the effort `resource.effort`, and the observable `catch`.

    Args:
        x:
            The initial stock.

        r:
            The intrinsic growth rate.

        K:
            The carrying capacity.

        q:
            The catchability.

        p:
            The price per unit of catch.

        c:
            The cost per unit of effort.

        delta:
            The discount rate.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Clark 1990
    """

    _topics = ('optimal control', 'harvesting', 'bang-bang', 'singular arc', 'ode')

    def __init__(
        self,
        *,
        x: float = 1.0,
        r: float = 1.0,
        K: float = 1.0,
        q: float = 1.0,
        p: float = 1.0,
        c: float = 0.2,
        delta: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='resource',
            label=label,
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
        self.r = r
        self.K = K
        self.q = q
        self.p = p
        self.c = c
        self.delta = delta

    @staticmethod
    def _get_profit(s: SimpleNamespace, label: str) -> Expression:
        """Return the discounted profit per unit time, `exp(-delta t) (p q x - c) E`, of the fishery of a label."""
        margin = s.get_value('p') * s.get_value('q') * s.get_value(f'{label}.x') - s.get_value('c')
        profit: Expression = exp(-s.get_value('delta') * s.get_value('time')) * margin * s.get_value(f'{label}.effort')
        return profit

    def _check(self) -> None:
        """Raise an error for a constant outside its allowed values.

        Raises:
            ValidationError:
                The growth rate, the capacity, or the catchability is not positive, or the price, the cost, or the
                discount rate is negative, named in the message.
        """
        super()._check()
        for name, value in (('r', self.r), ('K', self.K), ('q', self.q)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('p', self.p), ('c', self.c), ('delta', self.delta)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_interactions(self) -> list[BaseInteraction]:
        """Return the regrowth less the catch, and the profit that the effort maximises."""
        label = self._get_element_label()
        profit = Interaction(
            'profit',
            laws=lambda s: [
                StaticLaw(objective=integral(-self._get_profit(s, label)), over=[s.get_value(f'{label}.effort')]),
            ],
            constants=self._get_constants(),
        )
        return [*super()._get_interactions(), profit]

    def _get_states(self) -> dict[str, object]:
        """Return the stock and the effort, which the profit steers, by name."""
        return {
            'x': self.x,
            'effort': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {'r': self.r, 'K': self.K, 'q': self.q, 'p': self.p, 'c': self.c, 'delta': self.delta}

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the stock and the effort."""
        return {
            'x': RealSet.closed_open(0, oo),
            'effort': RealSet.closed(0, MAX_EFFORT),
        }

    def _get_equations(self) -> Equations:
        """Return the regrowth less the catch."""
        return {
            'x': lambda s: (
                s.get_value('r') * s.get_value('resource.x') * (1 - s.get_value('resource.x') / s.get_value('K'))
                - s.get_value('q') * s.get_value('resource.effort') * s.get_value('resource.x')
            ),
        }


SYSTEM = 'optimal_harvesting'

system = OptimalHarvestingSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(101) * 0.2, observers=[observer])

# %%
# The singular level
# ------------------
# Between the two arcs at full effort, the stock should sit at the level `x*` of Clark's modified golden rule,
# `r (1 - 2 x*) + c r (1 - x*) / (x* - c) = delta`, and the effort should be the one that holds it there,
# `r (1 - x*)`.

level = brentq(lambda x: 1 - 2 * x + 0.2 * (1 - x) / (x - 0.2) - 0.1, 0.21, 1.0)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(trajectory.times, trajectory.get_values('resource.x'), label='stock x')
ax.plot(trajectory.times, trajectory.get_values('resource.effort'), label='effort E')
ax.axhline(level, color='black', linestyle='--', linewidth=0.8, label=f'singular level x* = {level:.3f}')
ax.axhline(1 - level, color='gray', linestyle=':', linewidth=0.8, label=f'singular effort 1 - x* = {1 - level:.3f}')
ax.set_xlabel('time (years)')
ax.set_ylabel('stock and effort')
ax.set_title('Bang-bang effort around a singular arc')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, and the optimal effort takes its bounds at both ends and holds the stock
# steady at the singular level in between.

check_system(OptimalHarvestingSystem())

optimal = OptimalHarvestingSystem().prepare().simulate(horizon=np.arange(101) * 0.2)
effort, stock = optimal.get_values('resource.effort'), optimal.get_values('resource.x')
assert abs(effort[0] - 1.0) <= 1e-6
assert abs(effort[-1] - 1.0) <= 1e-6
middle = (optimal.times > 5) & (optimal.times < 15)
assert np.ptp(stock[middle]) < 1e-2
np.testing.assert_allclose(optimal.get_values('catch'), effort * stock)
