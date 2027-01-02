"""
# Ramsey optimal consumption

A planner splits the output of an economy with little capital between consumption and investment to maximise the
discounted utility of consumption. Along the optimal path both capital and consumption rise towards the modified golden
rule, and the economy saves a falling share of its output as it grows richer.
"""

# %%
# The example builds `OptimalConsumptionSystem` with the Cobb-Douglas output `k^0.3`, depreciation 0.05, the discount
# rate 0.03, and the initial capital 1. Its tuned collocation solver solves the problem over 40 years.
# The default blueprint shows capital and consumption in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, log, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import final, integral
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, OptimalControlSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Observable

MIN_CONSUMPTION = 0.05
MAX_CONSUMPTION = 5.0
SOLVER = OptimalControlSolver(method_params={'nodes': 81})


def _get_saving_rate(s: SimpleNamespace) -> Expression:
    """Return the share of output saved, `1 - c / (A k^alpha)`, with the technology of the equations."""
    economy, saving = s.economy, s.equations
    rate: Expression = 1 - economy.c / (saving.A * economy.k**saving.alpha)
    return rate


OBSERVABLES = (Observable('saving_rate', _get_saving_rate),)


class OptimalConsumptionSystem(DynamicalSystem):
    """The Ramsey economy that chooses its consumption path.

    The path maximises its discounted utility and the value of the capital left at the horizon, the law
    `StaticLaw(objective=integral(-utility) + final(-value), over=[s.c])`. Run with an optimal control solver from
    little capital, consumption rises with capital along the saddle path towards the modified golden rule, and the
    economy saves a falling share of its output. The system has the capital `economy.k`, the consumption `economy.c`,
    and the observable `saving_rate`.

    Args:
        k:
            The initial capital per worker.

        A:
            The total factor productivity.

        alpha:
            The capital share of output.

        delta:
            The depreciation rate.

        rho:
            The discount rate.

        v:
            The value per unit of capital left at the horizon.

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
        - Dilão 2023
    """

    _topics = ('optimal control', 'growth', 'capital', 'collocation', 'ode')

    def __init__(
        self,
        *,
        k: float = 1.0,
        A: float = 1.0,
        alpha: float = 0.3,
        delta: float = 0.05,
        rho: float = 0.03,
        v: float = 0.7,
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
            element='economy',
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
        self.k = k
        self.A = A
        self.alpha = alpha
        self.delta = delta
        self.rho = rho
        self.v = v

    @staticmethod
    def _get_utility(s: SimpleNamespace) -> Expression:
        """Return the discounted utility of consumption per unit time.

        It is `exp(-rho t) log(c)`.
        """
        utility: Expression = exp(-s.get_value('rho') * s.get_value('time')) * log(s.get_value('economy.c'))
        return utility

    @staticmethod
    def _get_capital_value(s: SimpleNamespace) -> Expression:
        """Return the discounted value of the capital left at the horizon.

        It is `exp(-rho T) v k(T)`.
        """
        discount = exp(-s.get_value('rho') * s.get_value('time'))
        value: Expression = discount * s.get_value('v') * s.get_value('economy.k')
        return value

    def _check(self) -> None:
        """Raise an error for a constant outside its allowed values.

        Raises:
            ValidationError:
                The technology, the share of capital, or the discount rate is not positive, or the depreciation or the
                value of capital is negative, named in the message.
        """
        super()._check()
        for name, value in (('A', self.A), ('alpha', self.alpha), ('rho', self.rho)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('delta', self.delta), ('v', self.v)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_interactions(self) -> list[BaseInteraction]:
        """Return the net saving, and the utility and capital value that the consumption maximises."""
        welfare = Interaction(
            'welfare',
            laws=lambda s: [
                StaticLaw(
                    objective=integral(-self._get_utility(s)) + final(-self._get_capital_value(s)),
                    over=[s.get_value(f'{self._get_element_label()}.c')],
                ),
            ],
            constants=self._get_constants(),
        )
        return [*super()._get_interactions(), welfare]

    @staticmethod
    def _get_net_saving(s: SimpleNamespace) -> Expression:
        """Return the output not consumed minus depreciation, `A k^alpha - delta k - c`."""
        capital = s.get_value('economy.k')
        output = s.get_value('A') * capital ** s.get_value('alpha')
        rate: Expression = output - s.get_value('delta') * capital - s.get_value('economy.c')
        return rate

    def _get_states(self) -> dict[str, object]:
        """Return the capital and the consumption, which the welfare steers, by name."""
        return {
            'k': self.k,
            'c': 0.5,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {'A': self.A, 'alpha': self.alpha, 'delta': self.delta, 'rho': self.rho, 'v': self.v}

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the capital and the consumption."""
        return {
            'k': RealSet.open(0, oo),
            'c': RealSet.closed(MIN_CONSUMPTION, MAX_CONSUMPTION),
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system built from its model constants."""
        return {
            'k': self._get_net_saving,
        }


SYSTEM = 'optimal_consumption'

system = OptimalConsumptionSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(81) * 0.5, observers=[observer])

# %%
# The Euler equation
# ------------------
# Pontryagin's principle gives the Euler equation `c' / c = alpha k^(alpha - 1) - delta - rho`, so the growth rate of
# consumption, computed from the solution, should match the marginal product of capital net of depreciation and the
# discount rate. It falls to 0 as capital approaches the golden rule `k* = (alpha / (delta + rho))^(1 / (1 - alpha))`.

times, capital, consumption = trajectory.times, trajectory.get_values('economy.k'), trajectory.get_values('economy.c')
growth = np.gradient(np.log(consumption), times)
euler = 0.3 * capital ** (0.3 - 1) - 0.05 - 0.03
golden = (0.3 / 0.08) ** (1 / 0.7)
fig, (path, rates) = plt.subplots(1, 2, figsize=(10, 4))
path.plot(times, capital, label='capital k')
path.plot(times, consumption, label='consumption c')
path.axhline(golden, color='black', linestyle='--', linewidth=0.8, label=f'golden rule k* = {golden:.2f}')
path.set_xlabel('time (years)')
path.set_ylabel('per worker')
path.set_title('Capital and consumption rise together')
path.legend()
rates.plot(times, growth, label="c' / c from the solution")
rates.plot(times, euler, '--', label='alpha k^(alpha - 1) - delta - rho')
rates.set_xlabel('time (years)')
rates.set_ylabel('growth rate of consumption')
rates.set_title('The solution follows the Euler equation')
rates.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and capital and consumption rise towards the modified golden rule
# `alpha k^(alpha - 1) = delta + rho` while the saving rate falls.

check_system(OptimalConsumptionSystem())


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


trajectory = OptimalConsumptionSystem().prepare().simulate(horizon=np.arange(81) * 0.5)
golden = (0.3 / (0.05 + 0.03)) ** (1 / 0.7)
capital, consumption = trajectory.get_values('economy.k'), trajectory.get_values('economy.c')
early = trajectory.times < 30.0
assert np.all(np.diff(capital[early]) > 0)
assert np.all(np.diff(consumption[early]) > 0)
assert math.isclose(capital[-1], golden, rel_tol=0.1)
assert trajectory.get_values('saving_rate')[0] > trajectory.get_values('saving_rate')[-1]
