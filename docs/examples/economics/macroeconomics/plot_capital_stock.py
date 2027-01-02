"""
# Capital stock

Meadows' simplest stock-and-flow economy: capital produces output, a fraction of the output is reinvested as new
capital, and capital wears out over its lifetime. The reinforcing loop of investment and the balancing loop of
depreciation compete, and whichever dominates makes the stock grow or decay exponentially.
"""

# %%
# Capital produces a third of its value as output each year, lasts fifteen years, and a quarter of the output is
# reinvested. Investment then outweighs depreciation, and the blueprint shows the capital stock growing from 100 over
# fifty years.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class CapitalStockSystem(DynamicalSystem):
    """Meadows' capital stock, grown by reinvested output and drained by depreciation.

    The stock follows `dK/dt = investment_fraction * output_per_capital * K - K / lifetime`. It grows exponentially when
    the capital lives longer than `1 / (investment_fraction * output_per_capital)`, declines when it lives shorter, and
    stays in dynamic equilibrium otherwise. The system has the capital stock `economy.K`.

    Args:
        capital:
            The initial capital stock.

        investment_fraction:
            The fraction of the output that is reinvested.

        output_per_capital:
            The annual output per unit of capital.

        lifetime:
            The average lifetime of the capital.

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
        - Meadows 2008
    """

    _topics = ('growth', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        capital: float = 100.0,
        investment_fraction: float = 0.2,
        output_per_capital: float = 1 / 3,
        lifetime: float = 15.0,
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
        self.capital = capital
        self.investment_fraction = investment_fraction
        self.output_per_capital = output_per_capital
        self.lifetime = lifetime

    @staticmethod
    def _get_net_investment(s: SimpleNamespace) -> Expression:
        """Return the reinvested output minus the depreciation of the capital stock."""
        capital = s.get_value('economy.K')
        investment = s.get_value('investment_fraction') * s.get_value('output_per_capital') * capital
        rate: Expression = investment - capital / s.get_value('lifetime')
        return rate

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'K': self.capital,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'investment_fraction': self.investment_fraction,
            'output_per_capital': self.output_per_capital,
            'lifetime': self.lifetime,
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system built from its model constants."""
        return {
            'K': self._get_net_investment,
        }


SYSTEM = 'capital_stock'
OUTPUT, LIFETIME, UNTIL = 1 / 3, 15.0, 50.0

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = CapitalStockSystem(
    capital=100.0,
    investment_fraction=0.25,
    output_per_capital=OUTPUT,
    lifetime=LIFETIME,
)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(51.0))

# %%
# Loop dominance
# --------------
# The stock follows `dK/dt = (f o - 1 / L) K`, so it changes exponentially at the net rate `f o - 1 / L`. The stock is
# in equilibrium at the investment fraction `f = 1 / (o L) = 0.2`, grows above it, and decays below it, and every
# simulated stock should follow its exponential.

fig, (paths, rates) = plt.subplots(1, 2, figsize=(10, 4))
fractions = np.array([0.1, 0.15, 0.2, 0.25, 0.3])
measured = []
for index, fraction in enumerate(fractions):
    system = CapitalStockSystem(
        capital=100.0,
        investment_fraction=fraction,
        output_per_capital=OUTPUT,
        lifetime=LIFETIME,
    )
    trajectory = system.prepare().simulate(horizon=np.arange(51.0))
    rate = fraction * OUTPUT - 1 / LIFETIME
    paths.semilogy(
        trajectory.times[::3],
        trajectory.get_values('economy.K')[::3],
        'o',
        ms=3,
        color=f'C{index}',
        label=f'f = {fraction}',
    )
    paths.semilogy(trajectory.times, 100 * np.exp(rate * trajectory.times), color=f'C{index}', lw=0.8)
    measured.append(np.log(trajectory.get_values('economy.K')[-1] / 100) / UNTIL)
paths.set_xlabel('year')
paths.set_ylabel('capital stock K')
paths.set_title('Exponential growth or decay')
paths.legend(fontsize=8)
grid = np.linspace(0.05, 0.35, 2)
rates.plot(fractions, measured, 'o', label='simulation')
rates.plot(grid, grid * OUTPUT - 1 / LIFETIME, 'k', lw=0.8, label='f o - 1 / L')
rates.axhline(0, color='grey', lw=0.8)
rates.axvline(1 / (OUTPUT * LIFETIME), color='C3', linestyle='--', label='equilibrium f = 0.2')
rates.set_xlabel('investment fraction f')
rates.set_ylabel('net growth rate')
rates.set_title('Investment against depreciation')
rates.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and capital declines, stays, or grows exponentially as its lifetime is
# below, at, or above balance.

check_system(CapitalStockSystem(capital=100.0, investment_fraction=0.25, output_per_capital=OUTPUT, lifetime=LIFETIME))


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


for lifetime, sign in ((10.0, -1), (15.0, 0), (20.0, 1)):
    capital = _run(CapitalStockSystem(lifetime=lifetime), 50, dt=1.0).get_values('economy.K')
    rate = 0.2 / 3 - 1 / lifetime
    assert math.isclose(capital[-1], 100 * np.exp(rate * 50), rel_tol=1e-3)
    assert np.sign(round(capital[-1] - 100, 6)) == sign
