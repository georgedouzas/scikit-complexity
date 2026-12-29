"""
# Multiplier-accelerator

Samuelson's business cycle: consumption follows last period's income through the multiplier, and investment follows
the last change of consumption through the accelerator. The interplay alone makes income oscillate around its
equilibrium `G / (1 - c)`, and the propensity to consume `c` and the accelerator `v` decide whether the cycles die out
or explode.
"""

# %%
# With the propensity to consume `c = 0.8`, the accelerator `v = 0.9`, and government spending `G = 20`, income starts
# slightly above its equilibrium of 100 and swings around it in damped cycles, which the blueprint shows.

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


class MultiplierAcceleratorSystem(DynamicalSystem):
    """Samuelson's multiplier-accelerator, `Y_{t+1} = c (1 + v) Y_t - c v Y_{t-1} + G`.

    Income oscillates around `G / (1 - c)`, with growing amplitude when `c v > 1` and complex characteristic roots. The
    system has the income `economy.Y` and its previous value `economy.Y_lag1`.

    Args:
        income:
            The income of the current period.

        previous:
            The income of the previous period.

        c:
            The marginal propensity to consume.

        v:
            The accelerator, the investment response to the change in consumption.

        G:
            The government spending.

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
        - Samuelson 1939
    """

    _topics = ('business cycle', 'discrete map', 'second order')

    def __init__(
        self,
        *,
        income: float = 110.0,
        previous: float = 100.0,
        c: float = 0.8,
        v: float = 1.5,
        G: float = 20.0,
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
            time='discrete',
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
        self.income = income
        self.previous = previous
        self.c = c
        self.v = v
        self.G = G

    @staticmethod
    def _get_next_income(s: SimpleNamespace) -> Expression:
        """Return the income of the next period, `c (1 + v) Y_t - c v Y_{t-1} + G`."""
        c, v = s.get_value('c'), s.get_value('v')
        income: Expression = (
            c * (1 + v) * s.get_value('economy.Y') - c * v * s.get_value('economy.Y', lag=1) + s.get_value('G')
        )
        return income

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'Y': self.income,
            'Y[-1]': self.previous,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'c': self.c,
            'v': self.v,
            'G': self.G,
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system built from its model constants."""
        return {
            'Y': self._get_next_income,
        }


SYSTEM = 'multiplier_accelerator'
G, UNTIL = 20.0, 40

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = MultiplierAcceleratorSystem(income=110.0, previous=100.0, c=0.8, v=0.9, G=G)
trajectory = system.prepare().simulate(observers=[observer], horizon=UNTIL)

# %%
# Samuelson's regions
# -------------------
# The deviation from equilibrium follows `x' = c (1 + v) x - c v x_prev`. Its characteristic roots are complex, and
# income oscillates, below the curve `c (1 + v)^2 = 4 v`, and they leave the unit circle, and the motion grows, above
# `c v = 1`. One run in each of the four regions should behave as its region predicts, and the period of
# the oscillations should be `2 pi / arg(lambda)` of the characteristic root `lambda`.

cases = {(0.6, 0.05): 'monotone, damped', (0.8, 0.9): 'oscillating, damped', (0.8, 1.5): 'oscillating, explosive'}
cases[(0.9, 4.0)] = 'monotone, explosive'
fig, (paths, regions) = plt.subplots(1, 2, figsize=(10, 4))
for index, ((c, v), name) in enumerate(cases.items()):
    trajectory = MultiplierAcceleratorSystem(income=110.0, previous=100.0, c=c, v=v, G=G).prepare().simulate(horizon=25)
    deviation = trajectory.get_values('economy.Y') - G / (1 - c)
    root = np.roots([1, -c * (1 + v), c * v])[0]
    label = f'{name}, period {2 * np.pi / abs(np.angle(root)):.1f}' if np.iscomplex(root) else name
    paths.plot(trajectory.times, deviation, 'o-', ms=3, color=f'C{index}', label=label)
    regions.plot(v, c, 'o', color=f'C{index}', ms=8)
paths.set_yscale('symlog', linthresh=1)
paths.set_xlabel('period t')
paths.set_ylabel('income minus G / (1 - c)')
paths.set_title('Four kinds of cycle')
paths.legend(fontsize=8)
accelerators = np.linspace(0.01, 5, 400)
regions.plot(accelerators, 4 * accelerators / (1 + accelerators) ** 2, 'k', label='c (1 + v)^2 = 4 v')
regions.plot(accelerators, np.minimum(1 / accelerators, 1), 'k--', label='c v = 1')
regions.set_ylim(0, 1)
regions.set_xlabel('accelerator v')
regions.set_ylabel('propensity to consume c')
regions.set_title('Regions of the (v, c) plane')
regions.legend(loc='lower right')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the cycle damps when `c v < 1` and grows when `c v > 1`, and the first step
# reads the income of the previous period, `c (1 + v) Y_0 - c v Y_{-1} + G`.

check_system(MultiplierAcceleratorSystem(income=110.0, previous=100.0, c=0.8, v=0.9, G=G))

for cv in (0.6, 1.2):
    income = MultiplierAcceleratorSystem(v=cv / 0.8).prepare().simulate(horizon=60).get_values('economy.Y')
    deviation = np.abs(income - 100.0)
    assert (deviation[-10:].max() > deviation[:10].max()) == (cv > 1)

first = MultiplierAcceleratorSystem(income=110.0, previous=90.0, c=0.8, v=1.5, G=20.0)
income = first.prepare().simulate(horizon=1).get_values('economy.Y')
assert math.isclose(income[1], 0.8 * 2.5 * 110.0 - 0.8 * 1.5 * 90.0 + 20.0, rel_tol=1e-6)
