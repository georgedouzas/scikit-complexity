"""
# Fibonacci rabbits

Every pair of rabbits older than one month breeds a new pair each month, so the number of pairs runs through the
Fibonacci numbers 1, 1, 2, 3, 5, 8, ... and grows by the golden ratio every month.
"""

# %%
# The example builds `FibonacciRabbitsSystem` from one newborn pair and runs it for 20 months. The observer saves every
# month with the default blueprint, whose primary view is the time series of the pairs.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class FibonacciRabbitsSystem(DynamicalSystem):
    """Fibonacci's rabbits, `N_{t+1} = N_t + N_{t-1}`.

    Every pair older than one month breeds a new pair.

    The previous population counts the pairs old enough to breed, so the recurrence is an age structure of two classes.
    The system has the population `rabbits.pairs` and last month's `rabbits.pairs_lag1`.

    Args:
        pairs:
            The number of pairs this month.

        previous:
            The number of pairs last month.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Fibonacci 1202
    """

    _topics = ('population', 'discrete map', 'second order', 'age structure')

    def __init__(
        self,
        *,
        pairs: float = 1.0,
        previous: float = 0.0,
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
            element='rabbits',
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
        self.pairs = pairs
        self.previous = previous

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'pairs': self.pairs,
            'pairs[-1]': self.previous,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {}

    def _get_equations(self) -> Equations:
        """Return the components of Fibonacci's rabbits."""
        return {
            'pairs': lambda s: s.get_value('rabbits.pairs') + s.get_value('rabbits.pairs', lag=1),
        }


SYSTEM = 'fibonacci_rabbits'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    FibonacciRabbitsSystem(pairs=1.0, previous=0.0).prepare().simulate(horizon=np.arange(21), observers=[observer])
)

# %%
# The golden ratio
# ----------------
# The ratio of successive Fibonacci numbers tends to the golden ratio `(1 + sqrt 5) / 2 ≈ 1.618`, alternately from
# above and below. The simulated ratio should converge to it within a few months.

pairs = trajectory.get_values('rabbits.pairs')
months = trajectory.times
golden = (1 + np.sqrt(5)) / 2
fig, (counts, ratio) = plt.subplots(1, 2, figsize=(10, 4))
counts.semilogy(months, pairs, 'o-')
counts.set_xlabel('month')
counts.set_ylabel('pairs (log scale)')
counts.set_title('Pairs grow geometrically')
ratio.plot(months[2:], pairs[2:] / pairs[1:-1], 'o-', label='simulated ratio')
ratio.axhline(golden, color='black', linestyle='--', label='golden ratio')
ratio.set_xlabel('month')
ratio.set_ylabel('pairs this month / last month')
ratio.set_title(f'Ratio after {months[-1]:.0f} months: {pairs[-1] / pairs[-2]:.6f}')
ratio.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the rabbits follow the Fibonacci numbers.

check_system(FibonacciRabbitsSystem(pairs=1.0, previous=0.0))

# Check that Fibonacci's rabbits double their growth like the Fibonacci numbers.
assert FibonacciRabbitsSystem().prepare().simulate(horizon=9).get_values(
    'rabbits.pairs',
).tolist() == [
    1,
    1,
    2,
    3,
    5,
    8,
    13,
    21,
    34,
    55,
]
