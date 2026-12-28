"""
# Competition

Two species that compete for the same resources each grow towards their own carrying capacity, but every member of
one species takes a share of the resources of the other. When each species limits itself more than it limits its
rival, both settle below their capacities and coexist.
"""

# %%
# The example builds `CompetitionSystem` with its default coefficients, which satisfy the condition of coexistence
# `alpha12 alpha21 < 1`. The observer saves every second frame with the default blueprint, whose primary view is the
# time series of both populations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role


class CompetitionInteraction(Interaction):
    """Lotka-Volterra competition of two species for the same resources.

    Each species grows logistically, and the other species fills its carrying capacity in proportion to a competition
    coefficient, `dn1/dt = r1 n1 (1 - (n1 + alpha12 n2) / K1)` and `dn2/dt = r2 n2 (1 - (n2 + alpha21 n1) / K2)`.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first population.

        second:
            The path of the second population.

        r1:
            The growth rate of the first population.

        r2:
            The growth rate of the second population.

        K1:
            The carrying capacity of the first population.

        K2:
            The carrying capacity of the second population.

        alpha12:
            The effect of one member of the second population on the first, relative to one of its own.

        alpha21:
            The effect of one member of the first population on the second, relative to one of its own.
    """

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        K1: Annotated[float, RealSet.open(0, oo)] = 100.0,
        K2: Annotated[float, RealSet.open(0, oo)] = 100.0,
        alpha12: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        alpha21: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.r1 = r1
        self.r2 = r2
        self.K1 = K1
        self.K2 = K2
        self.alpha12 = alpha12
        self.alpha21 = alpha21

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the logistic rates with the competitor in the crowding term.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        first, second = s.get_value(f'{self.first}.x'), s.get_value(f'{self.second}.x')
        self.laws_ = [
            DynamicLaw(
                target=first,
                rate=s.get_value('r1') * first * (1 - (first + s.get_value('alpha12') * second) / s.get_value('K1')),
            ),
            DynamicLaw(
                target=second,
                rate=s.get_value('r2') * second * (1 - (second + s.get_value('alpha21') * first) / s.get_value('K2')),
            ),
        ]


class CompetitionSystem(BaseSystem):
    """Two species that compete for the same resources.

    They coexist or exclude each other.

    The species coexist at `n1 = (K1 - alpha12 K2) / (1 - alpha12 alpha21)` and `n2 = (K2 - alpha21 K1) / (1 - alpha12
    alpha21)` when both are positive and `alpha12 alpha21 < 1`. Otherwise one species excludes the other. The system has
    the populations `first` and `second`.

    Args:
        first:
            The initial size of the first population.

        second:
            The initial size of the second population.

        r1:
            The growth rate of the first population.

        r2:
            The growth rate of the second population.

        K1:
            The carrying capacity of the first population.

        K2:
            The carrying capacity of the second population.

        alpha12:
            The effect of one member of the second population on the first, relative to one of its own.

        alpha21:
            The effect of one member of the first population on the second, relative to one of its own.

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
        - Lotka 1925
        - Volterra 1926
        - Argun et al. 2021
    """

    _topics = ('competition', 'ode', 'exclusion')

    def __init__(
        self,
        *,
        first: float = 10.0,
        second: float = 10.0,
        r1: float = 1.0,
        r2: float = 0.8,
        K1: float = 100.0,
        K2: float = 80.0,
        alpha12: float = 0.5,
        alpha21: float = 0.6,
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
        self.first = first
        self.second = second
        self.r1 = r1
        self.r2 = r2
        self.K1 = K1
        self.K2 = K2
        self.alpha12 = alpha12
        self.alpha21 = alpha21

    def _build_system(self) -> System:
        """Return the system of two species that compete for the same resources.

        They coexist or exclude each other.
        """
        return System(
            self.label,
            components=[
                PopulationElement('first', x=self.first),
                PopulationElement('second', x=self.second),
                CompetitionInteraction(
                    'competition',
                    first='first',
                    second='second',
                    r1=self.r1,
                    r2=self.r2,
                    K1=self.K1,
                    K2=self.K2,
                    alpha12=self.alpha12,
                    alpha21=self.alpha21,
                ),
            ],
        )


SYSTEM = 'competition'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    CompetitionSystem(first=5.0, second=60.0).prepare().simulate(observers=[observer], horizon=np.arange(301) * 0.1)
)

# %%
# Phase plane and nullclines
# --------------------------
# The first species stops growing on the line `n1 + alpha12 n2 = K1` and the second on `alpha21 n1 + n2 = K2`. The
# lines cross at the coexistence equilibrium, and the trajectory should run into that crossing.

first, second = trajectory.get_values('first.x'), trajectory.get_values('second.x')
K1, K2, alpha12, alpha21 = 100.0, 80.0, 0.5, 0.6
n1 = (K1 - alpha12 * K2) / (1 - alpha12 * alpha21)
n2 = (K2 - alpha21 * K1) / (1 - alpha12 * alpha21)
grid = np.linspace(0, K1, 100)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(grid, (K1 - grid) / alpha12, color='tab:blue', linestyle='--', label='first stops growing')
ax.plot(grid, K2 - alpha21 * grid, color='tab:orange', linestyle='--', label='second stops growing')
ax.plot(first, second, color='black', label='trajectory')
ax.plot(n1, n2, 'o', color='black', label=f'coexistence ({n1:.1f}, {n2:.1f})')
ax.set_xlim(0, K1 * 1.05)
ax.set_ylim(0, K2 * 1.2)
ax.set_xlabel('first species')
ax.set_ylabel('second species')
ax.set_title(f'Final state ({first[-1]:.1f}, {second[-1]:.1f})')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, weak competitors coexist at the equilibrium, and strong
# competition excludes one species.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


check_system(CompetitionSystem(first=5.0, second=60.0))

# Check that weak competitors coexist at the equilibrium of the competition system.
trajectory = _run_until(CompetitionSystem(), 100, dt=1.0)
np.testing.assert_allclose(trajectory.get_values('first.x')[-1], (100 - 0.5 * 80) / (1 - 0.3), rtol=0.001, atol=0.0)
np.testing.assert_allclose(trajectory.get_values('second.x')[-1], (80 - 0.6 * 100) / (1 - 0.3), rtol=0.001, atol=0.0)

# Check that strong competition lets one species exclude the other.
trajectory = _run_until(CompetitionSystem(alpha12=0.5, alpha21=1.5), 200, dt=1.0)
assert trajectory.get_values('second.x')[-1] < 1e-3
np.testing.assert_allclose(trajectory.get_values('first.x')[-1], 100, rtol=0.001, atol=0.0)
assert '\nReferences:\n' in str(CompetitionSystem.__doc__)
