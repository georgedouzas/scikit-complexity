"""
# Mutualism

Two species that feed each other both end above the carrying capacity they would reach alone. The benefit saturates
with the handling time of the partner's resource, so the populations settle instead of growing without bound.
"""

# %%
# The example builds `MutualismSystem` with its default saturating mutualism and runs it from small populations. The
# observer saves every second frame with the default blueprint, whose primary view is the time series of both
# populations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.populations import LogisticGrowthInteraction, PopulationElement
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role


class MutualismInteraction(Interaction):
    """Mutualism with a handling time, where encounters feed both species.

    Each species gains `a b n1 n2 / (1 + a T n)`.

    The benefit to each species saturates with the abundance of its partner, as the handling time `T` limits how much
    of the partner's resource it can use. A handling time of 0 gives the unbounded type I mutualism `a b n1 n2`.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first population.

        second:
            The path of the second population.

        a:
            The effective search rate.

        b:
            The rate of encounters.

        handling:
            The handling time `T` of the resource of the partner.
    """

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        handling: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.a = a
        self.b = b
        self.handling = handling

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the saturating benefits of both species.

        They are `a b n1 n2 / (1 + a T n2)` and `a b n1 n2 / (1 + a T n1)`.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        first, second = s.get_value(f'{self.first}.x'), s.get_value(f'{self.second}.x')
        encounters = s.get_value('a') * s.get_value('b') * first * second
        self.laws_ = [
            DynamicLaw(target=first, rate=encounters / (1 + s.get_value('a') * s.get_value('handling') * second)),
            DynamicLaw(target=second, rate=encounters / (1 + s.get_value('a') * s.get_value('handling') * first)),
        ]


class MutualismSystem(BaseSystem):
    """Two species that grow logistically and feed each other.

    They can grow above their carrying capacities.

    With a positive handling time the benefit saturates and the populations settle above their capacities. Without it,
    strong mutualism grows without bound. The system has the populations `first` and `second`.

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
            The carrying capacity of the first population alone.

        K2:
            The carrying capacity of the second population alone.

        a:
            The effective search rate.

        b:
            The rate of encounters.

        handling:
            The handling time of the resource of the partner, 0 for type I mutualism.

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
        - May 1981
        - Wright 1989
        - Argun et al. 2021
    """

    _topics = ('mutualism', 'ode', 'handling time')

    def __init__(
        self,
        *,
        first: float = 10.0,
        second: float = 10.0,
        r1: float = 1.0,
        r2: float = 1.0,
        K1: float = 50.0,
        K2: float = 50.0,
        a: float = 0.1,
        b: float = 0.5,
        handling: float = 0.5,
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
        self.a = a
        self.b = b
        self.handling = handling

    def _build_system(self) -> System:
        """Return the system of two species that grow logistically and feed each other."""
        return System(
            self.label,
            components=[
                PopulationElement('first', x=self.first),
                PopulationElement('second', x=self.second),
                LogisticGrowthInteraction('growth_first', target='first', r=self.r1, K=self.K1),
                LogisticGrowthInteraction('growth_second', target='second', r=self.r2, K=self.K2),
                MutualismInteraction(
                    'mutualism',
                    first='first',
                    second='second',
                    a=self.a,
                    b=self.b,
                    handling=self.handling,
                ),
            ],
        )


SYSTEM = 'mutualism'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    MutualismSystem(first=5.0, second=2.0).prepare().simulate(observers=[observer], horizon=np.arange(301) * 0.1)
)

# %%
# With and without the partner
# ----------------------------
# Running each species alone, with the other set to zero, gives logistic growth to its carrying capacity of 50. With
# the partner, both should settle clearly above that line.

alone = MutualismSystem(first=5.0, second=0.0).prepare().simulate(horizon=np.arange(301) * 0.1)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(trajectory.times, trajectory.get_values('first.x'), label='first, with partner')
ax.plot(trajectory.times, trajectory.get_values('second.x'), label='second, with partner')
ax.plot(alone.times, alone.get_values('first.x'), '--', color='black', label='first, alone')
ax.axhline(50.0, color='grey', linestyle=':', label='carrying capacity')
ax.set_xlabel('time')
ax.set_ylabel('population')
ax.set_title(
    f'Mutualists settle at {trajectory.get_values("first.x")[-1]:.0f} and '
    f'{trajectory.get_values("second.x")[-1]:.0f}, above 50',
)
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and mutualism with a handling time stays bounded while
# without it the populations explode.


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


check_system(MutualismSystem(first=5.0, second=2.0))

# Check that mutualism with a handling time settles above the capacities, and without it explodes.
bounded = _run_until(MutualismSystem(), 100, dt=1.0)
assert 50 < bounded.get_values('first.x')[-1] < 100
np.testing.assert_allclose(bounded.get_values('first.x')[-1], bounded.get_values('first.x')[-2], rtol=0.0001, atol=0.0)
explosive = _run_until(MutualismSystem(handling=0.0, a=0.1, b=0.3), 2, dt=1.0)
assert explosive.get_values('first.x')[-1] > 150
assert '\nReferences:\n' in str(MutualismSystem.__doc__)
