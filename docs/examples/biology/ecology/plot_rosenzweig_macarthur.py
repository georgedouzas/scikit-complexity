"""
# Rosenzweig-MacArthur with a shrinking capacity

Fast prey and slow predators sit at their coexistence point while the carrying capacity of the prey shrinks. When it
shrinks slowly the populations track the moving point, but when it shrinks fast the prey cannot keep up: they
collapse by thirty orders of magnitude before they return, a rate-induced tipping.
"""

# %%
# The example builds `RosenzweigMacarthurSystem` with the crowding rising at the rate 0.002, above the critical rate of
# about 0.0004, and integrates it with its registered solver, which controls only the relative error so that the
# collapsed prey keep their sign. The observer saves every frame with the default blueprint, whose primary view is the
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
from skcomplex.components.laws.utils import clip
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role

ROSENZWEIG_MACARTHUR_SOLVER = ScipyODESolver(rtol=1e-08, atol=1e-300)


class RosenzweigMacArthurInteraction(Interaction):
    """Rosenzweig-MacArthur predation of fast prey by slow predators.

    The crowding of the prey grows at a constant rate.

    In units of the predators' time scale, `kappa dx/dt = x (1 - phi x) - x y / (1 + eta x)` and
    `dy/dt = x y / (1 + eta x) - y`. The crowding `phi`, the inverse of the prey's carrying capacity, rises at the rate
    `rate` from `phi` to `phi_end` and stays there.

    Args:
        label:
            The label of the interaction.

        prey:
            The path of the prey population `x`.

        predators:
            The path of the predator population `y`.

        kappa:
            The ratio of the time scales of the prey and the predators.

        eta:
            The handling time of the predators.

        phi:
            The initial crowding of the prey.

        phi_end:
            The final crowding of the prey.

        rate:
            The rate at which the crowding rises.
    """

    def __init__(
        self,
        label: str,
        *,
        prey: Role,
        predators: Role,
        kappa: Annotated[float, RealSet.open(0, oo)] = 0.01,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        phi: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        phi_end: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        rate: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.prey = prey
        self.predators = predators
        self.kappa = kappa
        self.eta = eta
        self.phi = phi
        self.phi_end = phi_end
        self.rate = rate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the prey and the predators under the ramp of the crowding.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        x, y = s.get_value(f'{self.prey}.x'), s.get_value(f'{self.predators}.x')
        crowding = clip(s.get_value('phi') + s.get_value('rate') * s.get_value('time'), high=s.get_value('phi_end'))
        feeding = x * y / (1 + s.get_value('eta') * x)
        self.laws_ = [
            DynamicLaw(target=x, rate=(x * (1 - crowding * x) - feeding) / s.get_value('kappa')),
            DynamicLaw(target=y, rate=feeding - y),
        ]


class RosenzweigMacarthurSystem(BaseSystem):
    """Fast prey and slow predators whose carrying capacity shrinks at a rate.

    A fast shrinking tips them.

    By default the crowding rises from `eta (1 - eta) / (1 + eta)` to `1 - eta`, the range where the coexistence point
    at `x = 1 / (1 - eta)` is stable, and the run starts there. A slow rise lets the populations track the point, and a
    rise faster than about 0.0004 makes the prey collapse for a while before they return.

    In a collapse the prey fall to about `1e-30`, far below any absolute tolerance, and an error of either sign there
    decides whether they return or, below zero, run into the pole of the feeding at `x = -1 / eta`. The registered
    solver therefore controls the relative error only, with `ScipyODESolver(rtol=1e-8, atol=1e-300)`. The system has the
    populations `prey` and `predators`.

    Args:
        prey:
            The initial prey `x`, or `None` for the coexistence point.

        predators:
            The initial predators `y`, or `None` for the coexistence point.

        kappa:
            The ratio of the time scales of the prey and the predators.

        eta:
            The handling time of the predators.

        phi:
            The initial crowding, or `None` for `eta (1 - eta) / (1 + eta)`.

        phi_end:
            The final crowding, or `None` for `1 - eta`.

        rate:
            The rate at which the crowding rises.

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
        - Rosenzweig and MacArthur 1963
        - Datseris and Parlitz 2022
    """

    _topics = ('predator-prey', 'ode', 'tipping', 'rate-induced tipping', 'slow-fast')

    def __init__(
        self,
        *,
        prey: float | None = None,
        predators: float | None = None,
        kappa: float = 0.01,
        eta: float = 0.8,
        phi: float | None = None,
        phi_end: float | None = None,
        rate: float = 0.002,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ROSENZWEIG_MACARTHUR_SOLVER,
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
        self.prey = prey
        self.predators = predators
        self.kappa = kappa
        self.eta = eta
        self.phi = phi
        self.phi_end = phi_end
        self.rate = rate

    def _build_system(self) -> System:
        """Return the system of fast prey and slow predators.

        Their carrying capacity shrinks at a rate.
        """
        prey = self.prey
        predators = self.predators
        phi = self.phi
        phi_end = self.phi_end
        phi = self.eta * (1 - self.eta) / (1 + self.eta) if phi is None else phi
        phi_end = 1 - self.eta if phi_end is None else phi_end
        prey = 1 / (1 - self.eta) if prey is None else prey
        predators = (1 - phi * prey) * (1 + self.eta * prey) if predators is None else predators
        return System(
            self.label,
            components=[
                PopulationElement('prey', x=prey),
                PopulationElement('predators', x=predators),
                RosenzweigMacArthurInteraction(
                    'predation',
                    prey='prey',
                    predators='predators',
                    kappa=self.kappa,
                    eta=self.eta,
                    phi=phi,
                    phi_end=phi_end,
                    rate=self.rate,
                ),
            ],
        )


SYSTEM = 'rosenzweig_macarthur'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    RosenzweigMacarthurSystem(rate=0.002).prepare().simulate(observers=[observer], horizon=np.arange(299) * 0.5)
)

# %%
# Slow and fast change
# --------------------
# A slow rise of the crowding, 0.0002, should let the prey decline smoothly along the coexistence point, while the
# fast rise should send them through a collapse of many orders of magnitude before they recover.

fast = trajectory
slow = RosenzweigMacarthurSystem(rate=0.0002).prepare().simulate(horizon=np.arange(299) * 0.5)
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(slow.times, slow.get_values('prey.x'), label='rate 0.0002: tracks the point')
ax.semilogy(fast.times, fast.get_values('prey.x'), label='rate 0.002: tips')
ax.set_xlim(0, 40)
ax.set_xlabel('time')
ax.set_ylabel('prey (log scale)')
ax.set_title(
    f'Lowest prey: {slow.get_values("prey.x").min():.2g} when slow, {fast.get_values("prey.x").min():.2g} when fast',
)
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the system tips only at fast rates, and the prey return
# after a deep collapse.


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


check_system(RosenzweigMacarthurSystem(rate=0.002))

# Check that the prey track the coexistence point under a slow rise of crowding and collapse under a fast one.
slow = _run_until(RosenzweigMacarthurSystem(rate=1e-4), 100, dt=0.5)
fast = _run_until(RosenzweigMacarthurSystem(rate=0.004), 100, dt=0.5)
assert slow.get_values('prey.x').min() > 4.5
assert fast.get_values('prey.x').min() < 0.1

# Check that the registered run follows the prey through a collapse far below any absolute tolerance and back.
trajectory = RosenzweigMacarthurSystem().prepare().simulate(horizon=np.arange(301) * 0.5)
reference = _run_until(
    RosenzweigMacarthurSystem(),
    150.0,
    dt=0.5,
    solver=ScipyODESolver(method='DOP853', rtol=1e-12, atol=1e-300),
)
assert trajectory.get_values('prey.x').min() < 1e-20
assert trajectory.get_values('prey.x')[-1] > 4.0
np.testing.assert_allclose(trajectory.get_values('prey.x'), reference.get_values('prey.x'), rtol=1e-3, atol=1e-3)
assert '\nReferences:\n' in str(RosenzweigMacarthurSystem.__doc__)
