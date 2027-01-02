"""
# Mean-field flows of the undecided

The system counts the agents against, undecided, and for. Undecided agents join either side, and decided agents become
undecided, at rates that grow with the number of undecided. Below a critical population every agent ends on one side,
and above it the surplus never makes up its mind.
"""

# %%
# A hundred agents start undecided, with `omega = 1`, `gamma = 0.05`, and `eta = 0.02`, so the critical size is 70.
# The default blueprint shows the three numbers.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity


class UndecidedFlowsElement(Element):
    """Population split into the numbers `A` against, `B` for, and `C` undecided.

    Args:
        label:
            The label of the element.

        against:
            The number `A` of agents against.

        undecided:
            The number `C` of undecided agents.

        support:
            The number `B` of agents for.
    """

    def __init__(
        self,
        label: str,
        *,
        against: Annotated[object, RealSet.closed_open(0, oo), Quantity('agents')] = 0.0,
        undecided: Annotated[object, RealSet.closed_open(0, oo), Quantity('agents')] = 100.0,
        support: Annotated[object, RealSet.closed_open(0, oo), Quantity('agents')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.against = against
        self.undecided = undecided
        self.support = support


def _get_critical_size(s: SimpleNamespace) -> Expression:
    """Return the critical size `N_c = omega (1 / gamma + 1 / eta)`, with the rates of the flows of the system.

    It is the critical size of the flows driven by the undecided.
    """
    flows = s.flows
    return flows.omega * (1 / flows.gamma + 1 / flows.eta)


class UndecidedFlowsSystem(BaseSystem):
    """The mean-field flows between agents against, `A`, undecided, `C`, and for, `B`.

    Undecided agents join either side at the rate `omega`, and agents against and for become undecided at the rates
    `gamma` and `eta`, with no direct flow between the sides, so `N = A + B + C` is conserved (Jensen 2023 section
    11.5, Project 1). With constant rates, `driven=False`, `dA/dt = omega C - gamma A`, and the population settles at
    the attractive fixed point `A : B : C = omega / gamma : omega / eta : 1`. When the undecided drive the doubt,
    `driven=True`, the flows into the undecided grow with their number, `dA/dt = omega C - gamma A C`, and the
    dynamics change at `N_c = omega (1 / gamma + 1 / eta)`: above it `A = omega / gamma`, `B = omega / eta`, and
    `N - N_c` agents never make up their mind, and below it every agent ends on one side.

    The system has the numbers `population.against`, `population.undecided`, and `population.support`, and the flows
    `population.joining_against`, `population.joining_support`, `population.doubting_against`, and
    `population.doubting_support`. The observable of the system is `population.critical_size`.

    Args:
        n_agents:
            The number of agents, all undecided at the start.

        omega:
            The rate at which an undecided agent joins either side.

        gamma:
            The rate at which an agent against becomes undecided.

        eta:
            The rate at which an agent for becomes undecided.

        driven:
            Whether the flows into the undecided are in proportion to their number.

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
        - Jensen 2023
    """

    _topics = ('opinion', 'undecided', 'mean field', 'stocks and flows', 'ode')
    _observables = (Observable('population.critical_size', _get_critical_size),)

    def __init__(
        self,
        *,
        n_agents: float = 100.0,
        omega: float = 1.0,
        gamma: float = 0.05,
        eta: float = 0.02,
        driven: bool = True,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.n_agents = n_agents
        self.omega = omega
        self.gamma = gamma
        self.eta = eta
        self.driven = driven

    @staticmethod
    def _get_joining_against(s: SimpleNamespace) -> Expression:
        """Return the flow of undecided agents against, `omega C`."""
        return s.get_value('omega') * s.get_value('population.undecided')

    @staticmethod
    def _get_joining_support(s: SimpleNamespace) -> Expression:
        """Return the flow of undecided agents for, `omega C`."""
        return s.get_value('omega') * s.get_value('population.undecided')

    @staticmethod
    def _get_doubting_against(s: SimpleNamespace) -> Expression:
        """Return the flow of agents against into the undecided, `gamma A C^drive`."""
        return (
            s.get_value('gamma')
            * s.get_value('population.against')
            * s.get_value('population.undecided') ** s.get_value('drive')
        )

    @staticmethod
    def _get_doubting_support(s: SimpleNamespace) -> Expression:
        """Return the flow of agents for into the undecided, `eta B C^drive`."""
        return (
            s.get_value('eta')
            * s.get_value('population.support')
            * s.get_value('population.undecided') ** s.get_value('drive')
        )

    @staticmethod
    def _get_flows(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the flows of undecided agents to both sides and back."""
        undecided, against, support = (
            s.get_value('population.undecided'),
            s.get_value('population.against'),
            s.get_value('population.support'),
        )
        return [
            DynamicLaw(
                target={undecided: -1, against: +1},
                rate=UndecidedFlowsSystem._get_joining_against(s),
                label='joining_against',
            ),
            DynamicLaw(
                target={undecided: -1, support: +1},
                rate=UndecidedFlowsSystem._get_joining_support(s),
                label='joining_support',
            ),
            DynamicLaw(
                target={against: -1, undecided: +1},
                rate=UndecidedFlowsSystem._get_doubting_against(s),
                label='doubting_against',
            ),
            DynamicLaw(
                target={support: -1, undecided: +1},
                rate=UndecidedFlowsSystem._get_doubting_support(s),
                label='doubting_support',
            ),
        ]

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        population = UndecidedFlowsElement(
            'population',
            undecided=self.n_agents,
        )
        flows = Interaction(
            'flows',
            constants={'omega': self.omega, 'gamma': self.gamma, 'eta': self.eta, 'drive': 1.0 if self.driven else 0.0},
            laws=self._get_flows,
        )
        return System(self.label, components=[population, flows])


SYSTEM = 'undecided_flows'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = UndecidedFlowsSystem().prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# The critical population
# -----------------------
# The final number of undecided agents should be zero below `N_c = omega (1 / gamma + 1 / eta) = 70` and grow as
# `N - N_c` above it, while the sides hold `omega / gamma = 20` and `omega / eta = 50` agents.

sizes = np.linspace(20, 150, 14)
finals = []
for size in sizes:
    run = UndecidedFlowsSystem(n_agents=float(size)).prepare().simulate(horizon=np.arange(201.0))
    finals.append(run.get_values('population.undecided')[-1])
fig, (flows, critical) = plt.subplots(1, 2, figsize=(10, 4))
for name, label in (('against', 'against A'), ('support', 'for B'), ('undecided', 'undecided C')):
    flows.plot(trajectory.times, trajectory.get_values(f'population.{name}'), label=label)
flows.set_xlabel('time')
flows.set_ylabel('agents')
flows.set_title('One hundred agents')
flows.legend()
critical.plot(sizes, finals, 'o', label='final undecided')
critical.plot(sizes, np.maximum(sizes - 70, 0), color='black', linestyle=':', label='max(N - 70, 0)')
critical.set_xlabel('population N')
critical.set_ylabel('undecided agents')
critical.set_title('A transition at N_c = 70')
critical.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the flows settle at their fixed points, below and above
# the critical size.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _run_seeded(system, until, dt, observed=None):
    """Return the trajectory of a system run with the seed 0 and the observables of the system `observed`, if any."""
    if observed is not None:
        system = system.set_params(observables=list(observed.observables))
    return _run(system, until, dt=dt)


def _final(trajectory):
    """Return the final numbers against, for, and undecided."""
    return [trajectory.get_values(f'population.{name}')[-1] for name in ('against', 'support', 'undecided')]


check_system(UndecidedFlowsSystem())

# Constant rates settle at `A : B : C = omega / gamma : omega / eta : 1`.
trajectory = _run_seeded(UndecidedFlowsSystem(driven=False).prepare().system_, 200.0, 1.0)
np.testing.assert_allclose(_final(trajectory), np.array([20.0, 50.0, 1.0]) * 100 / 71, rtol=1e-3)

# Above `N_c = omega (1 / gamma + 1 / eta)` the surplus never decides, and below it everyone does.
above = _run_seeded(UndecidedFlowsSystem().prepare().system_, 50.0, 1.0, UndecidedFlowsSystem())
np.testing.assert_allclose(_final(above), [20.0, 50.0, 30.0], rtol=1e-4)
assert math.isclose(above.get_values('population.critical_size')[-1], 70.0, rel_tol=1e-6, abs_tol=1e-12)
below = _run_seeded(UndecidedFlowsSystem(n_agents=50.0).prepare().system_, 50.0, 1.0)
against, support, undecided = _final(below)
assert undecided < 1e-3
assert math.isclose(against + support, 50.0, rel_tol=1e-6, abs_tol=1e-12)
