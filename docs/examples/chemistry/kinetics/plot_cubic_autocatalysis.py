"""
# Cubic autocatalysis

In a continuously fed reactor, the autocatalyst `B` either takes hold and keeps the reaction going, or is washed out.
Started with enough `B`, the reactor settles in the reacting state, where the reactant `A` stays low.
"""

# %%
# The example builds `CubicAutocatalysisSystem` with the feed rate `F = 0.04` and the decay rate `k = 0.05`, for which
# the washout state and a reacting state are both stable, and starts at `a = b = 0.5`. The default blueprint shows both
# concentrations in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.chemistry.kinetics import CubicAutocatalysisInteraction, MassExchangeInteraction
from shared.general.reactions import ReactionInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class CubicAutocatalysisElement(Element):
    """Continuously fed reactor of cubic autocatalysis.

    It holds the concentrations of the reactant `a` and the autocatalyst `b`.

    The reactions and the flows of `CubicAutocatalysisSystem` change the concentrations. The feed holds the feed rate
    `F`, which the outflow reads, and the decay holds the decay rate `k`.

    Args:
        label:
            The label of the reactor.

        a:
            The initial concentration of the reactant.

        b:
            The initial concentration of the autocatalyst.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.a = a
        self.b = b


class CubicAutocatalysisSystem(BaseSystem):
    """Cubic autocatalysis `A + 2B -> 3B` with the decay `B -> C`.

    It runs in a continuously fed reactor.

    The flow through the reactor relaxes the reactant to its feed concentration 1 and washes out the autocatalyst at
    the rate `F`, so the dimensionless concentrations follow `da/dt = -a b^2 + F (1 - a)` and
    `db/dt = a b^2 - (F + k) b`. The washout state `(1, 0)` is always stable, and a reacting state coexists with it
    when `F + k < sqrt(F) / 2`. The concentrations are `reactor.a` and `reactor.b`.

    Args:
        a:
            The initial concentration of the reactant.

        b:
            The initial concentration of the autocatalyst.

        F:
            The feed rate, the inverse residence time.

        k:
            The decay rate of the autocatalyst.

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
        - Gray and Scott 1983
        - Trzaska 2023
    """

    _topics = ('ode', 'autocatalysis', 'bistability', 'reactor')

    def __init__(
        self,
        *,
        a: float = 0.5,
        b: float = 0.5,
        F: float = 0.04,
        k: float = 0.05,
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
        self.a = a
        self.b = b
        self.F = F
        self.k = k

    @staticmethod
    def _get_residence(s: SimpleNamespace) -> Expression:
        """Return the residence time `1 / F` of the continuously fed reactor."""
        return 1 / s.F

    @staticmethod
    def _get_outflow_residence(s: SimpleNamespace) -> Expression:
        """Return the residence time `1 / F` of the reactor, at the feed rate of the feed."""
        return 1 / s.feed.F

    def _build_system(self) -> System:
        """Return the reactor, the autocatalysis, the decay, and the flows.

        The flows run through the reactor.
        """
        return System(
            self.label,
            elements=[CubicAutocatalysisElement('reactor', a=self.a, b=self.b)],
            interactions=[
                CubicAutocatalysisInteraction('autocatalysis', target='reactor', substrate='a', autocatalyst='b'),
                ReactionInteraction('decay', target='reactor', reactants={'b': 1}, k=self.k),
                MassExchangeInteraction(
                    'feed',
                    target='reactor',
                    state='a',
                    goal=1.0,
                    time=self._get_residence,
                    params={'F': self.F},
                ),
                MassExchangeInteraction(
                    'outflow',
                    target='reactor',
                    state='b',
                    goal=0.0,
                    time=self._get_outflow_residence,
                ),
            ],
        )


SYSTEM = 'cubic_autocatalysis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = CubicAutocatalysisSystem().prepare().simulate(horizon=np.arange(501), observers=[observer])

# %%
# Two basins of attraction
# ------------------------
# The steady states are the washout `(1, 0)` and the roots of `(F + k) b^2 - F b + F (F + k) = 0` with
# `a = (F + k) / b`: the larger root is a stable reacting state and the smaller one a saddle. Runs from a grid of
# initial states should end in one of the two stable states, split by the separatrix through the saddle.

F, k = 0.04, 0.05
roots = np.roots([F + k, -F, F * (F + k)])
fig, ax = plt.subplots(figsize=(6, 5))
for a0 in np.linspace(0.05, 1.0, 6):
    for b0 in np.linspace(0.05, 1.0, 6):
        run = CubicAutocatalysisSystem(a=a0, b=b0, F=F, k=k).prepare().simulate(horizon=np.arange(401) * 2.0)
        reacting = run.get_values('reactor.b')[-1] > 0.1
        ax.plot(
            run.get_values('reactor.a'),
            run.get_values('reactor.b'),
            color='C1' if reacting else 'C0',
            linewidth=0.7,
            alpha=0.7,
        )
ax.plot(1.0, 0.0, 'o', color='C0', markersize=10, label='washout (stable)')
ax.plot((F + k) / roots.max(), roots.max(), 'o', color='C1', markersize=10, label='reacting (stable)')
ax.plot((F + k) / roots.min(), roots.min(), 'x', color='black', markersize=10, label='saddle')
ax.set_xlabel('reactant a')
ax.set_ylabel('autocatalyst b')
ax.set_title('Initial states split between two steady states')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, settles on the washout or the reacting state by its
# start, and holds its rates on the feed and the decay. The shared cubic autocatalysis follows its mass action in a
# reactor and at every site of a field.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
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


def _run(system, until, dt, *, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given, seeded if it takes a seed."""
    prepared = system.prepare() if solver is None else system.set_params(solver=solver).prepare()
    return _configured(prepared, random_state=0).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(CubicAutocatalysisSystem())

washout = _run(CubicAutocatalysisSystem(a=1.0, b=0.05), until=500.0, dt=5.0)
reacting = _run(CubicAutocatalysisSystem(a=0.5, b=0.5), until=500.0, dt=5.0)
assert washout.get_values('reactor.b')[-1] < 1e-3
assert np.isclose(reacting.get_values('reactor.a')[-1], (1 - np.sqrt(1 - 4 * 0.09**2 / 0.04)) / 2, atol=1e-3)

built = CubicAutocatalysisSystem(F=0.03, k=0.06).prepare().system_
params = built.get_params()
assert (params['feed__F'], params['decay__k']) == (0.03, 0.06)
reactor = CubicAutocatalysisSystem(a=0.5, b=0.5).prepare().system_
flushed = reactor.set_params(feed__F=0.5).prepare().simulate(horizon=_horizon(200, 200))
assert flushed.get_values('reactor.b')[-1] < 1e-3
washed = built.set_params(decay__k=1.0).prepare().simulate(horizon=_horizon(200, 200))
assert washed.get_values('reactor.b')[-1] < 1e-3

reaction = CubicAutocatalysisInteraction('autocatalysis', target='reactor', substrate='v', autocatalyst='u', k=0.5)
reactor = Element('reactor', values={'u': 1.0, 'v': 1.0})
states = System(elements=[reactor], interactions=[reaction]).prepare().simulate(horizon=_horizon(0.0001, 0.0001)).states
np.testing.assert_allclose((states[-1] - states[0]) / 1e-4, [0.5, -0.5], rtol=1e-2)
np.testing.assert_allclose(states.sum(axis=1), 2.0)

values = {'u': np.array([0.0, 1.0, 2.0]), 'v': 1.0}
cells = Element('cells', values=values, space=LatticeSpace((3,)))
reaction = CubicAutocatalysisInteraction('autocatalysis', target='cells', substrate='v', autocatalyst='u')
sites = System(elements=[cells], interactions=[reaction]).prepare().simulate(horizon=_horizon(0.0001, 0.0001))
change = (sites.get_lattice('cells.v')[-1] - 1.0) / 1e-4
np.testing.assert_allclose(change, -values['u'] ** 2, rtol=1e-3, atol=1e-9)
