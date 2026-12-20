"""
# Catalyst pellet

The surface of a catalyst pellet has two stable states: a reacting state, where the reaction keeps the surface
concentration low, and an inhibited state, where the adsorbed reactant blocks the reaction. Started at the bulk
concentration, the surface settles in the inhibited state.
"""

# %%
# The example builds `CatalystPelletSystem` with the mass transfer `h = 0.1`, the rate `k = 10`, and the adsorption
# constant `K = 20`, starting at the bulk concentration `c = 1`. The default blueprint shows the surface concentration
# in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.chemistry.kinetics import MassExchangeInteraction
from shared.general.dynamics import RelaxationInteraction
from shared.general.reactions import ReactionInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class CatalystPelletElement(Element):
    """Catalyst pellet, the concentration `c` of the reactant at its surface.

    The concentration is relative to the bulk.

    The mass transfer and the surface reaction of `CatalystPelletSystem` change the concentration and hold their
    constants.

    Args:
        label:
            The label of the pellet.

        c:
            The initial surface concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.c = c


class CatalystPelletSystem(BaseSystem):
    """The surface concentration of a catalyst pellet.

    It is bistable through Langmuir-Hinshelwood kinetics.

    The concentration at the surface, relative to the bulk, follows `dc/dt = h (1 - c) - k c / (1 + K c)^2`, where
    mass transfer from the bulk balances a reaction that the adsorbed reactant inhibits. For the default parameters a
    reacting state of low concentration and an inhibited state of high concentration are both stable. The
    concentration is `pellet.c`.

    Args:
        c:
            The initial surface concentration.

        h:
            The coefficient of mass transfer from the bulk.

        k:
            The rate constant of the surface reaction.

        K:
            The adsorption constant, which sets the inhibition.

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
        - Trzaska 2023
        - Aris 1975
    """

    _topics = ('ode', 'catalysis', 'bistability', 'Langmuir-Hinshelwood')

    def __init__(
        self,
        *,
        c: float = 1.0,
        h: float = 0.1,
        k: float = 10.0,
        K: float = 20.0,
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
        self.c = c
        self.h = h
        self.k = k
        self.K = K

    @staticmethod
    def _get_surface_reaction(s: SimpleNamespace) -> Expression:
        """Return the Langmuir-Hinshelwood propensity `k c / (1 + K c)^2`.

        It is the propensity of the reaction at the surface of a pellet.
        """
        pellet = s.reactants[0]
        return s.k * pellet.c / (1 + s.K * pellet.c) ** 2

    @staticmethod
    def _get_transfer_time(s: SimpleNamespace) -> Expression:
        """Return the time `1 / h` of the mass transfer to the surface of a pellet.

        The transfer is from the bulk.
        """
        return 1 / s.h

    def _build_system(self) -> System:
        """Return the pellet, the mass transfer, and the reaction at the surface.

        The mass transfer is from the bulk.
        """
        return System(
            self.label,
            elements=[CatalystPelletElement('pellet', c=self.c)],
            interactions=[
                MassExchangeInteraction(
                    'transfer',
                    target='pellet',
                    state='c',
                    goal=1.0,
                    time=self._get_transfer_time,
                    params={'h': self.h},
                ),
                ReactionInteraction(
                    'reaction',
                    reactants={('pellet', 'c'): 1},
                    k=self.k,
                    propensity=self._get_surface_reaction,
                    params={'K': self.K},
                ),
            ],
        )


SYSTEM = 'catalyst_pellet'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = CatalystPelletSystem().prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# Bistability
# -----------
# The steady states are the roots of `h (1 - c) (1 + K c)^2 - k c = 0`. The outer two are stable and the middle one
# unstable, so runs started on either side of the middle root should end in different states.

h, k, K = 0.1, 10.0, 20.0
roots = np.sort(np.roots(np.polysub(np.polymul([-h, h], np.polymul([K, 1.0], [K, 1.0])), [k, 0.0])).real)
grid = np.linspace(0.0, 1.0, 400)
fig, (rate, runs) = plt.subplots(1, 2, figsize=(10, 4))
rate.plot(grid, h * (1 - grid) - k * grid / (1 + K * grid) ** 2)
rate.axhline(0.0, color='gray', linewidth=0.8)
rate.plot(roots[[0, 2]], [0, 0], 'o', color='black', label='stable')
rate.plot(roots[1], 0, 'o', color='white', markeredgecolor='black', label='unstable')
rate.set_xlabel('surface concentration c')
rate.set_ylabel('dc/dt')
rate.set_title('Three steady states')
rate.legend()
for c0 in np.linspace(0.02, 1.0, 21):
    run = CatalystPelletSystem(c=c0).prepare().simulate(horizon=np.arange(201) * 0.5)
    runs.plot(run.times, run.get_values('pellet.c'), color='C1' if c0 > roots[1] else 'C0', linewidth=0.8)
runs.plot(trajectory.times, trajectory.get_values('pellet.c'), color='black', linewidth=2)
for root in roots:
    runs.axhline(root, color='gray', linestyle='--', linewidth=0.8)
runs.set_xlabel('time')
runs.set_ylabel('surface concentration c')
runs.set_title('Runs split at the unstable state')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the pellet settles on a reacting or an inhibited steady
# state by its start, its constants are parameters of the transfer and the reaction, and the mass exchange it shares
# with the other reactors is the general relaxation, following a moving goal and reading its parameters by name.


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


check_system(CatalystPelletSystem())

reacting = _run(CatalystPelletSystem(c=0.0), until=200.0, dt=10.0)
inhibited = _run(CatalystPelletSystem(c=1.0), until=200.0, dt=10.0)
for run in (reacting, inhibited):
    c = run.get_values('pellet.c')[-1]
    assert abs(0.1 * (1 - c) - 10.0 * c / (1 + 20.0 * c) ** 2) < 1e-6
assert reacting.get_values('pellet.c')[-1] < 0.05
assert inhibited.get_values('pellet.c')[-1] > 0.5

built = CatalystPelletSystem(h=0.2, k=5.0, K=10.0).prepare().system_
params = built.get_params()
assert (params['transfer__h'], params['reaction__k'], params['reaction__K']) == (0.2, 5.0, 10.0)
assert 'pellet__k' not in params
unreacted = built.set_params(reaction__k=0.0).prepare().simulate(horizon=_horizon(100, 100))
assert np.isclose(unreacted.get_values('pellet.c')[-1], 1.0, atol=1e-3)

following = System(
    elements=[Element('cell', values={'x': 0.0})],
    interactions=[MassExchangeInteraction('relaxation', target='cell', goal=lambda s: s.t, time=2.0)],
    solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
)
run = following.prepare().simulate(horizon=_horizon(3, 0.5))
expected = run.times - 2.0 * (1 - np.exp(-run.times / 2.0))
np.testing.assert_allclose(run.get_values('cell.x'), expected, rtol=1e-7, atol=1e-9)

with expect_error(ValidationError, 'goal'):
    MassExchangeInteraction('relaxation', target='cell', goal='zero').prepare()

relaxation = MassExchangeInteraction('relaxation', target='cell', goal=1.0, time=lambda s: 1 / s.F, params={'F': 2.0})
exchange = System(elements=[Element('cell', values={'x': 0.0})], interactions=[relaxation])
assert exchange.get_params()['relaxation__F'] == 2.0
run = exchange.set_params(relaxation__F=4.0).prepare().simulate(horizon=_horizon(0.5, 0.5))
assert np.isclose(run.get_values('cell.x')[-1], 1 - np.exp(-2.0), rtol=1e-3)

assert issubclass(MassExchangeInteraction, RelaxationInteraction)
stock = System(
    elements=[Element('stock', values={'x': 0.0})],
    interactions=[MassExchangeInteraction('relax', target='stock', goal=2.0, time=1.0)],
)
dotted = sweep(stock, [{'relax.goal': 2.0}, {'relax.goal': 4.0}], horizon=np.arange(3) * 0.5)['score_stock.x']
nested = sweep(stock, [{'relax__goal': 2.0}, {'relax__goal': 4.0}], horizon=np.arange(3) * 0.5)['score_stock.x']
np.testing.assert_allclose(dotted, nested)
assert np.allclose(dotted[1], 2 * dotted[0], rtol=1e-6, atol=1e-12)
