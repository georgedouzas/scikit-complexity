"""
# Intermittent androgen suppression switched by PSA

The therapy starts when the PSA rises through 15 ng/mL and stops when it falls through 10 ng/mL, so the PSA cycles
between the two thresholds.
"""

# %%
# The example builds `IdetaIntermittentAndrogenSystem`: five androgen-dependent cells at the normal androgen of 30
# nmol/L. The observer saves every third frame with the default blueprint, whose primary view is the time series of the
# cells, the androgen, and the therapy.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.oncology_therapy import get_therapy_switches
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class IntermittentSuppressionElement(Element):
    """Prostate cancer cells under androgen suppression switched by PSA.

    PSA thresholds switch the suppression on and off.

    The dependent cells follow `dAD/dt = r1 (k1 + (1 - k1) U / (U + k2)) AD - d1 (k3 + (1 - k3) U / (U + k4)) AD
    - m1 (1 - U / U0) AD`, the independent cells `dAI/dt = m1 (1 - U / U0) AD + r2 (1 - U / U0) AI - d2 AI`, and
    the serum androgen `du/dt = -du (U - U0) - U0 du u`. The therapy `u` turns 1 when the PSA `x1 AD + x2 AI` rises
    through `h1` and 0 when it falls through `h0`.

    The element holds the states and has no laws of its own. The interactions of
    `IdetaIntermittentAndrogenSystem` hold the constants.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial number of androgen-dependent cells.

        AI:
            The initial number of androgen-independent cells.

        U:
            The initial serum androgen concentration.

        u:
            The initial therapy, 1 on and 0 off.
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        AI: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
        u: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AI = AI
        self.U = U
        self.u = u


class IdetaIntermittentAndrogenSystem(BaseSystem):
    """The Ideta system of intermittent androgen suppression.

    PSA thresholds switch the suppression on and off.

    The therapy starts when the serum PSA, the number of cancer cells, rises through `h1` and stops when it falls
    through `h0`. The androgen follows with the delay `1 / du`, so the dependent cells shrink during therapy and regrow
    after it, and the PSA cycles between the thresholds while the independent cells stay few. Cells are counted, the PSA
    is in ng/mL, the androgen in nmol/L, starting at its normal level `U0` within the book's 8 to 35, and time is in
    days. The system has the cells `tumour.AD` and `tumour.AI`, the androgen `tumour.U`, the therapy `tumour.u`, and the
    switches as `on` and `off` events.

    Args:
        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        r1:
            The growth rate of the dependent cells.

        r2:
            The growth rate of the independent cells.

        d1:
            The death rate of the dependent cells.

        d2:
            The death rate of the independent cells.

        m1:
            The maximum rate at which dependent cells turn independent.

        k1:
            The growth of the dependent cells without androgen, relative to `r1`.

        k2:
            The androgen at which the growth of the dependent cells is half way.

        k3:
            The death of the dependent cells without androgen, relative to `d1`.

        k4:
            The androgen at which the death of the dependent cells is half way.

        U0:
            The normal androgen concentration.

        du:
            The elimination rate of the androgen.

        h0:
            The PSA below which the therapy stops.

        h1:
            The PSA above which the therapy starts.

        x1:
            The PSA per dependent cell.

        x2:
            The PSA per independent cell.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Ideta et al. 2008
    """

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'events', 'intermittent')

    def __init__(
        self,
        *,
        AD: float = 5.0,
        AI: float = 0.0,
        r1: float = 0.0204,
        r2: float = 0.0242,
        d1: float = 0.0076,
        d2: float = 0.0168,
        m1: float = 5e-05,
        k1: float = 0.0,
        k2: float = 2.0,
        k3: float = 8.0,
        k4: float = 0.5,
        U0: float = 30.0,
        du: float = 0.08,
        h0: float = 10.0,
        h1: float = 15.0,
        x1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        x2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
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
        self.AD = AD
        self.AI = AI
        self.r1 = r1
        self.r2 = r2
        self.d1 = d1
        self.d2 = d2
        self.m1 = m1
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.k4 = k4
        self.U0 = U0
        self.du = du
        self.h0 = h0
        self.h1 = h1
        self.x1 = x1
        self.x2 = x2

    def _build_system(self) -> System:
        """Return the system of the Ideta system of intermittent androgen suppression."""
        tumour = IntermittentSuppressionElement(
            'tumour',
            AD=self.AD,
            AI=self.AI,
            U=self.U0,
        )
        switches = get_therapy_switches(
            lambda s: s.get_value('x1') * s.get_value('tumour.AD') + s.get_value('x2') * s.get_value('tumour.AI'),
            self.h0,
            self.h1,
            {'x1': self.x1, 'x2': self.x2},
        )
        interactions = [
            Interaction(
                'dependent_growth',
                constants={'r1': self.r1, 'k1': self.k1, 'k2': self.k2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AD'),
                        rate=s.get_value('r1')
                        * (
                            s.get_value('k1')
                            + (1 - s.get_value('k1'))
                            * s.get_value('tumour.U')
                            / (s.get_value('tumour.U') + s.get_value('k2'))
                        )
                        * s.get_value('tumour.AD'),
                    ),
                ],
            ),
            ReactionInteraction(
                'dependent_death',
                target='tumour',
                reactants={'AD': 1},
                constants={'d1': self.d1, 'k3': self.k3, 'k4': self.k4},
                propensity=lambda s: s.get_value('d1')
                * (
                    s.get_value('k3')
                    + (1 - s.get_value('k3')) * s.get_value('tumour.U') / (s.get_value('tumour.U') + s.get_value('k4'))
                )
                * s.get_value('tumour.AD'),
            ),
            ReactionInteraction(
                'mutation',
                target='tumour',
                reactants={'AD': 1},
                products={'AI': 1},
                constants={'m1': self.m1},
                propensity=lambda s: s.get_value('m1')
                * (1 - s.get_value('tumour.U') / s.get_value('androgen_production.U0'))
                * s.get_value('tumour.AD'),
            ),
            Interaction(
                'independent_growth',
                constants={'r2': self.r2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AI'),
                        rate=s.get_value('r2')
                        * (1 - s.get_value('tumour.U') / s.get_value('androgen_production.U0'))
                        * s.get_value('tumour.AI'),
                    ),
                ],
            ),
            ReactionInteraction(
                'independent_death',
                target='tumour',
                reactants={'AI': 1},
                k=self.d2,
            ),
            Interaction(
                'androgen_production',
                constants={'du': self.du, 'U0': self.U0},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.U'),
                        rate=-s.get_value('du') * (s.get_value('tumour.U') - s.get_value('U0')),
                    ),
                ],
            ),
            Interaction(
                'suppression',
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.U'),
                        rate=-s.get_value('androgen_production.U0')
                        * s.get_value('androgen_production.du')
                        * s.get_value('tumour.u'),
                    ),
                ],
            ),
            *switches,
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'ideta_intermittent_androgen'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = IdetaIntermittentAndrogenSystem().prepare().simulate(horizon=np.arange(601.0), observers=[observer])

# %%
# Switching at the thresholds
# ---------------------------
# Every `on` event happens with the PSA at the upper threshold and every `off` event at the lower one. The androgen
# follows the therapy with a delay of about `1 / du = 12.5` days, so the PSA overshoots the thresholds a little before
# it turns.

times, psa = trajectory.times, trajectory.get_values('tumour.AD') + trajectory.get_values('tumour.AI')
fig, (level, androgen) = plt.subplots(1, 2, figsize=(10, 4))
level.plot(times, psa, label='PSA')
level.axhline(15.0, color='black', linestyle='--', label='upper threshold')
level.axhline(10.0, color='grey', linestyle='--', label='lower threshold')
for event in trajectory.events:
    level.axvline(event.time, color='red' if event.label == 'on' else 'green', alpha=0.3)
level.set_xlabel('time (days)')
level.set_ylabel('PSA (ng/mL)')
level.set_title('Therapy on (red) and off (green)')
level.legend()
androgen.plot(times, trajectory.get_values('tumour.U'))
androgen.set_xlabel('time (days)')
androgen.set_ylabel('serum androgen (nmol/L)')
androgen.set_title('The androgen falls during therapy')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The therapy starts above the upper PSA threshold and stops below the lower one, at the thresholds, and the PSA
# cycles between them.

PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-10, atol=1e-12)


def _run_seeded(system, until, dt, solver=PRECISE):
    """Return the trajectory of a system integrated tightly with a fixed seed."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=solver, random_state=0).prepare().simulate(horizon)


check_system(IdetaIntermittentAndrogenSystem())
h0, h1 = 10.0, 15.0
run = _run_seeded(IdetaIntermittentAndrogenSystem(h0=h0, h1=h1), until=600.0, dt=1.0)
names = list(run.problem.states.names)
psa = run.get_values('tumour.AD') + run.get_values('tumour.AI')
labels = [event.label for event in run.events]
assert len(labels) >= 8
assert labels == ['on', 'off'] * (len(labels) // 2) + ['on'] * (len(labels) % 2)
for event in run.events:
    before = event.before[names.index('tumour.AD')] + event.before[names.index('tumour.AI')]
    assert abs(before - (h1 if event.label == 'on' else h0)) < 1e-6
    assert event.after[names.index('tumour.u')] == (1.0 if event.label == 'on' else 0.0)
times = run.times
cycling = psa[times > run.events[0].time]
assert cycling.min() > h0 - 1.0
assert cycling.max() < h1 + 3.0
for on, off in zip(run.events[::2], run.events[1::2], strict=False):
    assert np.all(run.get_values('tumour.u')[(times > on.time) & (times < off.time)] == 1.0)
