"""
# Prostate cancer with an androgen cell quota

During each therapy period the serum androgen falls, the cells use up their androgen quota and shrink, and the PSA
falls. Off therapy the quotas refill and the tumour and the PSA regrow.
"""

# %%
# The example builds `ProstateCellQuotaSystem`: 15 billion androgen-dependent cells under therapy for 250 days every 500
# days. The observer saves every second frame with the default blueprint, whose primary view is the time series of the
# cells, the quotas, the PSA, and the androgen.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hill, pulse_train
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class CellQuotaProstateElement(Element):
    """Prostate cancer cells that follow their androgen cell quota.

    The growth and the mutation of the cells follow the quota, and the cells release PSA.

    The cells grow at the Droop rate `rm (1 - q_i / Q_i)`, die at `d_i`, and switch from dependent to independent at
    `mx1 m501^n / (Q1^n + m501^n)` and back at `mx2 Q2^n / (Q2^n + m502^n)`. The quotas follow
    `dQ_i/dt = vm (qm - Q_i) / (qm - q_i) U / (U + v50) - rm (Q_i - q_i) - d3 Q_i`, and the serum PSA
    `dP/dt = r0 (AD + AI) + r1 AD Q1^theta / (Q1^theta + rho1^theta) + r2 AI Q2^theta / (Q2^theta + rho2^theta)
    - du P`. The serum androgen relaxes at the rate `du1` to `Umin` during the `width` days of therapy that open
    every `period` days and to `U0` otherwise.

    The element holds the states and has no laws of its own. The interactions of `ProstateCellQuotaSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial number of androgen-dependent cells.

        AI:
            The initial number of androgen-independent cells.

        Q1:
            The initial cell quota of the dependent cells.

        Q2:
            The initial cell quota of the independent cells.

        P:
            The initial serum PSA.

        U:
            The initial serum androgen.
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
        AI: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        Q1: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        Q2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        P: Annotated[float, RealSet.closed_open(0, oo)] = 3.4,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AI = AI
        self.Q1 = Q1
        self.Q2 = Q2
        self.P = P
        self.U = U


class ProstateCellQuotaSystem(BaseSystem):
    """The Portz cell-quota system of prostate cancer.

    The cells grow on their internal androgen.

    The androgen-dependent and independent cells grow at the Droop rate `rm (1 - q_i / Q_i)` of their cell quotas, which
    take up serum androgen, and the PSA they release follows the quotas. A deprived dependent cell turns independent
    faster, and an independent cell full of androgen turns back. The serum androgen follows the exponential relaxation
    of the book's equation 7.18 between the normal level `U0` and `Umin`, with therapy during the first `width` days of
    every `period`. The book gives neither the steepness `n` of the mutation rates nor `theta` of the PSA production,
    nor the serum levels, their relaxation rate, and the schedule, so these defaults are chosen, and the other defaults
    lie within the book's ranges. Cells are in billions, quotas in nM, PSA in ng/mL, and time in days. The PSA starts
    near its value for the initial quotas. The system has the cells `tumour.AD` and `tumour.AI`, the quotas `tumour.Q1`
    and `tumour.Q2`, the PSA `tumour.P`, and the androgen `tumour.U`.

    Args:
        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        rm:
            The maximum proliferation rate.

        q1:
            The minimum quota of the dependent cells.

        q2:
            The minimum quota of the independent cells.

        d1:
            The death rate of the dependent cells.

        d2:
            The death rate of the independent cells.

        r0:
            The baseline PSA production per cell.

        r1:
            The androgen-driven PSA production per dependent cell.

        r2:
            The androgen-driven PSA production per independent cell.

        n:
            The steepness of the mutation rates.

        theta:
            The steepness of the PSA production.

        U0:
            The normal serum androgen.

        Umin:
            The serum androgen under therapy.

        du1:
            The rate at which the serum androgen relaxes.

        period:
            The time between the starts of therapy periods.

        width:
            The duration of a therapy period.

        d3:
            The degradation rate of the quota.

        qm:
            The maximum quota.

        vm:
            The maximum uptake rate of androgen.

        v50:
            The serum androgen at which the uptake is half way.

        mx1:
            The maximum mutation rate from dependent to independent.

        mx2:
            The maximum mutation rate from independent to dependent.

        m501:
            The quota at which the mutation to independence is half way.

        m502:
            The quota at which the mutation back to dependence is half way.

        rho1:
            The quota at which the PSA production of the dependent cells is half way.

        rho2:
            The quota at which the PSA production of the independent cells is half way.

        du:
            The clearance rate of the PSA.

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
        - Portz, Kuang, and Nagy 2012
    """

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'cell quota', 'intermittent')

    def __init__(
        self,
        *,
        AD: float = 15.0,
        AI: float = 0.0,
        rm: float = 0.025,
        q1: float = 0.3,
        q2: float = 0.15,
        d1: float = 0.015,
        d2: float = 0.015,
        r0: float = 0.01,
        r1: float = 0.15,
        r2: float = 0.15,
        n: float = 3.0,
        theta: float = 3.0,
        U0: float = 15.0,
        Umin: float = 0.5,
        du1: float = 0.08,
        period: float = 500.0,
        width: float = 250.0,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.09,
        qm: Annotated[float, RealSet.open(0, oo)] = 5.0,
        vm: Annotated[float, RealSet.closed_open(0, oo)] = 0.275,
        v50: Annotated[float, RealSet.open(0, oo)] = 4.0,
        mx1: Annotated[float, RealSet.closed_open(0, oo)] = 0.00015,
        mx2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        m501: Annotated[float, RealSet.open(0, oo)] = 0.08,
        m502: Annotated[float, RealSet.open(0, oo)] = 1.7,
        rho1: Annotated[float, RealSet.open(0, oo)] = 1.3,
        rho2: Annotated[float, RealSet.open(0, oo)] = 1.1,
        du: Annotated[float, RealSet.closed_open(0, oo)] = 0.08,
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
        self.rm = rm
        self.q1 = q1
        self.q2 = q2
        self.d1 = d1
        self.d2 = d2
        self.r0 = r0
        self.r1 = r1
        self.r2 = r2
        self.n = n
        self.theta = theta
        self.U0 = U0
        self.Umin = Umin
        self.du1 = du1
        self.period = period
        self.width = width
        self.d3 = d3
        self.qm = qm
        self.vm = vm
        self.v50 = v50
        self.mx1 = mx1
        self.mx2 = mx2
        self.m501 = m501
        self.m502 = m502
        self.rho1 = rho1
        self.rho2 = rho2
        self.du = du

    @staticmethod
    def _get_quota_uptake(rates: SimpleNamespace, U: Expression, Q: Expression, q: Expression) -> Expression:
        """Return the uptake of androgen into a quota.

        The uptake slows as the quota fills, at the rates `vm`, `qm`, and `v50` that `rates` holds.
        """
        uptake: Expression = rates.vm * (rates.qm - Q) / (rates.qm - q) * U / (U + rates.v50)
        return uptake

    def _build_system(self) -> System:
        """Return the system of the Portz cell-quota system of prostate cancer.

        The dependent growth holds `rm` and `q1`, the independent growth `q2`, the change to independent cells the
        exponent `n`, and the dependent uptake the uptake rates, which the other interactions read as
        `s.<label>.<name>`.
        """
        tumour = CellQuotaProstateElement(
            'tumour',
            AD=self.AD,
            AI=self.AI,
            U=self.U0,
        )
        interactions = [
            Interaction(
                'dependent_growth',
                roles={'target': 'tumour'},
                constants={'rm': self.rm, 'q1': self.q1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AD'),
                        rate=s.get_value('rm')
                        * (1 - s.get_value('q1') / s.get_value('tumour.Q1'))
                        * s.get_value('tumour.AD'),
                    ),
                ],
            ),
            ReactionInteraction(
                'dependent_death',
                target='tumour',
                reactants={'AD': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'to_independent',
                target='tumour',
                reactants={'AD': 1},
                products={'AI': 1},
                constants={'mx1': self.mx1, 'm501': self.m501, 'n': self.n},
                propensity=lambda s: s.mx1 * (1 - hill(s.target.Q1, s.m501, s.n)) * s.target.AD,
            ),
            ReactionInteraction(
                'to_dependent',
                target='tumour',
                reactants={'AI': 1},
                products={'AD': 1},
                constants={'mx2': self.mx2, 'm502': self.m502},
                propensity=lambda s: s.mx2 * hill(s.target.Q2, s.m502, s.to_independent.n) * s.target.AI,
            ),
            Interaction(
                'independent_growth',
                roles={'target': 'tumour'},
                constants={'q2': self.q2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AI'),
                        rate=s.get_value('dependent_growth').rm
                        * (1 - s.get_value('q2') / s.get_value('tumour.Q2'))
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
                'dependent_uptake',
                roles={'target': 'tumour'},
                constants={'vm': self.vm, 'qm': self.qm, 'v50': self.v50},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.target.Q1,
                        rate=self._get_quota_uptake(s, s.target.U, s.target.Q1, s.dependent_growth.q1),
                    ),
                ],
            ),
            Interaction(
                'dependent_use',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.Q1'),
                        rate=-s.get_value('dependent_growth').rm
                        * (s.get_value('tumour.Q1') - s.get_value('dependent_growth').q1),
                    ),
                ],
            ),
            Interaction(
                'degradation',
                roles={'target': 'tumour'},
                constants={'d3': self.d3},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('tumour.Q1'), rate=-s.get_value('d3') * s.get_value('tumour.Q1')),
                    DynamicLaw(target=s.get_value('tumour.Q2'), rate=-s.get_value('d3') * s.get_value('tumour.Q2')),
                ],
            ),
            Interaction(
                'independent_uptake',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.Q2'),
                        rate=self._get_quota_uptake(
                            s.get_value('dependent_uptake'),
                            s.get_value('tumour.U'),
                            s.get_value('tumour.Q2'),
                            s.get_value('independent_growth').q2,
                        ),
                    ),
                ],
            ),
            Interaction(
                'independent_use',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.Q2'),
                        rate=-s.get_value('dependent_growth').rm
                        * (s.get_value('tumour.Q2') - s.get_value('independent_growth').q2),
                    ),
                ],
            ),
            Interaction(
                'psa_leak',
                roles={'target': 'tumour'},
                constants={'r0': self.r0},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.P'),
                        rate=s.get_value('r0') * (s.get_value('tumour.AD') + s.get_value('tumour.AI')),
                    ),
                ],
            ),
            Interaction(
                'psa_production',
                roles={'target': 'tumour'},
                constants={'r1': self.r1, 'rho1': self.rho1, 'theta': self.theta, 'r2': self.r2, 'rho2': self.rho2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.P'),
                        rate=s.get_value('r1')
                        * s.get_value('tumour.AD')
                        * hill(s.get_value('tumour.Q1'), s.get_value('rho1'), s.get_value('theta'))
                        + s.get_value('r2')
                        * s.get_value('tumour.AI')
                        * hill(s.get_value('tumour.Q2'), s.get_value('rho2'), s.get_value('theta')),
                    ),
                ],
            ),
            ReactionInteraction(
                'psa_clearance',
                target='tumour',
                reactants={'P': 1},
                k=self.du,
            ),
            Interaction(
                'androgen',
                roles={'target': 'tumour'},
                constants={
                    'Umin': self.Umin,
                    'period': self.period,
                    'width': self.width,
                    'du1': self.du1,
                    'U0': self.U0,
                },
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.U'),
                        rate=s.get_value('du1')
                        * (
                            s.get_value('U0')
                            - (s.get_value('U0') - s.get_value('Umin'))
                            * pulse_train(s.get_value('time'), s.get_value('period'), s.get_value('width'))
                            - s.get_value('tumour.U')
                        ),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'prostate_cell_quota'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = ProstateCellQuotaSystem().prepare().simulate(horizon=np.arange(301) * 5, observers=[observer])

# %%
# Quotas set the growth
# ---------------------
# The dependent cells grow at `rm (1 - q1 / Q1)`, so they shrink whenever the quota falls below
# `rm q1 / (rm - d1) = 0.75` nM and grow above it. The growth rate should change sign with the therapy, and the PSA
# should follow the cells.

times = trajectory.times
fig, (quota, cells) = plt.subplots(1, 2, figsize=(10, 4))
quota.plot(times, trajectory.get_values('tumour.Q1'), label='dependent cells Q1')
quota.plot(times, trajectory.get_values('tumour.Q2'), label='independent cells Q2')
quota.axhline(0.025 * 0.3 / (0.025 - 0.015), color='black', linestyle='--', label='no net growth of AD')
quota.set_xlabel('time (days)')
quota.set_ylabel('cell quota (nM)')
quota.set_title('The quotas follow the androgen')
quota.legend()
cells.plot(times, trajectory.get_values('tumour.AD'), label='dependent cells (billions)')
cells.plot(times, trajectory.get_values('tumour.P'), label='serum PSA (ng/mL)')
cells.set_xlabel('time (days)')
cells.set_title('Cells and PSA fall during therapy')
cells.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# Without therapy each cell quota settles at the equilibrium of its linear balance.

PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-10, atol=1e-12)


def _run_seeded(system, until, dt, solver=PRECISE):
    """Return the trajectory of a system integrated tightly with a fixed seed."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=solver, random_state=0).prepare().simulate(horizon)


check_system(ProstateCellQuotaSystem())
run = _run_seeded(ProstateCellQuotaSystem(width=0.0), until=300.0, dt=5.0)
uptake = 0.275 * 15.0 / (15.0 + 4.0)
for name, q in (('tumour.Q1', 0.3), ('tumour.Q2', 0.15)):
    equilibrium = (uptake * 5.0 / (5.0 - q) + 0.025 * q) / (uptake / (5.0 - q) + 0.025 + 0.09)
    assert abs(run.get_values(name)[-1] / equilibrium - 1) < 1e-6
