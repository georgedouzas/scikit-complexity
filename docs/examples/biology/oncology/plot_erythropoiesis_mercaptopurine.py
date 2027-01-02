"""
# Red cells under 6-mercaptopurine

From the healthy steady state, a constant level of 6-mercaptopurine makes the mean red-cell volume rise and the mature
red cells and the quiescent cells fall, all settling over a few years at new steady values.
"""

# %%
# The example builds `ErythropoiesisMercaptopurineSystem` with a drug level of 500 pMol per 8 x 10^8 red cells, within
# the range of the book of Padmanabhan, Meskin, and Al Moustafa (2021). The observer saves every second frame with the
# default blueprint, whose primary view is the time series of the cells and the mean volume.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class ErythropoiesisElement(Element):
    """Quiescent, proliferating, and mature red cells and their mean volume.

    The cells are under a constant 6-mercaptopurine level.

    The drug sets the death rate of proliferating cells `a1 = a0 U` and the cell-cycle time
    `tau = (g1 U + MCV0) tau_h / MCV_h`. Quiescent cells enter the cycle at the rate
    `m(Q) = m0 Q50^n / (Q50^n + Q^n)`, of which the fraction `exp(-a1 tau)` survives to give two daughters, and leave
    to mature at the rate `r1`, so `dQ/dt = -r1 Q + (2 exp(-a1 tau) - 1) m(Q) Q`. The proliferating cells follow
    `dP/dt = -a1 P + (1 - exp(-a1 tau)) m(Q) Q`, the mature cells, which live `lifespan` days,
    `dL/dt = r1 Q - d1 L(t - lifespan)`, and their mean corpuscular volume
    `dMCV/dt = ((g1 U + MCV0) r1 Q - 0.85 MCV(t - lifespan) d1 L(t - lifespan) - 0.15 MCV d1 L) / L`. Before the start
    the mature cells and their volume keep their initial values.

    The element holds the states and has no laws of its own. The interactions of `ErythropoiesisMercaptopurineSystem`
    hold the constants.

    Args:
        label:
            The label of the patient.

        L:
            The initial mature red cells.

        Q:
            The initial quiescent cells.

        P:
            The initial proliferating cells.

        MCV:
            The initial mean corpuscular volume.
    """

    def __init__(
        self,
        label: str,
        *,
        L: Annotated[float, RealSet.closed_open(0, oo)] = 3.84,
        Q: Annotated[float, RealSet.closed_open(0, oo)] = 19.6,
        P: Annotated[float, RealSet.closed_open(0, oo)] = 2.16,
        MCV: Annotated[float, RealSet.closed_open(0, oo)] = 85.0,
    ) -> None:
        super().__init__(label)
        self.L = L
        self.Q = Q
        self.P = P
        self.MCV = MCV


class ErythropoiesisMercaptopurineSystem(BaseSystem):
    """The production of red cells under a constant level of 6-mercaptopurine.

    The production starts from health.

    The drug kills proliferating cells and lengthens their cycle, so fewer quiescent cells survive to mature, the mature
    red cells fall, and their mean volume rises to `MCV0 + g1 U`. The cells are in 10^12 per kg, the volume in fL, the
    drug in pMol per 8 x 10^8 red cells, and time in days. The constants are those of Table 3.10 of Padmanabhan et al.,
    with its half saturation of 2.7 x 10^10 cells per kg written as `Q50 = 0.027`. The patient starts at the healthy
    steady state, `Q = Q50 (m0 / r1 - 1)^(1/n)`, `L = r1 Q / d1`, the book's ratio of proliferating to quiescent cells
    0.71 / 6.43, and `MCV = 85`. The book garbles equation 3.36 as `-r1 AQ (2 exp(a1 tau) - 1) m(AQ) AQ`. The system
    takes the standard form of Mackey 1978 that Noble et al. use, `dQ/dt = -r1 Q + (2 exp(-a1 tau) - 1) m(Q) Q`, in
    which cells leave to mature at the rate `r1` and the cells that enter the cycle return doubled once they survive the
    drug. Its healthy steady state gives 3.8 x 10^12 mature cells per kg, within the book's range. The system has the
    cells `patient.Q`, `patient.P`, `patient.L` and the mean volume `patient.MCV`.

    Args:
        U:
            The concentration of the drug, which the book ranges from 158 to 1000.

        r1:
            The rate of differentiation of quiescent cells.

        d1:
            The death rate of mature cells.

        m0:
            The maximum rate at which quiescent cells enter the cycle.

        Q50:
            The quiescent cells at which the rate of entry is half its maximum.

        n:
            The sensitivity of the rate of entry to the quiescent cells.

        a0:
            The death rate of proliferating cells per unit of drug.

        tau_h:
            The cell-cycle time of healthy cells.

        MCV_h:
            The healthy mean corpuscular volume.

        MCV0:
            The volume of new cells without the drug.

        g1:
            The increase of the volume of new cells per unit of drug.

        lifespan:
            The life span of mature cells.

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
        - Noble et al. 2010
        - Mackey 1978
    """

    _topics = ('chemotherapy', 'dde', 'delay', 'haematopoiesis', 'leukaemia')

    def __init__(
        self,
        *,
        U: float = 500.0,
        r1: float = 0.00139,
        d1: float = 0.0071,
        m0: float = 1.01,
        Q50: float = 0.027,
        n: float = 1.0,
        a0: Annotated[float, RealSet.closed_open(0, oo)] = 0.00022,
        tau_h: Annotated[float, RealSet.open(0, oo)] = 0.68,
        MCV_h: Annotated[float, RealSet.open(0, oo)] = 85.0,
        MCV0: Annotated[float, RealSet.open(0, oo)] = 85.0,
        g1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0317,
        lifespan: Annotated[float, RealSet.open(0, oo)] = 120.0,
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
        self.U = U
        self.r1 = r1
        self.d1 = d1
        self.m0 = m0
        self.Q50 = Q50
        self.n = n
        self.a0 = a0
        self.tau_h = tau_h
        self.MCV_h = MCV_h
        self.MCV0 = MCV0
        self.g1 = g1
        self.lifespan = lifespan

    def _build_system(self) -> System:
        """Return the system of the production of red cells under 6-mercaptopurine.

        The level of the drug is constant. The division holds the rates of the drug damage and of the feedback, the
        maturation its rate `k`, and the senescence the death rate `d1` and the `lifespan`, which the other interactions
        read as `<label>.<name>`.
        """
        Q = self.Q50 * (self.m0 / self.r1 - 1) ** (1 / self.n)
        patient = ErythropoiesisElement(
            'patient',
            L=self.r1 * Q / self.d1,
            Q=Q,
            P=0.71 / 6.43 * Q,
        )
        interactions = [
            ReactionInteraction(
                'maturation',
                target='patient',
                reactants={'Q': 1},
                products={'L': 1},
                k=self.r1,
            ),
            ReactionInteraction(
                'division',
                target='patient',
                reactants={'Q': 1},
                products={'Q': 2},
                constants={
                    'U': self.U,
                    'a0': self.a0,
                    'g1': self.g1,
                    'MCV0': self.MCV0,
                    'tau_h': self.tau_h,
                    'MCV_h': self.MCV_h,
                    'm0': self.m0,
                    'Q50': self.Q50,
                    'n': self.n,
                },
                propensity=lambda s: exp(
                    -s.get_value('a0')
                    * s.get_value('U')
                    * (s.get_value('g1') * s.get_value('U') + s.get_value('MCV0'))
                    * s.get_value('tau_h')
                    / s.get_value('MCV_h'),
                )
                * s.get_value('m0')
                * s.get_value('Q50') ** s.get_value('n')
                / (s.get_value('Q50') ** s.get_value('n') + s.get_value('patient.Q') ** s.get_value('n'))
                * s.get_value('patient.Q'),
            ),
            ReactionInteraction(
                'damage',
                target='patient',
                reactants={'Q': 1},
                products={'P': 1},
                propensity=lambda s: (
                    1
                    - exp(
                        -s.get_value('division.a0')
                        * s.get_value('division.U')
                        * (s.get_value('division.g1') * s.get_value('division.U') + s.get_value('division.MCV0'))
                        * s.get_value('division.tau_h')
                        / s.get_value('division.MCV_h'),
                    )
                )
                * s.get_value('division.m0')
                * s.get_value('division.Q50') ** s.get_value('division.n')
                / (
                    s.get_value('division.Q50') ** s.get_value('division.n')
                    + s.get_value('patient.Q') ** s.get_value('division.n')
                )
                * s.get_value('patient.Q'),
            ),
            ReactionInteraction(
                'damaged_loss',
                target='patient',
                reactants={'P': 1},
                propensity=lambda s: s.get_value('division.a0') * s.get_value('division.U') * s.get_value('patient.P'),
            ),
            Interaction(
                'senescence',
                constants={'d1': self.d1, 'lifespan': self.lifespan},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.L'),
                        rate=-s.get_value('d1') * s.get_value('patient.L', lag=s.get_value('lifespan')),
                    ),
                ],
            ),
            Interaction(
                'new_volume',
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.MCV'),
                        rate=(s.get_value('division.g1') * s.get_value('division.U') + s.get_value('division.MCV0'))
                        * s.get_value('maturation.k')
                        * s.get_value('patient.Q')
                        / s.get_value('patient.L'),
                    ),
                ],
            ),
            Interaction(
                'senescent_volume',
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.MCV'),
                        rate=-0.85
                        * s.get_value('patient.MCV', lag=s.get_value('senescence.lifespan'))
                        * s.get_value('senescence.d1')
                        * s.get_value('patient.L', lag=s.get_value('senescence.lifespan'))
                        / s.get_value('patient.L'),
                    ),
                ],
            ),
            Interaction(
                'random_volume',
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.MCV'),
                        rate=-0.15
                        * s.get_value('patient.MCV')
                        * s.get_value('senescence.d1')
                        * s.get_value('patient.L')
                        / s.get_value('patient.L'),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[patient, *interactions])


SYSTEM = 'erythropoiesis_mercaptopurine'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    ErythropoiesisMercaptopurineSystem(U=500.0).prepare().simulate(horizon=np.arange(301) * 10, observers=[observer])
)

# %%
# Volume and cell counts at steady state
# --------------------------------------
# At steady state the mean volume is the volume of the new cells, `MCV0 + g1 U`, and the mature cells balance their
# production, `L = r1 Q / d1`. The runs for several drug levels should approach the straight line of the volume and the
# falling cell counts.

levels = np.array([0.0, 158.0, 300.0, 500.0, 750.0, 1000.0])
volumes, cells = [], []
for level in levels:
    trajectory = ErythropoiesisMercaptopurineSystem(U=level).prepare().simulate(horizon=np.arange(401) * 20.0)
    volumes.append(trajectory.get_values('patient.MCV')[-1])
    cells.append(trajectory.get_values('patient.L')[-1])
fig, (course, steady) = plt.subplots(1, 2, figsize=(10, 4))
course.plot(trajectory.times, trajectory.get_values('patient.MCV'), label='mean volume (fL)')
course.axhline(85.0 + 0.0317 * 500.0, color='grey', linestyle=':', label='MCV0 + g1 U')
course.set_xlabel('time (days)')
course.set_ylabel('mean corpuscular volume (fL)')
course.set_title('The mean volume rises under the drug')
course.legend()
steady.plot(levels, volumes, 'o', label='simulated volume')
steady.plot(levels, 85.0 + 0.0317 * levels, '-', color='black', label='MCV0 + g1 U')
steady.set_xlabel('6-TGN level (pMol per 8 x 10^8 red cells)')
steady.set_ylabel('steady mean volume (fL)')
steady.set_title('Steady volume against drug level')
cells_axis = steady.twinx()
cells_axis.plot(levels, cells, 's', color='tab:red', label='mature cells')
cells_axis.set_ylabel('mature red cells (10^12 per kg)')
steady.legend(loc='upper left')
cells_axis.legend(loc='lower right')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the mean volume settles at `MCV0 + g1 U` and the mature
# cells at `r1 Q / d1`.

check_system(ErythropoiesisMercaptopurineSystem(U=500.0))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)


def _run_tightly(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


run = _run_tightly(ErythropoiesisMercaptopurineSystem(U=500.0), until=6000.0, dt=20.0)
assert abs(run.get_values('patient.MCV')[-1] / (85.0 + 0.0317 * 500.0) - 1) < 1e-3
assert abs(run.get_values('patient.L')[-1] / (0.00139 * run.get_values('patient.Q')[-1] / 0.0071) - 1) < 1e-3
assert run.get_values('patient.L')[-1] < 0.9 * run.get_values('patient.L')[0]
