"""
# Leukaemia in the bone marrow and the blood

The normal marrow cells first grow toward their capacity, but the blasts that mutation and cancer stem cells feed
overtake them in the bone marrow, spill into the blood, and end up outnumbering them a hundredfold.
"""

# %%
# The example builds `BoneMarrowBloodLeukaemiaSystem` with the initial cells of the book of Padmanabhan, Meskin, and Al
# Moustafa (2021) and rates within its ranges, and runs for 3000 hours with the maturation delay of 96 hours and the
# conversion delay of 576 hours. The observer saves every second frame with the default blueprint, whose primary view is
# the time series of the five populations.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, log, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

BONE_MARROW_BLOOD_LEUKAEMIA_SOLVER = ScipyODESolver(method='BDF')


class BoneMarrowBloodElement(Element):
    """Normal and malignant cells in the bone marrow and blood, and cancer stem cells.

    The blood is the peripheral blood.

    Normal marrow cells renew as `r1 NBM log((b1 + b2) / (theta1 + NBM))`, mutate into blasts at the rate `m1` and
    into cancer stem cells at the rate `m3`, and move to the blood, where they arrive after the maturation time
    `tau1` with the survival `exp(-alpha1 tau1 - r2 APB(t - tau1))`. Blasts grow as `r3 ABM log(b3 / (theta3 + ABM))`
    and move to the blood at the rate `m4`. Cancer stem cells renew logistically and convert into blasts after the
    time `tau2`. Malignant cells inhibit normal ones in both places.

    The element holds the states and has no laws of its own. The interactions of `BoneMarrowBloodLeukaemiaSystem` hold
    the constants.

    Args:
        label:
            The label of the patient.

        NBM:
            The initial normal marrow cells.

        NPB:
            The initial normal blood cells.

        ABM:
            The initial marrow blasts.

        APB:
            The initial blood blasts.

        AS:
            The initial cancer stem cells.
    """

    def __init__(
        self,
        label: str,
        *,
        NBM: Annotated[float, RealSet.closed_open(0, oo)] = 10000000000000.0,
        NPB: Annotated[float, RealSet.closed_open(0, oo)] = 3500000000.0,
        ABM: Annotated[float, RealSet.closed_open(0, oo)] = 400000000000.0,
        APB: Annotated[float, RealSet.closed_open(0, oo)] = 5000000000.0,
        AS: Annotated[float, RealSet.closed_open(0, oo)] = 100000.0,
    ) -> None:
        super().__init__(label)
        self.NBM = NBM
        self.NPB = NPB
        self.ABM = ABM
        self.APB = APB
        self.AS = AS


class BoneMarrowBloodLeukaemiaSystem(BaseSystem):
    """The bone marrow and blood system of leukaemia.

    In it, blasts crowd out the normal cells.

    Normal marrow cells renew, mutate into blasts and cancer stem cells, and mature into blood cells after the delay
    `tau1`. Blasts grow in the marrow, move to the blood, and inhibit the normal cells, and cancer stem cells convert
    into blasts after the delay `tau2`. Cells are counts, time is in hours, and the history before the start is the
    initial state. The book's table gives ranges, and the defaults are values in them: the largest growth rate of normal
    marrow cells and carrying capacity of blasts, the smallest delays, and the release rate `m2` that keeps the normal
    blood cells near their initial number. The book prints the arrival of marrow cells in the blood with a minus sign,
    and the system uses the plus sign of the release it balances. The blasts take over the marrow and the normal blood
    cells fall by orders of magnitude. The system has the normal marrow and blood cells `patient.NBM` and `patient.NPB`,
    the blasts `patient.ABM` and `patient.APB`, and the cancer stem cells `patient.AS`.

    Args:
        m1:
            The mutation rate of normal marrow cells into blasts, per hour.

        m3:
            The mutation rate of normal marrow cells into cancer stem cells, per hour.

        tau1:
            The maturation time of normal cells, in hours.

        tau2:
            The conversion time of cancer stem cells into blasts, in hours.

        r1:
            The growth rate of normal marrow cells.

        b1:
            The carrying capacity of normal marrow cells.

        b2:
            The carrying capacity of normal blood cells.

        theta1:
            The threshold of the renewal of normal marrow cells.

        m2:
            The largest release rate of normal marrow cells into the blood.

        theta2:
            The number of normal blood cells that halves the release.

        r2:
            The inhibition of the release by blood blasts.

        c1:
            The inhibition of normal marrow cells by marrow blasts.

        alpha1:
            The loss rate of normal cells during maturation.

        c2:
            The inhibition of normal blood cells by blood blasts.

        d1:
            The death rate of normal blood cells.

        r3:
            The growth rate of marrow blasts.

        b3:
            The carrying capacity of marrow blasts.

        theta3:
            The threshold of the growth of marrow blasts.

        m4:
            The rate at which marrow blasts move to the blood.

        m5:
            The conversion rate of cancer stem cells into blasts.

        alpha2:
            The loss rate of converting stem cells.

        r4:
            The inhibition of the conversion by blood blasts.

        d2:
            The loss rate of blood blasts.

        r5:
            The renewal rate of cancer stem cells.

        b4:
            The reciprocal carrying capacity of cancer stem cells.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Afenya, Ouifki, and Mundle 2019
    """

    _topics = ('leukaemia', 'stem cells', 'delay', 'bone marrow')

    def __init__(
        self,
        *,
        m1: float = 0.0013,
        m3: float = 1e-07,
        tau1: float = 96.0,
        tau2: float = 576.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.149,
        b1: Annotated[float, RealSet.open(0, oo)] = 58000000000000.0,
        b2: Annotated[float, RealSet.open(0, oo)] = 10000000000000.0,
        theta1: Annotated[float, RealSet.open(0, oo)] = 10000000000.0,
        m2: Annotated[float, RealSet.closed_open(0, oo)] = 27000.0,
        theta2: Annotated[float, RealSet.open(0, oo)] = 10000000000.0,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 1e-12,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 1e-14,
        alpha1: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 1e-14,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0083,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.00396,
        b3: Annotated[float, RealSet.open(0, oo)] = 368800000000000.0,
        theta3: Annotated[float, RealSet.open(0, oo)] = 10000000000.0,
        m4: Annotated[float, RealSet.closed_open(0, oo)] = 0.0065,
        m5: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        alpha2: Annotated[float, RealSet.closed_open(0, oo)] = 0.002,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 1e-12,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        r5: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        b4: Annotated[float, RealSet.closed_open(0, oo)] = 1e-06,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BONE_MARROW_BLOOD_LEUKAEMIA_SOLVER,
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
        self.m1 = m1
        self.m3 = m3
        self.tau1 = tau1
        self.tau2 = tau2
        self.r1 = r1
        self.b1 = b1
        self.b2 = b2
        self.theta1 = theta1
        self.m2 = m2
        self.theta2 = theta2
        self.r2 = r2
        self.c1 = c1
        self.alpha1 = alpha1
        self.c2 = c2
        self.d1 = d1
        self.r3 = r3
        self.b3 = b3
        self.theta3 = theta3
        self.m4 = m4
        self.m5 = m5
        self.alpha2 = alpha2
        self.r4 = r4
        self.d2 = d2
        self.r5 = r5
        self.b4 = b4

    def _build_system(self) -> System:
        """Return the system of the bone marrow and blood system of leukaemia."""
        patient = BoneMarrowBloodElement('patient')
        interactions = [
            Interaction(
                'marrow_growth',
                roles={'target': 'patient'},
                constants={'r1': self.r1, 'b1': self.b1, 'b2': self.b2, 'theta1': self.theta1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.NBM'),
                        rate=s.get_value('r1')
                        * s.get_value('patient.NBM')
                        * log(
                            (s.get_value('b1') + s.get_value('b2'))
                            / (s.get_value('theta1') + s.get_value('patient.NBM')),
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'mutation',
                target='patient',
                reactants={'NBM': 1},
                products={'ABM': 1},
                k=self.m1,
            ),
            ReactionInteraction(
                'stem_mutation',
                target='patient',
                reactants={'NBM': 1},
                products={'AS': 1},
                k=self.m3,
            ),
            Interaction(
                'release',
                roles={'target': 'patient'},
                constants={'m2': self.m2, 'r2': self.r2, 'theta2': self.theta2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.NBM'),
                        rate=-s.get_value('m2')
                        * s.get_value('patient.NBM')
                        * exp(-s.get_value('r2') * s.get_value('patient.APB'))
                        / (s.get_value('theta2') + s.get_value('patient.NPB')),
                    ),
                ],
            ),
            Interaction(
                'arrival',
                roles={'target': 'patient'},
                constants={'tau1': self.tau1, 'alpha1': self.alpha1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.NPB'),
                        rate=s.get_value('release').m2
                        * s.get_value('patient.NBM')(t=s.get_value('time') - s.get_value('tau1'))
                        * exp(
                            -s.get_value('alpha1') * s.get_value('tau1')
                            - s.get_value('release').r2
                            * s.get_value('patient.APB')(t=s.get_value('time') - s.get_value('tau1')),
                        )
                        / (
                            s.get_value('release').theta2
                            + s.get_value('patient.NPB')(t=s.get_value('time') - s.get_value('tau1'))
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'marrow_competition',
                target='patient',
                reactants={'NBM': 1},
                modifiers={'ABM': 1},
                constants={'c1': self.c1},
                propensity=lambda s: s.c1 * s.target.NBM * s.target.ABM,
            ),
            ReactionInteraction(
                'blood_competition',
                target='patient',
                reactants={'NPB': 1},
                modifiers={'APB': 1},
                constants={'c2': self.c2},
                propensity=lambda s: s.c2 * s.target.NPB * s.target.APB,
            ),
            ReactionInteraction(
                'blood_death',
                target='patient',
                reactants={'NPB': 1},
                k=self.d1,
            ),
            Interaction(
                'leukaemic_growth',
                roles={'target': 'patient'},
                constants={'r3': self.r3, 'b3': self.b3, 'theta3': self.theta3},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.ABM'),
                        rate=s.get_value('r3')
                        * s.get_value('patient.ABM')
                        * log(s.get_value('b3') / (s.get_value('theta3') + s.get_value('patient.ABM'))),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_release',
                target='patient',
                reactants={'ABM': 1},
                products={'APB': 1},
                k=self.m4,
            ),
            Interaction(
                'conversion_arrival',
                roles={'target': 'patient'},
                constants={'m5': self.m5, 'alpha2': self.alpha2, 'tau2': self.tau2, 'r4': self.r4},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.ABM'),
                        rate=s.get_value('m5')
                        * exp(
                            -s.get_value('alpha2') * s.get_value('tau2')
                            - s.get_value('r4')
                            * s.get_value('patient.APB')(t=s.get_value('time') - s.get_value('tau2')),
                        )
                        * s.get_value('patient.AS')(t=s.get_value('time') - s.get_value('tau2')),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_death',
                target='patient',
                reactants={'APB': 1},
                k=self.d2,
            ),
            Interaction(
                'stem_growth',
                roles={'target': 'patient'},
                constants={'r5': self.r5, 'b4': self.b4},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.AS'),
                        rate=s.get_value('r5')
                        * s.get_value('patient.AS')
                        * (1 - s.get_value('b4') * s.get_value('patient.AS')),
                    ),
                ],
            ),
            Interaction(
                'conversion',
                roles={'target': 'patient'},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.AS'),
                        rate=-s.get_value('conversion_arrival').m5
                        * exp(-s.get_value('conversion_arrival').r4 * s.get_value('patient.APB'))
                        * s.get_value('patient.AS'),
                    ),
                ],
            ),
        ]
        return System(
            self.label,
            components=[patient, *interactions],
        )


SYSTEM = 'bone_marrow_blood_leukaemia'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
simulation = (
    BoneMarrowBloodLeukaemiaSystem()
    .set_params(solver=ScipyODESolver(method='BDF'))
    .prepare()
    .simulate(horizon=np.arange(301) * 10, observers=[observer])
)

# %%
# Blasts crowd out the normal cells
# ---------------------------------
# On a logarithmic scale the five populations span eight orders of magnitude. The marrow blasts should overtake the
# normal marrow cells within two weeks, and the normal blood cells should fall by more than three orders of magnitude.

trajectory = simulation
days = trajectory.times / 24
fig, (marrow, blood) = plt.subplots(1, 2, figsize=(10, 4))
marrow.semilogy(days, trajectory.get_values('patient.NBM'), label='normal')
marrow.semilogy(days, trajectory.get_values('patient.ABM'), label='blasts')
marrow.semilogy(days, trajectory.get_values('patient.AS'), label='cancer stem cells')
marrow.set_xlabel('time (days)')
marrow.set_ylabel('cells')
marrow.set_title('Bone marrow')
marrow.legend()
blood.semilogy(days, trajectory.get_values('patient.NPB'), label='normal')
blood.semilogy(days, trajectory.get_values('patient.APB'), label='blasts')
blood.set_xlabel('time (days)')
blood.set_ylabel('cells')
blood.set_title('Peripheral blood')
blood.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the blasts take over the marrow, and the normal blood cells fall
# by orders of magnitude.

check_system(BoneMarrowBloodLeukaemiaSystem(solver=ScipyODESolver(method='BDF')))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_optional_solver(system, until, dt, solver=None):
    """Return the trajectory of a system with a fixed seed, with its tuned solver unless one is given."""
    system = system if solver is None else system.set_params(solver=solver)
    if 'random_state' in system.get_params(deep=False) and system.get_params(deep=False)['random_state'] is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_frames(until, dt))


run = _run_optional_solver(BoneMarrowBloodLeukaemiaSystem(), until=2000.0, dt=10.0, solver=ScipyODESolver(method='BDF'))
assert run.get_values('patient.ABM')[-1] > 10 * run.get_values('patient.NBM')[-1]
assert run.get_values('patient.NPB')[-1] < 1e-3 * run.get_values('patient.NPB')[0]
