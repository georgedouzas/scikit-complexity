"""
# Delayed immune recruitment under chemotherapy

The delay with which resting immune cells become hunting cells makes the tumour rise and collapse in irregular bursts,
and a constant drug infusion ends the bursts by clearing the tumour in one of its troughs.
"""

# %%
# The example builds `DelayedRestingHuntingChemotherapySystem` with a constant infusion of 0.03, the top of the range of
# the book of Padmanabhan, Meskin, and Al Moustafa (2021), and the conversion delay of 45.6. The observer saves every
# frame with the default blueprint, whose primary view is the time series of the cells and the drug.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import MichaelisMentenInteraction
from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class RestingHuntingChemotherapyElement(Element):
    """Hunting immune cells recruited from resting cells after a delay, and a tumour.

    A drug kills all three.

    The hunting cells follow `dE/dt = m1 E Q(t - tau) - d1 E - c1 A E - a E / (bd + E) U`, the resting cells
    `dQ/dt = r1 Q (1 - b1 Q) - m1 E Q(t - tau) - a Q / (bd + Q) U`, the tumour
    `dA/dt = r2 A (1 - b2 A) - c2 A E - a A / (bd + A) U`, and the drug
    `dU/dt = u - (k + g (E / (bd + E) + Q / (bd + Q) + A / (bd + A))) U`, which binds to the cells it kills. Before
    the start the resting cells keep their initial value.

    The element holds the states and has no laws of its own. The interactions of
    `DelayedRestingHuntingChemotherapySystem` hold the constants.

    Args:
        label:
            The label of the patient.

        E:
            The initial hunting cells.

        Q:
            The initial resting cells.

        A:
            The initial tumour cells.

        U:
            The initial drug concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        Q: Annotated[float, RealSet.closed_open(0, oo)] = 0.48,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.18,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.Q = Q
        self.A = A
        self.U = U


class DelayedRestingHuntingChemotherapySystem(BaseSystem):
    """The tumour-immune system of resting and hunting cells with a conversion delay.

    The system is under a drug infusion.

    Resting immune cells become hunting cells after the delay `tau`, and hunting cells kill the tumour. Time and the
    cells are dimensionless. The constants and initial conditions are those of Table 3.6 of Padmanabhan et al., and the
    infusion is a constant rate `u`, untreated by default, within the book's range of 0 to 0.03. The system has the
    cells `patient.E`, `patient.Q`, `patient.A` and the drug `patient.U`.

    Args:
        E:
            The initial hunting cells.

        Q:
            The initial resting cells, also their history.

        A:
            The initial tumour cells.

        u:
            The constant infusion rate of the drug.

        tau:
            The delay of the conversion of resting cells to hunting cells.

        a:
            The kill rate of the drug on every population.

        m1:
            The rate at which resting cells become hunting cells.

        d1:
            The death rate of hunting cells.

        c1:
            The rate at which the tumour inactivates hunting cells.

        c2:
            The rate at which hunting cells kill the tumour.

        r1:
            The growth rate of resting cells.

        b1:
            The reciprocal carrying capacity of resting cells.

        r2:
            The growth rate of the tumour.

        b2:
            The reciprocal carrying capacity of the tumour.

        bd:
            The half saturation of the kill.

        g:
            The rate at which the drug combines with every population.

        k:
            The elimination rate of the drug, `dU` in the book.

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
        - Banerjee and Sarkar 2008
        - Borges et al. 2014
    """

    _topics = ('chemotherapy', 'dde', 'delay', 'tumour-immune')

    def __init__(
        self,
        *,
        E: float = 0.01,
        Q: float = 0.48,
        A: float = 0.18,
        u: float = 0.0,
        tau: float = 45.6,
        a: float = 0.001,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.093,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0412,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 0.005133,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 1.6515,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0245,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.18,
        b2: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        bd: Annotated[float, RealSet.open(0, oo)] = 0.0001,
        g: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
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
        self.E = E
        self.Q = Q
        self.A = A
        self.u = u
        self.tau = tau
        self.a = a
        self.m1 = m1
        self.d1 = d1
        self.c1 = c1
        self.c2 = c2
        self.r1 = r1
        self.b1 = b1
        self.r2 = r2
        self.b2 = b2
        self.bd = bd
        self.g = g
        self.k = k

    def _build_system(self) -> System:
        """Return the system of the tumour-immune system of resting and hunting cells.

        The conversion of the cells is delayed.
        """
        patient = RestingHuntingChemotherapyElement(
            'patient',
            E=self.E,
            Q=self.Q,
            A=self.A,
        )
        drug_effects = [
            interaction
            for name in ('E', 'Q', 'A')
            for interaction in (
                MichaelisMentenInteraction(
                    f'drug_kill_{name}',
                    target='patient',
                    reactants={name: 1},
                    substrate=name,
                    vmax=self.a if name == 'E' else lambda s: s.get_value('drug_kill_E.vmax'),
                    km=self.bd if name == 'E' else lambda s: s.get_value('drug_kill_E.km'),
                    modifiers={'U': 1},
                ),
                MichaelisMentenInteraction(
                    f'drug_uptake_{name}',
                    target='patient',
                    reactants={'U': 1},
                    substrate=name,
                    vmax=self.g if name == 'E' else lambda s: s.get_value('drug_uptake_E.vmax'),
                    km=lambda s: s.get_value('drug_kill_E.km'),
                    modifiers={'U': 1},
                ),
            )
        ]
        interactions = [
            ReactionInteraction(
                'recruitment',
                target='patient',
                reactants={'Q': 1},
                products={'E': 1},
                modifiers={'E': 1},
                constants={'m1': self.m1, 'tau': self.tau},
                propensity=lambda s: s.get_value('m1')
                * s.get_value('patient.E')
                * s.get_value('patient.Q', lag=s.get_value('tau')),
            ),
            ReactionInteraction(
                'effector_death',
                target='patient',
                reactants={'E': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'effector_inactivation',
                target='patient',
                reactants={'E': 1},
                modifiers={'A': 1},
                constants={'c1': self.c1},
                propensity=lambda s: s.get_value('c1') * s.get_value('patient.A') * s.get_value('patient.E'),
            ),
            Interaction(
                'resting_growth',
                constants={'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.Q'),
                        rate=s.get_value('r1')
                        * s.get_value('patient.Q')
                        * (1 - s.get_value('b1') * s.get_value('patient.Q')),
                    ),
                ],
            ),
            Interaction(
                'tumour_growth',
                constants={'r2': self.r2, 'b2': self.b2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('patient.A'),
                        rate=s.get_value('r2')
                        * s.get_value('patient.A')
                        * (1 - s.get_value('b2') * s.get_value('patient.A')),
                    ),
                ],
            ),
            ReactionInteraction(
                'tumour_kill',
                target='patient',
                reactants={'A': 1},
                modifiers={'E': 1},
                constants={'c2': self.c2},
                propensity=lambda s: s.get_value('c2') * s.get_value('patient.A') * s.get_value('patient.E'),
            ),
            DosingInteraction('infusion', target='patient', state='U', dose=self.u),
            ReactionInteraction(
                'clearance',
                target='patient',
                reactants={'U': 1},
                k=self.k,
            ),
            *drug_effects,
        ]
        return System(self.label, components=[patient, *interactions])


SYSTEM = 'delayed_resting_hunting_chemotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    DelayedRestingHuntingChemotherapySystem(u=0.03).prepare().simulate(observers=[observer], horizon=np.arange(201) * 5)
)

# %%
# Oscillations and clearance
# --------------------------
# Untreated, the tumour and the hunting cells should keep oscillating out of phase, with the tumour repeatedly nearly
# cleared and regrowing. With the infusion, the drug should finish the tumour off in its first deep trough.

untreated = DelayedRestingHuntingChemotherapySystem().prepare().simulate(horizon=np.arange(201) * 5)
treated = trajectory
fig, (tumour, phase) = plt.subplots(1, 2, figsize=(10, 4))
tumour.plot(untreated.times, untreated.get_values('patient.A'), label='untreated')
tumour.plot(treated.times, treated.get_values('patient.A'), label='infusion u = 0.03')
tumour.set_xlabel('time')
tumour.set_ylabel('tumour cells')
tumour.set_title('The infusion ends the bursts')
tumour.legend()
phase.plot(untreated.get_values('patient.A'), untreated.get_values('patient.E'))
phase.set_xlabel('tumour cells')
phase.set_ylabel('hunting cells')
phase.set_title('Untreated, the cells oscillate')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The delay makes the untreated tumour oscillate, and a constant infusion clears it.

PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)


def _run(system, until, dt):
    """Return the trajectory of a system integrated tightly, with frames every `dt` up to `until`."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=PRECISE).prepare().simulate(horizon)


check_system(DelayedRestingHuntingChemotherapySystem(u=0.03))
untreated = _run(DelayedRestingHuntingChemotherapySystem(), until=1500.0, dt=5.0)
late = untreated.get_values('patient.A')[untreated.times > 500.0]
assert late.max() > 0.15
assert late.min() < 0.01
treated = _run(DelayedRestingHuntingChemotherapySystem(u=0.03), until=1500.0, dt=5.0)
assert abs(treated.get_values('patient.A')[-1]) < 1e-6
