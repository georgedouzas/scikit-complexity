"""
# Optimal chemotherapy

An oncologist doses a drug that kills tumour, immune, and normal cells, to minimise the tumour burden plus the toxicity
of the drug. The optimal infusion starts at the largest dose, holds it while the tumour is large, and tapers off, and
the tumour shrinks to well below its untreated size.
"""

# %%
# The example builds `OptimalChemotherapySystem` with the de Pillis-Radunskaya cells of the book of Padmanabhan, Meskin,
# and Al Moustafa (2021) and the weight 0.1 of the squared infusion. Its tuned Pontryagin solver solves the problem over
# 30 days. The default blueprint shows the cells, the drug, and the infusion rate in one time series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression
from sage.sets.real_set import RealSet

from shared.biology.oncology_therapy import TumourImmuneChemotherapyElement, TumourImmuneChemotherapyInteraction
from shared.checks import check_system
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import final, integral
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, OptimalControlSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

MAX_DOSE = 1.0


OPTIMAL_CHEMOTHERAPY_SOLVER = OptimalControlSolver(method='pontryagin')


class OptimalChemotherapyElement(TumourImmuneChemotherapyElement):
    """Immune, tumour, and normal cells under a chemotherapy.

    The infusion rate of the chemotherapy is a bounded control input.

    The cells and the drug follow the system of de Pillis and Radunskaya, `TumourImmuneChemotherapyElement`, with the
    infusion rate `u` between 0 and its largest dose. The oncologist minimises the tumour burden and the toxicity of
    the drug, `∫ (A + w u^2 / 2) dt + A(T)`, where the terminal term weighs the tumour left at the end of the
    treatment.

    Args:
        label:
            The label of the patient.

        E:
            The initial immune cells.

        A:
            The initial tumour cells.

        N:
            The initial normal cells.

        U:
            The initial drug concentration.

        u:
            The infusion rate of the drug, the control input.
    """

    def __init__(
        self,
        label: str,
        *,
        E: float = 0.15,
        A: float = 0.25,
        N: float = 1.0,
        U: float = 0.0,
        u: Annotated[float, RealSet.closed(0.0, MAX_DOSE)] = 0.0,
    ) -> None:
        super().__init__(
            label,
            E=E,
            A=A,
            N=N,
            U=U,
            u=u,
        )


def _get_tumour_share(s: SimpleNamespace) -> Expression:
    """Return the tumour cells as a share of the tumour and normal cells.

    The share is `A / (A + N)`.
    """
    patient = s.patient
    share: Expression = patient.A / (patient.A + patient.N)
    return share


class OptimalChemotherapySystem(BaseSystem):
    """A patient under the chemotherapy that minimises tumour and toxicity.

    The chemotherapy minimises the tumour burden and the toxicity of the drug.

    Run with an optimal control solver, the infusion is largest at the start, when the tumour is largest, and falls as
    the tumour shrinks, so the tumour ends far below its untreated level. The system has the cells `patient.E`,
    `patient.A`, and `patient.N`, the drug `patient.U`, the infusion rate `patient.u`, and the observable
    `tumour_share`.

    Args:
        E:
            The initial immune cells.

        A:
            The initial tumour cells.

        N:
            The initial normal cells.

        w:
            The weight of the squared infusion rate in the cost.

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
        - de Pillis and Radunskaya 2001
    """

    _topics = ('optimal control', 'chemotherapy', 'pontryagin', 'ode')

    def __init__(
        self,
        *,
        E: float = 0.15,
        A: float = 0.25,
        N: float = 1.0,
        w: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('tumour_share', _get_tumour_share),),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = OPTIMAL_CHEMOTHERAPY_SOLVER,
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
        self.A = A
        self.N = N
        self.w = w

    @staticmethod
    def _get_chemotherapy_cost(s: SimpleNamespace) -> Expression:
        """Return the running cost of the chemotherapy, `A + w u^2 / 2`.

        It sums the tumour and the squared dose.
        """
        patient = s.patient
        cost: Expression = patient.A + s.w * patient.u**2 / 2
        return cost

    @staticmethod
    def _get_tumour(s: SimpleNamespace) -> Expression:
        """Return the tumour cells left at the end of the chemotherapy, `A(T)`."""
        tumour: Expression = s.patient.A
        return tumour

    def _build_system(self) -> System:
        """Return the system of a patient under the chemotherapy."""
        cost = Interaction(
            'cost',
            roles={'patient': 'patient'},
            constants={'w': self.w},
            laws=lambda s: [
                StaticLaw(
                    objective=integral(self._get_chemotherapy_cost(s)) + final(self._get_tumour(s)),
                    over=[s.patient.u],
                ),
            ],
        )
        return System(
            self.label,
            elements=[OptimalChemotherapyElement('patient', E=self.E, A=self.A, N=self.N)],
            interactions=[TumourImmuneChemotherapyInteraction('dynamics', target='patient'), cost],
        )


SYSTEM = 'optimal_chemotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = OptimalChemotherapySystem().prepare().simulate(horizon=np.arange(121) * 0.25, observers=[observer])

# %%
# Treated against untreated
# -------------------------
# Without the drug the tumour keeps growing towards its capacity. With the optimal infusion, at its bound of 1 for the
# first days, the tumour should end at less than half its untreated size, while the normal cells recover once the
# infusion tapers off.

untreated = (
    System(elements=[TumourImmuneChemotherapyElement('patient')]).prepare().simulate(horizon=np.arange(121) * 0.25)
)
fig, (tumour, dose) = plt.subplots(1, 2, figsize=(10, 4))
tumour.plot(untreated.times, untreated.get_values('patient.A'), label='untreated')
tumour.plot(trajectory.times, trajectory.get_values('patient.A'), label='optimal infusion')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells A')
tumour.set_title('The tumour shrinks under treatment')
tumour.legend()
dose.plot(trajectory.times, trajectory.get_values('patient.u'), label='infusion u')
dose.plot(trajectory.times, trajectory.get_values('patient.N'), label='normal cells N')
dose.set_xlabel('time (days)')
dose.set_title('Full dose first, then less')
dose.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The optimal infusion starts at the largest dose and ends with less than half the tumour of no treatment.

check_system(OptimalChemotherapySystem())
treated = OptimalChemotherapySystem().prepare().simulate(horizon=np.arange(121) * 0.25)
dynamics = TumourImmuneChemotherapyInteraction('dynamics', target='patient')
untreated = System(elements=[TumourImmuneChemotherapyElement('patient')], interactions=[dynamics])
untreated = untreated.prepare().simulate(horizon=np.arange(121) * 0.25)
assert abs(treated.get_values('patient.u')[0] - 1.0) < 1e-6
assert treated.get_values('patient.A')[-1] < 0.5 * untreated.get_values('patient.A')[-1]
