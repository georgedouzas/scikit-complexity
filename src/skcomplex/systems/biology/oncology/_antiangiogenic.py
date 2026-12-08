"""Oncology systems: tumours whose vasculature an angiogenesis inhibitor prunes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, log, oo, pi
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import logistic, pulse_train
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations
from ...general.reactions import ReactionInteraction
from ..common.pharmacokinetics import DosingInteraction

INHIBITOR_CLEARANCE = math.log(2) / 3.9
VASCULAR_CORE_PERIPHERY_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-08, atol=1e-08)


class AngiogenicTumourElement(Element):
    """Tumour volume, its vascular volume, and an angiogenesis inhibitor.

    The vascular volume sets the carrying capacity of the tumour.

    The tumour follows `dA/dt = -lambda1 A log(A / Vb)`, the vasculature
    `dVb/dt = -lambda2 Vb + xi_s A - xi_i Vb A^(2/3) - a Vb U`, and the inhibitor `dU/dt = -du U + u(t)`, where the
    infusion `u` is `dose` for `width` time units every `period`, from `start` on. A `width` equal to the `period`
    is a continuous infusion.

    The element holds the states and has no laws of its own. The interactions of `HahnfeldtSystem` hold the parameters.

    Args:
        label:
            The label of the tumour.

        A:
            The initial tumour volume.

        Vb:
            The initial vascular volume.

        U:
            The initial concentration of the inhibitor.

    Examples:
        >>> from skcomplex.systems.biology.oncology import AngiogenicTumourElement
        >>> AngiogenicTumourElement('tumour').A
        17347.0
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 17347.0,
        Vb: Annotated[float, RealSet.open(0, oo)] = 17347.0,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.A = A
        self.Vb = Vb
        self.U = U


class HahnfeldtSystem(BaseSystem):
    """The Hahnfeldt system, a tumour whose carrying capacity is its vasculature.

    The tumour stimulates and inhibits the vasculature.

    The tumour follows `dA/dt = -lambda1 A log(A / Vb)` and the vasculature `dVb/dt = -lambda2 Vb + xi_s A - xi_i Vb
    A^(2/3) - a Vb U`. The inhibitor follows `dU/dt = -du U + u(t)`, the differential form of the book's convolution.
    Untreated, tumour and vasculature tend to the volume `(xi_s / xi_i)^(3/2)`, about 17347 mm³, which is the initial
    state. The inhibitor parameters are those of endostatin in Lewis lung carcinoma, and the default schedule is the
    continuous infusion of 20 mg/kg/day of Hahnfeldt et al., under which the vasculature and then the tumour regress.
    Volumes are in mm³, time in days, and the inhibitor in mg/kg. The system has the volumes `tumour.A` and `tumour.Vb`
    and the inhibitor `tumour.U`.

    `simulate()` runs to time 30 in frames 0.1 apart by default.

    Args:
        A:
            The initial tumour volume.

        Vb:
            The initial vascular volume.

        lambda1:
            The rate at which the tumour approaches its capacity.

        lambda2:
            The spontaneous loss rate of the vasculature.

        xi_s:
            The angiogenic stimulation by the tumour.

        xi_i:
            The angiogenic inhibition by the tumour.

        a:
            The vascular loss per unit of inhibitor.

        du:
            The clearance rate of the inhibitor.

        dose:
            The infusion rate during a dose, 0 for no treatment.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose, equal to `period` for a continuous infusion.

        start:
            The time of the first dose.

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
        - Hahnfeldt et al. 1999

    Examples:
        >>> from skcomplex.systems.biology.oncology import HahnfeldtSystem
        >>> HahnfeldtSystem(dose=0.0).prepare().system_.get_params()['dosing__dose']
        0.0
    """

    _horizon = np.arange(301) * 0.1

    _topics = ('anti-angiogenic therapy', 'ode', 'angiogenesis', 'Gompertz', 'dosing')

    def __init__(
        self,
        *,
        A: float = 17347.0,
        Vb: float = 17347.0,
        lambda1: float = 0.192,
        lambda2: float = 0.0,
        xi_s: float = 5.85,
        xi_i: float = 0.00873,
        a: float = 0.66,
        du: float = 1.3,
        dose: float = 20.0,
        period: float = 1.0,
        width: float = 1.0,
        start: float = 0.0,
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
        self.A = A
        self.Vb = Vb
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.xi_s = xi_s
        self.xi_i = xi_i
        self.a = a
        self.du = du
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start

    def _build_system(self) -> System:
        """Return the system of the Hahnfeldt system."""
        tumour = AngiogenicTumourElement(
            'tumour',
            A=self.A,
            Vb=self.Vb,
        )
        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'tumour'},
                params={'lambda1': self.lambda1},
                laws=lambda s: [RateLaw(s.target.A, -s.lambda1 * s.target.A * log(s.target.A / s.target.Vb))],
            ),
            ReactionInteraction('vessel_loss', target='tumour', reactants={'Vb': 1}, k=self.lambda2),
            Interaction(
                'stimulation',
                roles={'target': 'tumour'},
                params={'xi_s': self.xi_s},
                laws=lambda s: [RateLaw(s.target.Vb, s.xi_s * s.target.A)],
            ),
            ReactionInteraction(
                'inhibition',
                target='tumour',
                reactants={'Vb': 1},
                propensity=lambda s: s.xi_i * s.target.Vb * s.target.A ** (2 / 3),
                params={'xi_i': self.xi_i},
            ),
            ReactionInteraction('pruning', target='tumour', reactants={'Vb': 1}, modifiers={'U': 1}, k=self.a),
            DosingInteraction(
                'dosing',
                target='tumour',
                state='U',
                dose=self.dose,
                period=self.period,
                width=self.width,
                start=self.start,
            ),
            ReactionInteraction('clearance', target='tumour', reactants={'U': 1}, k=self.du),
        ]
        return System(self.label, elements=[tumour], interactions=interactions)


class VascularCorePeripherySystem(DynamicalSystem):
    """A tumour with a live core, a live periphery, and a necrotic core.

    Each compartment is fed by its own vasculature.

    The radius grows once the periphery is dense, cells pass from the periphery to the core as it grows, and core cells
    die when the core vasculature is too sparse. Starved cells release angiogenic factor, which grows both vascular
    compartments, and the inhibitor lowers the angiogenesis by `exp(-xi_e U)`. The book writes the radius, core volume,
    and tumour volume as increments. They are read as rates, so the increment of the radius is `dAr/dt` and the others
    follow from it per unit time, which is how the bi-compartmental system of Csercsik et al. advances. The book does
    not give the density `Vx` of the surrounding vasculature, which is set to the reference vascular fraction `rv_ref`,
    nor a schedule, which is a one-day infusion of 5 mg/kg/day every week. The other parameters and the initial state
    are the book's, the clearance `du` is `log(2) / 3.9` per day, lengths are in mm, volumes in mm³, time in days, and
    the inhibitor in mg/kg. The system has the radius `tumour.Ar`, the cells `tumour.Ac`, `tumour.Ap`, and `tumour.An`,
    the vascular volumes `tumour.Vbc` and `tumour.Vbp`, and the inhibitor `tumour.U`.

    `simulate()` runs to time 60 in frames 0.2 apart by default.

    Args:
        Vx:
            The vascular density of the surrounding tissue.

        xi_e:
            The efficiency of the inhibitor.

        du:
            The clearance rate of the inhibitor.

        dose:
            The infusion rate during a dose, 0 for no treatment.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose.

        start:
            The time of the first dose.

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
        - Csercsik et al. 2017

    Examples:
        >>> from skcomplex.systems.biology.oncology import VascularCorePeripherySystem
        >>> VascularCorePeripherySystem(dose=0.0).prepare().system_.get_params()['equations__dose']
        0.0
    """

    _horizon = np.arange(301) * 0.2

    _topics = ('anti-angiogenic therapy', 'ode', 'angiogenesis', 'necrosis', 'dosing')

    def __init__(
        self,
        *,
        Vx: float = 0.005,
        xi_e: float = 0.8,
        du: float = INHIBITOR_CLEARANCE,
        dose: float = 5.0,
        period: float = 7.0,
        width: float = 1.0,
        start: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = VASCULAR_CORE_PERIPHERY_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='tumour',
            label=label,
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
        self.Vx = Vx
        self.xi_e = xi_e
        self.du = du
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'Ar': 13.0,
            'Ac': 3.0,
            'Ap': 495.0,
            'An': 0.0,
            'Vbc': 0.0,
            'Vbp': 0.0,
            'U': 0.0,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'r1': 1.2,
            'r2': 12.0,
            'r3': 0.06,
            'm': 1.0,
            'a1': 1.0,
            'p1': 1.0,
            'p2': 400000.0,
            'p3': 0.2,
            'p4': 0.45,
            'p_g': 400000.0,
            'kappa1': 0.17,
            'kappa2': -45000.0,
            'kappa3': -0.04,
            'kappa4': -0.06,
            'kappa_g': 55000.0,
            'theta1': 0.3,
            'theta2': 0.3,
            'beta': 1.2,
            'xi_e': self.xi_e,
            'rv_ref': 0.005,
            'Vx': self.Vx,
            'du': self.du,
            'dose': self.dose,
        }

    def _get_equations(self) -> Equations:
        """Return the growth of the radius, the balances, and the inhibitor kinetics."""
        return {
            'Ar': self._get_growth,
            'Ac': lambda s: self._transfer(s) * s.target.Ap - self._get_necrosis(s),
            'Ap': lambda s: -self._transfer(s) * s.target.Ap + self._get_proliferation(s),
            'An': self._get_necrosis,
            'Vbc': lambda s: self._get_internalization(s) + self._get_angiogenesis(s),
            'Vbp': lambda s: s.Vx * self._get_volume_increment(s)
            - self._get_internalization(s)
            + self._get_angiogenesis(s),
            'U': lambda s: self._get_infusion(s) - s.du * s.target.U,
        }

    def _get_ratio(self, s: SimpleNamespace) -> Expression:
        """Return `ratio` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_core_ratio(s.target.Ar)

    def _get_core(self, s: SimpleNamespace) -> Expression:
        """Return `core` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(self._get_ratio(s) * s.target.Ar)

    def _get_periphery(self, s: SimpleNamespace) -> Expression:
        """Return `periphery` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(s.target.Ar) - self._get_core(s)

    def _get_density(self, s: SimpleNamespace) -> Expression:
        """Return `density` from the namespace of an equation."""
        return s.target.Ap / self._get_periphery(s)

    def _get_growth(self, s: SimpleNamespace) -> Expression:
        """Return `growth` from the namespace of an equation."""
        return s.r1 * logistic(self._get_density(s), s.p_g, s.kappa_g)

    def _get_core_increment(self, s: SimpleNamespace) -> Expression:
        """Return `core_increment` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(
            self._get_ratio(s) * (s.target.Ar + self._get_growth(s)),
        ) - self._get_core(s)

    def _get_volume_increment(self, s: SimpleNamespace) -> Expression:
        """Return `volume_increment` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(
            s.target.Ar + self._get_growth(s),
        ) - VascularCorePeripherySystem._get_ball(
            s.target.Ar,
        )

    def _transfer(self, s: SimpleNamespace) -> Expression:
        """Return `transfer` from the namespace of an equation."""
        return self._get_core_increment(s) / self._get_periphery(s)

    def _get_core_nutrient(self, s: SimpleNamespace) -> Expression:
        """Return `core_nutrient` from the namespace of an equation."""
        return s.target.Vbc / (self._get_core(s) * s.rv_ref)

    def _get_periphery_nutrient(self, s: SimpleNamespace) -> Expression:
        """Return `periphery_nutrient` from the namespace of an equation."""
        return s.target.Vbp / (self._get_periphery(s) * s.rv_ref)

    def _get_necrosis(self, s: SimpleNamespace) -> Expression:
        """Return `necrosis` from the namespace of an equation."""
        return s.m * logistic(self._get_core_nutrient(s), s.p3, s.kappa3) ** s.theta1 * s.target.Ac

    def _get_proliferation(self, s: SimpleNamespace) -> Expression:
        """Return `proliferation` from the namespace of an equation."""
        return (
            s.r2
            * logistic(self._get_periphery_nutrient(s), s.p1, s.kappa1)
            * logistic(self._get_density(s), s.p2, s.kappa2)
            * s.target.Ap
        )

    def _get_signal(self, s: SimpleNamespace) -> Expression:
        """Return `signal` from the namespace of an equation."""
        return logistic(self._get_core_nutrient(s), s.p4, s.kappa4) ** s.theta2

    def _get_angiogenesis(self, s: SimpleNamespace) -> Expression:
        """Return `angiogenesis` from the namespace of an equation."""
        return s.a1 * exp(-s.xi_e * s.target.U) * self._get_signal(s) * s.target.Vbp

    def _get_internalization(self, s: SimpleNamespace) -> Expression:
        """Return `internalization` from the namespace of an equation."""
        return s.r3 * s.target.Ar**s.beta * self._transfer(s) * s.target.Vbp

    def _get_infusion(self, s: SimpleNamespace) -> Expression:
        """Return `infusion` from the namespace of an equation."""
        return s.dose * pulse_train(s.t, self.period, self.width, start=self.start)

    @staticmethod
    def _get_ball(radius: Expression) -> Expression:
        """Return the volume of a ball of a radius."""
        return 4 * pi * radius**3 / 3

    @staticmethod
    def _get_core_ratio(radius: Expression) -> Expression:
        """Return the core-periphery ratio of a tumour radius.

        The ratio is `(1 / (1 + exp((0.5 - Ar) / 0.333)))^2.2 - 0.15`.
        """
        return logistic(radius, 0.5, 0.333) ** 2.2 - 0.15
