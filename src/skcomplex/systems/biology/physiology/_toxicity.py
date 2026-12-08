"""Physiology systems: the toxicity a drug accumulates in the body."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.reactions import ReactionInteraction
from ..common.pharmacokinetics import DosingInteraction


class DrugToxicityElement(Element):
    """Drug in the plasma, and the toxicity it accumulates.

    The drug is given in a train of infusions and eliminated.

    The plasma concentration follows `dc/dt = u(t) - k c`, where the infusion `u` is `dose` during each infusion of the
    schedule of `DrugToxicitySystem`, and the toxicity `dT/dt = c - eta T`, which the metabolism lowers at the rate
    `eta`.

    The element holds the states and has no laws of its own. The interactions of `DrugToxicitySystem` hold the
    parameters.

    Args:
        label:
            The label of the patient.

        c:
            The initial plasma concentration.

        T:
            The initial toxicity.

    Examples:
        >>> from skcomplex.systems.biology.physiology import DrugToxicityElement
        >>> DrugToxicityElement('patient', c=0.0).c
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        T: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.c = c
        self.T = T


class DrugToxicitySystem(BaseSystem):
    """The toxicity a weekly drug accumulates in the body.

    The metabolism clears it once the doses stop.

    Every dose raises the plasma concentration, which the body eliminates within days, and the toxicity integrates the
    concentration, `dT/dt = c - eta T`. With `eta = 0` the toxicity is the cumulative exposure and never falls. The
    system has the concentration `patient.c` and the toxicity `patient.T`.

    `simulate()` runs to time 84 in frames 0.2 apart by default.

    Args:
        k:
            The elimination rate of the drug, per day.

        eta:
            The rate at which the metabolism lowers the toxicity, per day.

        dose:
            The infusion rate during a dose.

        period:
            The time between the starts of doses, in days.

        width:
            The duration of a dose, in days.

        doses:
            The number of doses.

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
        - Martin and Teo 1994

    Examples:
        >>> from skcomplex.systems.biology.physiology import DrugToxicitySystem
        >>> DrugToxicitySystem(eta=0.0).prepare().system_.get_params()['toxicity_recovery__k']
        0.0
    """

    _horizon = np.arange(421) * 0.2

    _topics = ('pharmacology', 'toxicity', 'ode', 'dosing')

    def __init__(
        self,
        *,
        k: float = 0.5,
        eta: float = 0.05,
        dose: float = 1.0,
        period: float = 7.0,
        width: float = 1.0,
        doses: int = 6,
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
        self.k = k
        self.eta = eta
        self.dose = dose
        self.period = period
        self.width = width
        self.doses = doses

    def _build_system(self) -> System:
        """Return the system of the toxicity a weekly drug accumulates in the body."""
        patient = DrugToxicityElement('patient')
        interactions = [
            DosingInteraction(
                'dosing',
                target='patient',
                state='c',
                dose=self.dose,
                period=self.period,
                width=self.width,
                n_pulses=self.doses,
            ),
            ReactionInteraction(
                'clearance',
                target='patient',
                reactants={'c': 1},
                k=self.k,
            ),
            Interaction('toxicity', roles={'target': 'patient'}, laws=lambda s: [RateLaw(s.target.T, s.target.c)]),
            ReactionInteraction(
                'toxicity_recovery',
                target='patient',
                reactants={'T': 1},
                k=self.eta,
            ),
        ]
        return System(self.label, elements=[patient], interactions=interactions)
