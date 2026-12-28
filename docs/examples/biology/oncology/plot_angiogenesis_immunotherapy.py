"""
# Bevacizumab and atezolizumab against a vascularized tumour

Every three weeks both drugs are infused, the vasculature collapses step by step, the effector cells rise, and the
tumour shrinks to about a third of its initial volume.
"""

# %%
# The example builds `AngiogenesisImmunotherapySystem` with the renal cell carcinoma of Teles and Lemos: a tumour of
# 5000 mm³ on a vasculature of 625 mm³, under 15 mg per kg of bevacizumab and 20 mg per kg of atezolizumab every 21
# days. The observer saves every second frame with the default blueprint, whose primary view is the time series of the
# tumour, the vasculature, the effector cells, and the drugs.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, log, oo
from sage.sets.real_set import RealSet

from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class AngiogenesisImmunotherapyTumourElement(Element):
    """Tumour, vasculature, and effector cells under bevacizumab and atezolizumab.

    The tumour develops resistance.

    The tumour `A` grows by the Hahnfeldt law toward its vascular capacity `Vb` and effector cells `E` kill it. The
    capacity is stimulated and inhibited by the tumour and destroyed by the antiangiogenic effect `UAn`, and the
    immunotherapy effect `UIm` boosts the effector cells. Each drug follows a two-compartment system with central amount
    `c` and peripheral amount `q`, in mg per kg, infused for `width` days every `period` days. Its effect is
    `c^g / ((f U50)^g + c^g)`, where `f = 1 + delta_r R` and `R` integrates `max(0, u_theta - c)`, so the drug loses
    potency while its concentration stays low. Volumes are in mm³, and time is in days.

    The element holds the states and has no laws of its own. The interactions of `AngiogenesisImmunotherapySystem` hold
    the constants.

    Args:
        label:
            The label of the tumour.

        A:
            The initial tumour volume.

        Vb:
            The initial vascular capacity.

        E:
            The initial effector cells, dimensionless.

        c_an:
            The initial central amount of the antiangiogenic drug.

        q_an:
            The initial peripheral amount of the antiangiogenic drug.

        R_an:
            The initial resistance integral of the antiangiogenic drug.

        c_im:
            The initial central amount of the immunotherapeutic drug.

        q_im:
            The initial peripheral amount of the immunotherapeutic drug.

        R_im:
            The initial resistance integral of the immunotherapeutic drug.
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float, RealSet.open(0, oo)] = 5000.0,
        Vb: Annotated[float, RealSet.open(0, oo)] = 625.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        c_an: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        q_an: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R_an: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        c_im: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        q_im: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R_im: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.A = A
        self.Vb = Vb
        self.E = E
        self.c_an = c_an
        self.q_an = q_an
        self.R_an = R_an
        self.c_im = c_im
        self.q_im = q_im
        self.R_im = R_im


def _get_total_toxicity(s: SimpleNamespace) -> Expression:
    """Return the mean toxicity of the antiangiogenic and the immunotherapeutic drug."""
    tumour = s.tumour
    return (
        _get_toxicity(tumour.c_an, s.elimination_an.tox_an) + _get_toxicity(tumour.c_im, s.elimination_im.tox_im)
    ) / 2


def _get_toxicity(concentration: Expression, scale: Expression) -> Expression:
    """Return a toxicity linear in a low concentration and exponential in a high one.

    The toxicity is `exp(c / scale) - 1`.
    """
    return exp(concentration / scale) - 1


class AngiogenesisImmunotherapySystem(BaseSystem):
    """The Hahnfeldt tumour with effector cells under bevacizumab and atezolizumab.

    The drugs are given every three weeks.

    Each drug alone holds the tumour or slows it, and together they shrink it. The drug amounts follow the
    two-compartment system whose bolus solution is the book's closed form, with the elimination rate `k10 = alpha beta /
    k21`. The effector cells grow as `r1 (A - c1 A^2) E`, so `1 / c1` is the volume above which the tumour suppresses
    them. The drug effects in the vasculature and effector balances are the saturating effects of the book's
    pharmacodynamics. The resistance capacity `delta_r = 0.01` and its threshold `u_theta = 5` mg per kg are a choice,
    since the book gives none. The toxicity of each drug is `exp(c / tox) - 1`, linear for a low amount and exponential
    for a high one, and the observable `toxicity` is the mean of both. Volumes are in mm³, drug amounts in mg per kg,
    and time is in days. The system has the tumour `tumour.A`, the capacity `tumour.Vb`, the effector cells `tumour.E`,
    the drug amounts `tumour.c_an` and `tumour.c_im`, and the observable `toxicity`.

    Args:
        A:
            The initial tumour volume.

        Vb:
            The initial vascular capacity.

        E:
            The initial effector cells, dimensionless.

        dose_an:
            The dose of bevacizumab, in mg per kg, 0 for immunotherapy alone.

        dose_im:
            The dose of atezolizumab, in mg per kg, 0 for antiangiogenic therapy alone.

        a2:
            The highest destruction rate of the vasculature by bevacizumab, in the book's range of 1.35 to 11.25.

        a3:
            The highest boost of effector cells by atezolizumab, in the book's range of 0.1 to 0.5.

        period:
            The time between doses.

        doses:
            The number of doses.

        v1:
            The growth constant of the tumour.

        v2:
            The spontaneous loss of vasculature.

        a1:
            The kill rate of the tumour by effector cells.

        xi_s:
            The stimulation of the vasculature by the tumour.

        xi_i:
            The inhibition of the vasculature by the tumour.

        r1:
            The proliferation rate of effector cells.

        c1:
            The inverse of the tumour volume above which the tumour suppresses the effector cells.

        d1:
            The death rate of effector cells.

        s_e:
            The influx of effector cells.

        k12_an:
            The rate from the central to the peripheral compartment of the antiangiogenic drug.

        k21_an:
            The rate from the peripheral to the central compartment of the antiangiogenic drug.

        k12_im:
            The rate from the central to the peripheral compartment of the immunotherapeutic drug.

        k21_im:
            The rate from the peripheral to the central compartment of the immunotherapeutic drug.

        g:
            The steepness of the drug effects.

        delta_r:
            The capacity of the tumour to resist the drugs.

        u_theta:
            The amount below which resistance develops.

        alpha_an:
            The distribution rate of the antiangiogenic drug.

        beta_an:
            The elimination rate of the antiangiogenic drug.

        u50_an:
            The amount of antiangiogenic drug of half effect before resistance.

        alpha_im:
            The distribution rate of the immunotherapeutic drug.

        beta_im:
            The elimination rate of the immunotherapeutic drug.

        u50_im:
            The amount of immunotherapeutic drug of half effect before resistance.

        width:
            The duration of an infusion.

        tox_an:
            The amount of antiangiogenic drug at which its toxicity turns exponential.

        tox_im:
            The amount of immunotherapeutic drug at which its toxicity turns exponential.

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
        - Teles and Lemos 2019
        - Hahnfeldt et al. 1999
    """

    _topics = (
        'antiangiogenic therapy',
        'immunotherapy',
        'combination therapy',
        'pharmacokinetics',
        'resistance',
        'ode',
    )

    def __init__(
        self,
        *,
        A: float = 5000.0,
        Vb: float = 625.0,
        E: float = 0.1,
        dose_an: float = 15.0,
        dose_im: float = 20.0,
        a2: float = 1.35,
        a3: float = 0.1,
        period: float = 21.0,
        doses: int = 6,
        v1: Annotated[float, RealSet.closed_open(0, oo)] = 0.025,
        v2: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        xi_s: Annotated[float, RealSet.closed_open(0, oo)] = 8.7,
        xi_i: Annotated[float, RealSet.closed_open(0, oo)] = 0.00873,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 3e-05,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0005,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.37451,
        s_e: Annotated[float, RealSet.closed_open(0, oo)] = 0.15,
        k12_an: Annotated[float, RealSet.closed_open(0, oo)] = 0.223,
        k21_an: Annotated[float, RealSet.open(0, oo)] = 0.215,
        k12_im: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        k21_im: Annotated[float, RealSet.open(0, oo)] = 0.2455,
        g: Annotated[float, RealSet.open(0, oo)] = 1.0,
        delta_r: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        u_theta: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        alpha_an: Annotated[float, RealSet.open(0, oo)] = 0.4811,
        beta_an: Annotated[float, RealSet.open(0, oo)] = 0.0348,
        u50_an: Annotated[float, RealSet.open(0, oo)] = 11.4274,
        alpha_im: Annotated[float, RealSet.open(0, oo)] = 0.5827,
        beta_im: Annotated[float, RealSet.open(0, oo)] = 0.0271,
        u50_im: Annotated[float, RealSet.open(0, oo)] = 7.1903,
        width: float = 1 / 24,
        tox_an: Annotated[float, RealSet.open(0, oo)] = 10.0,
        tox_im: Annotated[float, RealSet.open(0, oo)] = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('toxicity', _get_total_toxicity),),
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
        self.E = E
        self.dose_an = dose_an
        self.dose_im = dose_im
        self.a2 = a2
        self.a3 = a3
        self.period = period
        self.doses = doses
        self.v1 = v1
        self.v2 = v2
        self.a1 = a1
        self.xi_s = xi_s
        self.xi_i = xi_i
        self.r1 = r1
        self.c1 = c1
        self.d1 = d1
        self.s_e = s_e
        self.k12_an = k12_an
        self.k21_an = k21_an
        self.k12_im = k12_im
        self.k21_im = k21_im
        self.g = g
        self.delta_r = delta_r
        self.u_theta = u_theta
        self.alpha_an = alpha_an
        self.beta_an = beta_an
        self.u50_an = u50_an
        self.alpha_im = alpha_im
        self.beta_im = beta_im
        self.u50_im = u50_im
        self.width = width
        self.tox_an = tox_an
        self.tox_im = tox_im

    @staticmethod
    def _get_drug_effect(shape: SimpleNamespace, u50: Expression, c: Expression, R: Expression) -> Expression:
        """Return the Emax effect of a drug of concentration `c` and resistance `R`.

        The resistance shifts its half-effect concentration `u50`, and `shape` holds the Hill exponent `g` and the shift
        `delta_r`, which the pruning holds.
        """
        effect: Expression = c**shape.g / (((1 + shape.delta_r * R) * u50) ** shape.g + c**shape.g)
        return effect

    def _build_system(self) -> System:
        """Return the system of the Hahnfeldt tumour.

        The pruning holds the Hill exponent `g` and the shift `delta_r` of both drug effects, the redistributions hold
        the rates `k21_an` and `k21_im` that the eliminations divide by, and the resistance of the antiangiogenic drug
        holds the threshold `u_theta`, which the other interactions read as `s.<label>.<name>`.
        """
        tumour = AngiogenesisImmunotherapyTumourElement(
            'tumour',
            A=self.A,
            Vb=self.Vb,
            E=self.E,
        )
        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'tumour'},
                constants={'v1': self.v1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.A'),
                        rate=-s.get_value('v1')
                        * s.get_value('tumour.A')
                        * log(s.get_value('tumour.A') / s.get_value('tumour.Vb')),
                    ),
                ],
            ),
            ReactionInteraction(
                'immune_kill',
                target='tumour',
                reactants={'A': 1},
                modifiers={'E': 1},
                constants={'a1': self.a1},
                propensity=lambda s: s.a1 * s.target.A * s.target.E,
            ),
            ReactionInteraction(
                'vessel_loss',
                target='tumour',
                reactants={'Vb': 1},
                k=self.v2,
            ),
            Interaction(
                'stimulation',
                roles={'target': 'tumour'},
                constants={'xi_s': self.xi_s},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('tumour.Vb'), rate=s.get_value('xi_s') * s.get_value('tumour.A')),
                ],
            ),
            ReactionInteraction(
                'inhibition',
                target='tumour',
                reactants={'Vb': 1},
                constants={'xi_i': self.xi_i},
                propensity=lambda s: s.xi_i * s.target.Vb * s.target.A ** (2 / 3),
            ),
            ReactionInteraction(
                'pruning',
                target='tumour',
                reactants={'Vb': 1},
                constants={'g': self.g, 'delta_r': self.delta_r, 'a2': self.a2, 'u50': self.u50_an},
                propensity=lambda s: s.a2 * s.target.Vb * self._get_drug_effect(s, s.u50, s.target.c_an, s.target.R_an),
            ),
            Interaction(
                'immune_growth',
                roles={'target': 'tumour'},
                constants={'r1': self.r1, 'c1': self.c1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.E'),
                        rate=s.get_value('r1')
                        * (s.get_value('tumour.A') - s.get_value('c1') * s.get_value('tumour.A') ** 2)
                        * s.get_value('tumour.E'),
                    ),
                ],
            ),
            ReactionInteraction(
                'immune_death',
                target='tumour',
                reactants={'E': 1},
                k=self.d1,
            ),
            Interaction(
                'immune_source',
                roles={'target': 'tumour'},
                constants={'s_e': self.s_e},
                laws=lambda s: [DynamicLaw(target=s.get_value('tumour.E'), rate=s.get_value('s_e'))],
            ),
            Interaction(
                'immune_boost',
                roles={'target': 'tumour'},
                constants={'a3': self.a3, 'u50': self.u50_im},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.E'),
                        rate=s.get_value('a3')
                        * s.get_value('tumour.E')
                        * self._get_drug_effect(
                            s.get_value('pruning'),
                            s.get_value('u50'),
                            s.get_value('tumour.c_im'),
                            s.get_value('tumour.R_im'),
                        ),
                    ),
                ],
            ),
            DosingInteraction(
                'dosing_an',
                target='tumour',
                state='c_an',
                dose=self.dose_an / self.width,
                period=self.period,
                width=self.width,
                n_pulses=self.doses,
            ),
            Interaction(
                'elimination_an',
                roles={'target': 'tumour'},
                constants={'alpha_an': self.alpha_an, 'beta_an': self.beta_an, 'tox_an': self.tox_an},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.c_an'),
                        rate=-s.get_value('alpha_an')
                        * s.get_value('beta_an')
                        / s.get_value('redistribution_an').k
                        * s.get_value('tumour.c_an'),
                    ),
                ],
            ),
            ReactionInteraction(
                'distribution_an',
                target='tumour',
                reactants={'c_an': 1},
                products={'q_an': 1},
                k=self.k12_an,
            ),
            ReactionInteraction(
                'redistribution_an',
                target='tumour',
                reactants={'q_an': 1},
                products={'c_an': 1},
                k=self.k21_an,
            ),
            Interaction(
                'resistance_an',
                roles={'target': 'tumour'},
                constants={'u_theta': self.u_theta},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.R_an'),
                        rate=where(
                            s.get_value('tumour.c_an') < s.get_value('u_theta'),
                            s.get_value('u_theta') - s.get_value('tumour.c_an'),
                            0,
                        ),
                    ),
                ],
            ),
            DosingInteraction(
                'dosing_im',
                target='tumour',
                state='c_im',
                dose=self.dose_im / self.width,
                period=self.period,
                width=self.width,
                n_pulses=self.doses,
            ),
            Interaction(
                'elimination_im',
                roles={'target': 'tumour'},
                constants={'alpha_im': self.alpha_im, 'beta_im': self.beta_im, 'tox_im': self.tox_im},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.c_im'),
                        rate=-s.get_value('alpha_im')
                        * s.get_value('beta_im')
                        / s.get_value('redistribution_im').k
                        * s.get_value('tumour.c_im'),
                    ),
                ],
            ),
            ReactionInteraction(
                'distribution_im',
                target='tumour',
                reactants={'c_im': 1},
                products={'q_im': 1},
                k=self.k12_im,
            ),
            ReactionInteraction(
                'redistribution_im',
                target='tumour',
                reactants={'q_im': 1},
                products={'c_im': 1},
                k=self.k21_im,
            ),
            Interaction(
                'resistance_im',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.R_im'),
                        rate=where(
                            s.get_value('tumour.c_im') < s.get_value('resistance_an').u_theta,
                            s.get_value('resistance_an').u_theta - s.get_value('tumour.c_im'),
                            0,
                        ),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'angiogenesis_immunotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
combined = AngiogenesisImmunotherapySystem().prepare().simulate(horizon=np.arange(301) * 0.5, observers=[observer])

# %%
# Each drug alone and both together
# ---------------------------------
# Untreated, the tumour grows toward its vascular capacity. Bevacizumab alone should hold it near its initial volume
# and atezolizumab alone should slow it, while the combination should shrink it. The toxicity peaks at every infusion
# and the drug amounts fall between doses.

arms = {
    'untreated': AngiogenesisImmunotherapySystem(dose_an=0.0, dose_im=0.0),
    'bevacizumab alone': AngiogenesisImmunotherapySystem(dose_im=0.0),
    'atezolizumab alone': AngiogenesisImmunotherapySystem(dose_an=0.0),
}
fig, (tumour, toxicity) = plt.subplots(1, 2, figsize=(10, 4))
for name, arm in arms.items():
    trajectory = arm.prepare().simulate(horizon=np.arange(301) * 0.5)
    tumour.plot(trajectory.times, trajectory.get_values('tumour.A'), label=name)
tumour.plot(combined.times, combined.get_values('tumour.A'), label='combination', color='black')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour volume (mm³)')
tumour.set_title('The combination shrinks the tumour')
tumour.legend()
toxicity.plot(combined.times, combined.get_values('toxicity'), color='black', label='mean toxicity')
toxicity.plot(combined.times, combined.get_values('tumour.c_an') / 15, label='bevacizumab / dose')
toxicity.plot(combined.times, combined.get_values('tumour.c_im') / 20, label='atezolizumab / dose')
toxicity.set_xlabel('time (days)')
toxicity.set_ylabel('toxicity and relative amount')
toxicity.set_title('Doses every three weeks')
toxicity.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# A dose follows the two-compartment closed form, and the resistance integrates the amounts below its threshold.

PRECISE = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-6)


def _run(system, until, dt, solver=None):
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    system = system if solver is None else system.set_params(solver=solver)
    return system.prepare().simulate(np.arange(round(until / dt) + 1) * dt)


check_system(AngiogenesisImmunotherapySystem())
run = _run(AngiogenesisImmunotherapySystem(doses=1), until=20.0, dt=0.05, solver=PRECISE)
times, amount = run.times, run.get_values('tumour.c_an')
alpha, beta, k21, dose = 0.4811, 0.0348, 0.215, 15.0
later = times >= 1.0
elapsed = times[later] - 1 / 48
exact = dose * ((alpha - k21) * np.exp(-alpha * elapsed) + (k21 - beta) * np.exp(-beta * elapsed)) / (alpha - beta)
assert np.allclose(amount[later], exact, rtol=1e-2)
shortfall = np.maximum(0.0, 5.0 - amount[later])
integral = np.concatenate([[0.0], np.cumsum((shortfall[1:] + shortfall[:-1]) / 2 * np.diff(times[later]))])
resistance = run.get_values('tumour.R_an')[later]
assert np.allclose(resistance - resistance[0], integral, atol=1e-3)
assert integral[-1] > 1.0
