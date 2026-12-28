"""
# Dendritic-cell vaccination with division delays

Under four weekly vaccine doses the tumour still grows toward its capacity of `5 10^9` cells, because regulatory T
cells hold down the adaptive response, which the vaccine starts only after the divisions that maturation takes.
"""

# %%
# The example builds `DelayedDCVaccineSystem` with four weekly one-day doses of `10^6` dendritic cells per day and runs
# for 30 days, from the initial state of the book of Padmanabhan, Meskin, and Al Moustafa (2021). The delays read the
# history of the run, which before the start is the initial state. The observer saves every second frame with the
# default blueprint, whose primary view is the time series of the nine populations.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import log, oo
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

STIFF_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


class DelayedVaccinatedTumourElement(Element):
    """Tumour, natural killer cells, and adaptive immune cells with IL-2.

    The adaptive cells are naive and mature CD8+ cells, dendritic cells, regulatory cells, and helper cells.

    The equations are those of Padmanabhan et al. (4.13) to (4.21), with the delays `tau1`, `tau2`, and `tau3` of one
    division of natural killer, CD8+, and helper cells. Naive CD8+ cells mature after `7 tau2` and naive helper cells
    after `2 tau3`. The tumour is killed by mature CD8+ cells through `a1 x^5 / (g1 + x^5)` with
    `x = log(E) / log(A)`. The vaccine `u` is `dose` for `width` time units every `period` from `start`, `doses`
    times.

    The element holds the states and has no laws of its own. The interactions of `DelayedDCVaccineSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour site.

        A:
            The initial tumour cells.

        ENK:
            The initial natural killer cells.

        ENC:
            The initial naive CD8+ cells.

        E:
            The initial mature CD8+ cells.

        ED:
            The initial dendritic cells.

        C:
            The initial IL-2 concentration.

        ER:
            The initial regulatory T cells.

        ENH:
            The initial naive helper T cells.

        E1H:
            The initial type 1 helper T cells.
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float, RealSet.open(0, oo)] = 500000.0,
        ENK: Annotated[float, RealSet.closed_open(0, oo)] = 44000.0,
        ENC: Annotated[float, RealSet.closed_open(0, oo)] = 120000.0,
        E: Annotated[float, RealSet.open(0, oo)] = 10.0,
        ED: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        C: Annotated[float, RealSet.closed_open(0, oo)] = 48.0,
        ER: Annotated[float, RealSet.closed_open(0, oo)] = 1100000.0,
        ENH: Annotated[float, RealSet.closed_open(0, oo)] = 126000.0,
        E1H: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.A = A
        self.ENK = ENK
        self.ENC = ENC
        self.E = E
        self.ED = ED
        self.C = C
        self.ER = ER
        self.ENH = ENH
        self.E1H = E1H


class DelayedDCVaccineSystem(BaseSystem):
    """A tumour and eight innate and adaptive immune populations under a vaccine.

    The populations divide with delays.

    Natural killer cells divide in `tau1`, CD8+ cells mature after seven divisions `7 tau2`, and naive helper cells
    become type 1 helper cells after two divisions `2 tau3`. Regulatory T cells, driven by the tumour and IL-2, inhibit
    natural killer, CD8+, and helper cells. The book's growth term `m1 ED E` of mature CD8+ cells has no saturation and
    makes them diverge within a day, so it saturates in the dendritic cells as `m1 ED E / (g3 + ED)`, like every other
    term the dendritic cells drive. The book gives no schedule, and the vaccine is a one-day injection of `dose`
    dendritic cells per day every week, 4 times. The constants and initial state are the book's, and with them the
    regulatory T cells hold the adaptive response down, so the tumour grows toward its capacity `b`. Cells are counts,
    IL-2 is in IU/L, and time in days. The system has the tumour `site.A`, the natural killer cells `site.ENK`, the
    naive and mature CD8+ cells `site.ENC` and `site.E`, the dendritic cells `site.ED`, the IL-2 `site.C`, the
    regulatory cells `site.ER`, and the naive and type 1 helper cells `site.ENH` and `site.E1H`.

    Args:
        dose:
            The injection rate of dendritic cells during a dose, 0 for no vaccine.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose.

        start:
            The time of the first dose.

        doses:
            The number of doses.

        tau1:
            The division time of natural killer cells.

        tau2:
            The division time of CD8+ cells.

        tau3:
            The division time of helper cells.

        r1:
            The growth rate of the tumour.

        b:
            The carrying capacity of the tumour.

        a1:
            The maximal kill rate by mature CD8+ cells.

        g1:
            The steepness of the kill by mature CD8+ cells.

        a2:
            The kill rate by natural killer cells.

        s1:
            The influx of natural killer cells.

        d1:
            The death rate of natural killer cells.

        rho1:
            The production rate of natural killer cells by IL-2.

        g2:
            The IL-2 at half production of natural killer cells.

        psi1:
            The inactivation rate of natural killer cells by regulatory cells.

        s2:
            The influx of naive CD8+ cells.

        d2:
            The death rate of naive CD8+ cells.

        rho2:
            The activation rate of naive CD8+ cells by dendritic cells.

        g3:
            The dendritic cells at half activation.

        d3:
            The death rate of mature CD8+ cells.

        rho3:
            The production rate of mature CD8+ cells by dendritic cells.

        m1:
            The proliferation rate of mature CD8+ cells with dendritic cells.

        rho4:
            The proliferation rate of mature CD8+ cells by IL-2.

        g4:
            The squared IL-2 at half proliferation.

        psi2:
            The inactivation rate of mature CD8+ cells by regulatory cells.

        d4:
            The death rate of dendritic cells.

        kappa1:
            The production of dendritic cells from tumour antigen.

        g5:
            The tumour at half production of dendritic cells.

        s3:
            The influx of IL-2.

        d5:
            The decay rate of IL-2.

        rho5:
            The secretion rate of IL-2 by mature CD8+ cells.

        g6:
            The squared mature CD8+ cells at half secretion.

        rho6:
            The secretion rate of IL-2 by type 1 helper cells.

        g7:
            The type 1 helper cells at half secretion.

        s4:
            The influx of regulatory cells.

        d6:
            The death rate of regulatory cells.

        rho7:
            The production rate of regulatory cells by the tumour.

        g8:
            The squared tumour at half production of regulatory cells.

        rho8:
            The production rate of regulatory cells by IL-2.

        g9:
            The IL-2 at half production of regulatory cells.

        s5:
            The influx of naive helper cells.

        d7:
            The death rate of naive helper cells.

        rho9:
            The activation rate of naive helper cells by dendritic cells.

        d8:
            The death rate of type 1 helper cells.

        m2:
            The maturation rate of naive helper cells.

        psi3:
            The inactivation rate of type 1 helper cells by regulatory cells.

        rho10:
            The proliferation rate of type 1 helper cells with dendritic cells.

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
        - Qomlaqi et al. 2017
    """

    _topics = ('immunotherapy', 'delay', 'vaccine', 'dendritic cells', 'regulatory T cells')

    def __init__(
        self,
        *,
        dose: float = 1000000.0,
        period: float = 7.0,
        width: float = 1.0,
        start: float = 0.0,
        doses: int = 4,
        tau1: float = 1.26,
        tau2: float = 0.45,
        tau3: float = 0.47,
        r1: Annotated[float, RealSet.open(0, oo)] = 0.16,
        b: Annotated[float, RealSet.open(0, oo)] = 5000000000.0,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 6.9,
        g1: Annotated[float, RealSet.open(0, oo)] = 3.5,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 7.13e-10,
        s1: Annotated[float, RealSet.closed_open(0, oo)] = 13200.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0412,
        rho1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0668,
        g2: Annotated[float, RealSet.open(0, oo)] = 25000.0,
        psi1: Annotated[float, RealSet.closed_open(0, oo)] = 1e-07,
        s2: Annotated[float, RealSet.closed_open(0, oo)] = 500000.0,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.03,
        rho2: Annotated[float, RealSet.closed_open(0, oo)] = 1.2,
        g3: Annotated[float, RealSet.open(0, oo)] = 10**5.4,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
        rho3: Annotated[float, RealSet.closed_open(0, oo)] = 8.98e-07,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.38,
        rho4: Annotated[float, RealSet.closed_open(0, oo)] = 0.19,
        g4: Annotated[float, RealSet.open(0, oo)] = 6250000.0,
        psi2: Annotated[float, RealSet.closed_open(0, oo)] = 4.3e-07,
        d4: Annotated[float, RealSet.closed_open(0, oo)] = 0.237,
        kappa1: Annotated[float, RealSet.closed_open(0, oo)] = 24380.0,
        g5: Annotated[float, RealSet.open(0, oo)] = 100000.0,
        s3: Annotated[float, RealSet.closed_open(0, oo)] = 280.5,
        d5: Annotated[float, RealSet.closed_open(0, oo)] = 5.5,
        rho5: Annotated[float, RealSet.closed_open(0, oo)] = 1.1,
        g6: Annotated[float, RealSet.open(0, oo)] = 100000000000.0,
        rho6: Annotated[float, RealSet.closed_open(0, oo)] = 4.99,
        g7: Annotated[float, RealSet.open(0, oo)] = 100000.0,
        s4: Annotated[float, RealSet.closed_open(0, oo)] = 321200.0,
        d6: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        rho7: Annotated[float, RealSet.closed_open(0, oo)] = 0.26,
        g8: Annotated[float, RealSet.open(0, oo)] = 4.5e17,
        rho8: Annotated[float, RealSet.closed_open(0, oo)] = 0.399,
        g9: Annotated[float, RealSet.open(0, oo)] = 10**4.4,
        s5: Annotated[float, RealSet.closed_open(0, oo)] = 550000.0,
        d7: Annotated[float, RealSet.closed_open(0, oo)] = 0.03,
        rho9: Annotated[float, RealSet.closed_open(0, oo)] = 1.05,
        d8: Annotated[float, RealSet.closed_open(0, oo)] = 0.44,
        m2: Annotated[float, RealSet.closed_open(0, oo)] = 0.45,
        psi3: Annotated[float, RealSet.closed_open(0, oo)] = 8e-07,
        rho10: Annotated[float, RealSet.closed_open(0, oo)] = 1.4,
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
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start
        self.doses = doses
        self.tau1 = tau1
        self.tau2 = tau2
        self.tau3 = tau3
        self.r1 = r1
        self.b = b
        self.a1 = a1
        self.g1 = g1
        self.a2 = a2
        self.s1 = s1
        self.d1 = d1
        self.rho1 = rho1
        self.g2 = g2
        self.psi1 = psi1
        self.s2 = s2
        self.d2 = d2
        self.rho2 = rho2
        self.g3 = g3
        self.d3 = d3
        self.rho3 = rho3
        self.m1 = m1
        self.rho4 = rho4
        self.g4 = g4
        self.psi2 = psi2
        self.d4 = d4
        self.kappa1 = kappa1
        self.g5 = g5
        self.s3 = s3
        self.d5 = d5
        self.rho5 = rho5
        self.g6 = g6
        self.rho6 = rho6
        self.g7 = g7
        self.s4 = s4
        self.d6 = d6
        self.rho7 = rho7
        self.g8 = g8
        self.rho8 = rho8
        self.g9 = g9
        self.s5 = s5
        self.d7 = d7
        self.rho9 = rho9
        self.d8 = d8
        self.m2 = m2
        self.psi3 = psi3
        self.rho10 = rho10

    def _build_system(self) -> System:
        """Return the system of a tumour and eight innate and adaptive immune populations.

        The cytotoxic priming holds the half saturation `g3` of the dendritic cells as its `km`, the primed expansion
        the delay `tau2`, and the antigen expansion the delay `tau3`, which the other interactions read as
        `s.<label>.<name>`.
        """
        site = DelayedVaccinatedTumourElement('site')
        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'site'},
                constants={'r1': self.r1, 'b': self.b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.A'),
                        rate=s.get_value('r1') * s.get_value('site.A') * log(s.get_value('b') / s.get_value('site.A')),
                    ),
                ],
            ),
            ReactionInteraction(
                'cytotoxic_kill',
                target='site',
                reactants={'A': 1},
                modifiers={'E': 1},
                constants={'a1': self.a1, 'g1': self.g1},
                propensity=lambda s: s.a1
                * (log(s.target.E) / log(s.target.A)) ** 5
                / ((log(s.target.E) / log(s.target.A)) ** 5 + s.g1)
                * s.target.A,
            ),
            ReactionInteraction(
                'nk_kill',
                target='site',
                reactants={'A': 1},
                modifiers={'ENK': 1},
                constants={'a2': self.a2},
                propensity=lambda s: s.a2 * s.target.ENK * s.target.A,
            ),
            DosingInteraction('nk_influx', target='site', state='ENK', dose=self.s1),
            ReactionInteraction(
                'nk_death',
                target='site',
                reactants={'ENK': 1},
                k=self.d1,
            ),
            Interaction(
                'nk_proliferation',
                roles={'target': 'site'},
                constants={'rho1': self.rho1, 'tau1': self.tau1, 'g2': self.g2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.ENK'),
                        rate=s.get_value('rho1')
                        * s.get_value('site.ENK')(t=s.get_value('time') - s.get_value('tau1'))
                        * s.get_value('site.C')(t=s.get_value('time') - s.get_value('tau1'))
                        / (s.get_value('g2') + s.get_value('site.C')(t=s.get_value('time') - s.get_value('tau1'))),
                    ),
                ],
            ),
            ReactionInteraction(
                'nk_suppression',
                target='site',
                reactants={'ENK': 1},
                modifiers={'ER': 1},
                constants={'psi1': self.psi1},
                propensity=lambda s: s.psi1 * s.target.ENK * s.target.ER,
            ),
            DosingInteraction('naive_cytotoxic_influx', target='site', state='ENC', dose=self.s2),
            ReactionInteraction(
                'naive_cytotoxic_death',
                target='site',
                reactants={'ENC': 1},
                k=self.d2,
            ),
            MichaelisMentenInteraction(
                'cytotoxic_priming',
                target='site',
                reactants={'ENC': 1},
                modifiers={'ENC': 1},
                substrate='ED',
                vmax=self.rho2,
                km=self.g3,
            ),
            ReactionInteraction(
                'cytotoxic_death',
                target='site',
                reactants={'E': 1},
                k=self.d3,
            ),
            Interaction(
                'primed_expansion',
                roles={'target': 'site'},
                constants={'rho3': self.rho3, 'tau2': self.tau2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E'),
                        rate=s.get_value('rho3')
                        * s.get_value('site.ENC')(t=s.get_value('time') - 7 * s.get_value('tau2'))
                        * s.get_value('site.ED')(t=s.get_value('time') - 7 * s.get_value('tau2'))
                        / (
                            s.get_value('cytotoxic_priming').km
                            + s.get_value('site.ED')(t=s.get_value('time') - 7 * s.get_value('tau2'))
                        ),
                    ),
                ],
            ),
            Interaction(
                'dendritic_expansion',
                roles={'target': 'site'},
                constants={'m1': self.m1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E'),
                        rate=s.get_value('m1')
                        * s.get_value('site.ED')(t=s.get_value('time') - s.get_value('primed_expansion').tau2)
                        * s.get_value('site.E')(t=s.get_value('time') - s.get_value('primed_expansion').tau2)
                        / (
                            s.get_value('cytotoxic_priming').km
                            + s.get_value('site.ED')(t=s.get_value('time') - s.get_value('primed_expansion').tau2)
                        ),
                    ),
                ],
            ),
            Interaction(
                'il2_expansion',
                roles={'target': 'site'},
                constants={'rho4': self.rho4, 'g4': self.g4},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E'),
                        rate=s.get_value('rho4')
                        * s.get_value('site.E')(t=s.get_value('time') - s.get_value('primed_expansion').tau2)
                        * s.get_value('site.C')(t=s.get_value('time') - s.get_value('primed_expansion').tau2) ** 2
                        / (
                            s.get_value('g4')
                            + s.get_value('site.C')(t=s.get_value('time') - s.get_value('primed_expansion').tau2) ** 2
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'cytotoxic_suppression',
                target='site',
                reactants={'E': 1},
                modifiers={'ER': 1},
                constants={'psi2': self.psi2},
                propensity=lambda s: s.psi2 * s.target.E * s.target.ER,
            ),
            ReactionInteraction(
                'dendritic_death',
                target='site',
                reactants={'ED': 1},
                k=self.d4,
            ),
            MichaelisMentenInteraction(
                'antigen_presentation',
                target='site',
                products={'ED': 1},
                substrate='A',
                vmax=self.kappa1,
                km=self.g5,
            ),
            DosingInteraction(
                'vaccine',
                target='site',
                state='ED',
                dose=self.dose,
                period=self.period,
                width=self.width,
                start=self.start,
                n_pulses=self.doses,
            ),
            DosingInteraction('il2_influx', target='site', state='C', dose=self.s3),
            ReactionInteraction(
                'il2_loss',
                target='site',
                reactants={'C': 1},
                k=self.d5,
            ),
            Interaction(
                'cytotoxic_secretion',
                roles={'target': 'site'},
                constants={'rho5': self.rho5, 'g6': self.g6},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.C'),
                        rate=s.get_value('rho5')
                        * s.get_value('site.E') ** 2
                        * s.get_value('site.C')
                        / (s.get_value('g6') + s.get_value('site.E') ** 2),
                    ),
                ],
            ),
            MichaelisMentenInteraction(
                'helper_secretion',
                target='site',
                products={'C': 1},
                modifiers={'C': 1},
                substrate='E1H',
                vmax=self.rho6,
                km=self.g7,
            ),
            DosingInteraction('regulatory_influx', target='site', state='ER', dose=self.s4),
            ReactionInteraction(
                'regulatory_death',
                target='site',
                reactants={'ER': 1},
                k=self.d6,
            ),
            Interaction(
                'antigen_expansion',
                roles={'target': 'site'},
                constants={'rho7': self.rho7, 'tau3': self.tau3, 'g8': self.g8},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.ER'),
                        rate=s.get_value('rho7')
                        * s.get_value('site.ER')(t=s.get_value('time') - s.get_value('tau3'))
                        * s.get_value('site.A')(t=s.get_value('time') - s.get_value('tau3')) ** 2
                        / (s.get_value('g8') + s.get_value('site.A')(t=s.get_value('time') - s.get_value('tau3')) ** 2),
                    ),
                ],
            ),
            Interaction(
                'il2_regulatory_expansion',
                roles={'target': 'site'},
                constants={'rho8': self.rho8, 'g9': self.g9},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.ER'),
                        rate=s.get_value('rho8')
                        * s.get_value('site.ER')(t=s.get_value('time') - s.get_value('antigen_expansion').tau3)
                        * s.get_value('site.C')(t=s.get_value('time') - s.get_value('antigen_expansion').tau3)
                        / (
                            s.get_value('g9')
                            + s.get_value('site.C')(t=s.get_value('time') - s.get_value('antigen_expansion').tau3)
                        ),
                    ),
                ],
            ),
            DosingInteraction('naive_helper_influx', target='site', state='ENH', dose=self.s5),
            ReactionInteraction(
                'naive_helper_death',
                target='site',
                reactants={'ENH': 1},
                k=self.d7,
            ),
            MichaelisMentenInteraction(
                'helper_priming',
                target='site',
                reactants={'ENH': 1},
                modifiers={'ENH': 1},
                substrate='ED',
                vmax=self.rho9,
                km=lambda s: s.cytotoxic_priming.km,
            ),
            ReactionInteraction(
                'helper_death',
                target='site',
                reactants={'E1H': 1},
                k=self.d8,
            ),
            Interaction(
                'primed_helper_expansion',
                roles={'target': 'site'},
                constants={'m2': self.m2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E1H'),
                        rate=s.get_value('m2')
                        * s.get_value('site.ED')(t=s.get_value('time') - 2 * s.get_value('antigen_expansion').tau3)
                        * s.get_value('site.ENH')(t=s.get_value('time') - 2 * s.get_value('antigen_expansion').tau3)
                        / (
                            s.get_value('cytotoxic_priming').km
                            + s.get_value('site.ED')(t=s.get_value('time') - 2 * s.get_value('antigen_expansion').tau3)
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'helper_suppression',
                target='site',
                reactants={'E1H': 1},
                modifiers={'ER': 1},
                constants={'psi3': self.psi3},
                propensity=lambda s: s.psi3 * s.target.ER * s.target.E1H,
            ),
            Interaction(
                'helper_expansion',
                roles={'target': 'site'},
                constants={'rho10': self.rho10},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E1H'),
                        rate=s.get_value('rho10')
                        * s.get_value('site.ED')(t=s.get_value('time') - s.get_value('antigen_expansion').tau3)
                        * s.get_value('site.E')(t=s.get_value('time') - s.get_value('antigen_expansion').tau3)
                        / (
                            s.get_value('cytotoxic_priming').km
                            + s.get_value('site.ED')(t=s.get_value('time') - s.get_value('antigen_expansion').tau3)
                        ),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[site, *interactions], solver=STIFF_SOLVER)


SYSTEM = 'delayed_dc_vaccine'

solver = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    DelayedDCVaccineSystem()
    .set_params(solver=solver)
    .prepare()
    .simulate(horizon=np.arange(301) * 0.1, observers=[observer])
)

# %%
# The lag of two divisions
# ------------------------
# The gain of type 1 helper cells over an unvaccinated run should stay at 0 until one helper division `tau3`, stay
# small until two divisions `2 tau3`, when the first vaccinated naive helper cells mature, and then rise steeply.

vaccinated = trajectory
unvaccinated = (
    DelayedDCVaccineSystem(dose=0.0).set_params(solver=solver).prepare().simulate(horizon=np.arange(301) * 0.1)
)
early = DelayedDCVaccineSystem().set_params(solver=solver).prepare().simulate(horizon=np.arange(101) * 0.02)
early_unvaccinated = (
    DelayedDCVaccineSystem(dose=0.0).set_params(solver=solver).prepare().simulate(horizon=np.arange(101) * 0.02)
)
fig, (lag, cells) = plt.subplots(1, 2, figsize=(10, 4))
lag.plot(
    early.times,
    early.get_values('site.E1H') - early_unvaccinated.get_values('site.E1H'),
    label='gain of type 1 helper cells',
)
lag.axvline(0.47, color='grey', linestyle=':', label='one division tau3')
lag.axvline(0.94, color='black', linestyle='--', label='two divisions 2 tau3')
lag.set_xlabel('time (days)')
lag.set_ylabel('cells')
lag.set_title('The helper response lags the first dose')
lag.legend()
for state, name in (('ED', 'dendritic cells'), ('E1H', 'type 1 helper cells'), ('ER', 'regulatory T cells')):
    cells.semilogy(vaccinated.times, vaccinated.get_values(f'site.{state}'), label=name)
cells.semilogy(
    unvaccinated.times,
    unvaccinated.get_values('site.ED'),
    color='grey',
    linestyle=':',
    label='unvaccinated DCs',
)
cells.set_xlabel('time (days)')
cells.set_ylabel('cells')
cells.set_title('Weekly doses and the populations they drive')
cells.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The type 1 helper cells ignore the vaccine for one division and respond strongly after two.


def _run(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF_SOLVER).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(DelayedDCVaccineSystem(solver=solver))
untreated = _run(DelayedDCVaccineSystem(dose=0.0), until=1.5, dt=0.05)
vaccinated = _run(DelayedDCVaccineSystem(), until=1.5, dt=0.05)
gain = vaccinated.get_values('site.E1H') - untreated.get_values('site.E1H')
times = untreated.times
assert np.all(np.abs(gain[times < 0.47]) < 1e-6)
assert gain[np.isclose(times, 0.9)][0] < 10.0
assert gain[np.isclose(times, 1.5)][0] > 1e4
