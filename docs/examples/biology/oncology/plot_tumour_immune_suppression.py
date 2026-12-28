"""
# Tumour-immune suppression

At a moderate antigenicity the tumour and the T cells oscillate: the tumour grows to about `3 10^6` cells, the T cells
it recruits cut it back, and it regrows once regulatory T cells, IL-10, and TGF-beta have damped the response.
"""

# %%
# The example builds `TumourImmuneSuppressionSystem` with an antigenicity of `10^-3` and runs for 200 days from a single
# tumour cell. The observer saves every frame with the default blueprint, whose primary view is the time series of the
# tumour, the immune cells, and the cytokines.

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
from skcomplex.components.laws.utils import hill
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

STIFF_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


class SuppressedTumourElement(Element):
    """Tumour, dendritic cells, T cells, and cytokines.

    The T cells are proliferating and active, and the cytokines are IL-2, IL-10, and TGF-beta.

    The equations are those of Padmanabhan et al. (4.22) to (4.33). The tumour grows by the smooth minimum
    `A / ((1 / r1)^p + (A^(1 - n) / r2)^p)^(1/p)` of exponential and power growth and is killed through its fraction
    `A* = A / (1 + (A^(1 - q) / g3)^p)^(1/p)` accessible to the cytotoxic T cells `E`, at the rate
    `a1 A* E / (E + A* / g1 + ER / g2) / (1 + C3 / C3_50)`. Antigen matures unlicensed dendritic cells, which helper
    memory cells license, and dendritic cells recruit the memory pools `EMC`, `EMH`, and `EMR` into proliferating
    cytotoxic, helper, and regulatory cells, which IL-2 matures. IL-10 and TGF-beta, from regulatory and tumour cells,
    suppress maturation, IL-2 production, and killing, and TGF-beta converts helper into regulatory cells.

    The element holds the states and has no laws of its own. The interactions of `TumourImmuneSuppressionSystem` hold
    the constants.

    Args:
        label:
            The label of the tumour site.

        A:
            The initial tumour cells.

        EUD:
            The initial unlicensed dendritic cells.

        ED:
            The initial licensed dendritic cells.

        EPC:
            The initial proliferating cytotoxic T cells.

        E:
            The initial active cytotoxic T cells.

        EPH:
            The initial proliferating helper T cells.

        EH:
            The initial active helper T cells.

        EPR:
            The initial proliferating regulatory T cells.

        ER:
            The initial active regulatory T cells.

        C1:
            The initial IL-2 concentration.

        C2:
            The initial IL-10 concentration.

        C3:
            The initial TGF-beta concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float, RealSet.open(0, oo)] = 1.0,
        EUD: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        ED: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        EPC: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        EPH: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        EH: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        EPR: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        ER: Annotated[float, RealSet.closed_open(0, oo)] = 1e-05,
        C1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.A = A
        self.EUD = EUD
        self.ED = ED
        self.EPC = EPC
        self.E = E
        self.EPH = EPH
        self.EH = EH
        self.EPR = EPR
        self.ER = ER
        self.C1 = C1
        self.C2 = C2
        self.C3 = C3


class TumourImmuneSuppressionSystem(BaseSystem):
    """A tumour against dendritic, cytotoxic, helper, and regulatory T cells.

    The cells act with IL-2, IL-10, and TGF-beta.

    A tumour of one cell grows exponentially, then as a power of its size, and only its accessible fraction is killed.
    Its antigen matures dendritic cells, which recruit T cells from the memory pools, and the regulatory cells with
    IL-10 and TGF-beta suppress the response. A weakly antigenic tumour escapes, a moderately antigenic one oscillates,
    and a strongly antigenic one is held to a few cells. The book's growth rows are garbled, and the exponential rate is
    read as 0.333 per day and the power coefficient as 333 cells^(1/2) per day, within the book's range 100 to 1000, so
    the growth turns from exponential to power at `10^6` cells. The book gives no memory pools, which are taken as
    constant at `10^4` cells each. The other constants are the book's, the initial immune cells are `10^-5`, cells are
    counts, cytokines in ng/ml, and time in days. The system has the tumour `site.A`, the dendritic cells `site.EUD` and
    `site.ED`, the T cells `site.EPC`, `site.E`, `site.EPH`, `site.EH`, `site.EPR`, and `site.ER`, and the cytokines
    `site.C1`, `site.C2`, and `site.C3`.

    Args:
        alpha_a:
            The antigenicity of the tumour, in the book's range `10^-5` to `10^5`.

        r1:
            The exponential growth rate of the tumour.

        r2:
            The power growth coefficient of the tumour.

        EMC:
            The memory cytotoxic T cells.

        EMH:
            The memory helper T cells.

        EMR:
            The memory regulatory T cells.

        n:
            The exponent of the power growth.

        p:
            The smoothness of the transitions.

        q:
            The exponent of the accessible fraction of a large tumour.

        a1:
            The maximal kill rate of tumour cells.

        g1:
            The ratio of tumour to cytotoxic cells at half kill.

        g2:
            The ratio of regulatory to cytotoxic cells at half kill.

        g3:
            The size scale of the accessible fraction.

        C3_50:
            The TGF-beta at half kill.

        C2_50:
            The IL-10 at half dendritic maturation.

        ER_50:
            The regulatory cells at half dendritic maturation.

        lambda_a:
            The licensing rate of dendritic cells.

        d1:
            The death rate of unlicensed dendritic cells.

        d2:
            The death rate of licensed dendritic cells.

        a2:
            The recruitment rate of proliferating cytotoxic cells.

        g4:
            The steepness of the recruitment by dendritic cells.

        d3:
            The death rate of proliferating cytotoxic cells.

        a3:
            The maturation rate of cytotoxic cells.

        EC1_50:
            The IL-2 at half maturation.

        EC3_50:
            The TGF-beta at half maturation.

        d4:
            The death rate of active cytotoxic cells.

        a4:
            The recruitment rate of proliferating helper cells.

        d5:
            The death rate of proliferating helper cells.

        a5:
            The maturation rate of helper cells.

        a6:
            The conversion rate of helper into regulatory cells.

        g5:
            The TGF-beta at half conversion.

        d6:
            The death rate of active helper cells.

        a7:
            The recruitment rate of proliferating regulatory cells.

        d7:
            The death rate of proliferating regulatory cells.

        a8:
            The maturation rate of regulatory cells.

        d8:
            The death rate of active regulatory cells.

        a9:
            The IL-2 production by helper cells.

        CC2_50:
            The IL-10 at half suppression of IL-2.

        CC3_50:
            The TGF-beta at half suppression of IL-2.

        tau1:
            The lifetime of IL-2.

        r3:
            The IL-10 production by regulatory cells.

        r4:
            The IL-10 production by tumour cells.

        tau2:
            The lifetime of IL-10.

        r5:
            The TGF-beta production by regulatory cells.

        r6:
            The TGF-beta production by tumour cells.

        tau3:
            The lifetime of TGF-beta.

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
        - Robertson-Tessi, El-Kareh, and Goriely 2012
    """

    _topics = ('immunotherapy', 'ode', 'immunosuppression', 'cytokines', 'antigenicity')

    def __init__(
        self,
        *,
        alpha_a: float = 0.001,
        r1: float = 0.333,
        r2: float = 333.0,
        EMC: float = 10000.0,
        EMH: float = 10000.0,
        EMR: float = 10000.0,
        n: Annotated[float, RealSet.open(0, oo)] = 0.5,
        p: Annotated[float, RealSet.open(0, oo)] = 3.0,
        q: Annotated[float, RealSet.open(0, oo)] = 2 / 3,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        g1: Annotated[float, RealSet.open(0, oo)] = 1.2,
        g2: Annotated[float, RealSet.open(0, oo)] = 11.0,
        g3: Annotated[float, RealSet.open(0, oo)] = 100.0,
        C3_50: Annotated[float, RealSet.open(0, oo)] = 3.5,
        C2_50: Annotated[float, RealSet.open(0, oo)] = 0.4,
        ER_50: Annotated[float, RealSet.open(0, oo)] = 20000000.0,
        lambda_a: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.14,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 23.0,
        g4: Annotated[float, RealSet.open(0, oo)] = 0.33,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 16.0,
        EC1_50: Annotated[float, RealSet.open(0, oo)] = 0.3,
        EC3_50: Annotated[float, RealSet.open(0, oo)] = 2.9,
        d4: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        a4: Annotated[float, RealSet.closed_open(0, oo)] = 9.9,
        d5: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        a5: Annotated[float, RealSet.closed_open(0, oo)] = 1.9,
        a6: Annotated[float, RealSet.closed_open(0, oo)] = 0.022,
        g5: Annotated[float, RealSet.open(0, oo)] = 1.7,
        d6: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        a7: Annotated[float, RealSet.closed_open(0, oo)] = 5.1,
        d7: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        a8: Annotated[float, RealSet.closed_open(0, oo)] = 2.1,
        d8: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        a9: Annotated[float, RealSet.closed_open(0, oo)] = 1.7e-05,
        CC2_50: Annotated[float, RealSet.open(0, oo)] = 0.75,
        CC3_50: Annotated[float, RealSet.open(0, oo)] = 0.9,
        tau1: Annotated[float, RealSet.open(0, oo)] = 0.08,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 1.4e-08,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 1.3e-10,
        tau2: Annotated[float, RealSet.open(0, oo)] = 0.05,
        r5: Annotated[float, RealSet.closed_open(0, oo)] = 1.8e-08,
        r6: Annotated[float, RealSet.closed_open(0, oo)] = 1.1e-07,
        tau3: Annotated[float, RealSet.open(0, oo)] = 0.07,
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
        self.alpha_a = alpha_a
        self.r1 = r1
        self.r2 = r2
        self.EMC = EMC
        self.EMH = EMH
        self.EMR = EMR
        self.n = n
        self.p = p
        self.q = q
        self.a1 = a1
        self.g1 = g1
        self.g2 = g2
        self.g3 = g3
        self.C3_50 = C3_50
        self.C2_50 = C2_50
        self.ER_50 = ER_50
        self.lambda_a = lambda_a
        self.d1 = d1
        self.d2 = d2
        self.a2 = a2
        self.g4 = g4
        self.d3 = d3
        self.a3 = a3
        self.EC1_50 = EC1_50
        self.EC3_50 = EC3_50
        self.d4 = d4
        self.a4 = a4
        self.d5 = d5
        self.a5 = a5
        self.a6 = a6
        self.g5 = g5
        self.d6 = d6
        self.a7 = a7
        self.d7 = d7
        self.a8 = a8
        self.d8 = d8
        self.a9 = a9
        self.CC2_50 = CC2_50
        self.CC3_50 = CC3_50
        self.tau1 = tau1
        self.r3 = r3
        self.r4 = r4
        self.tau2 = tau2
        self.r5 = r5
        self.r6 = r6
        self.tau3 = tau3

    def _build_system(self) -> System:
        """Return the system of a tumour against dendritic.

        The tumour growth holds `p`, the kill holds `q` and `g3`, the licensing holds `EMH`, the cytotoxic priming holds
        `EMC`, `EMR`, and `g4`, and the cytotoxic maturation holds `EC1_50` and `EC3_50`, which the other interactions
        read as `s.<label>.<name>`.
        """
        site = SuppressedTumourElement('site')

        def accessible(kill: SimpleNamespace, growth: SimpleNamespace, site: SimpleNamespace) -> Expression:
            """Return the fraction of the tumour accessible to the cytotoxic T cells.

            The kill holds `q` and `g3`, and the growth holds `p`.
            """
            fraction: Expression = site.A / (1 + (site.A ** (1 - kill.q) / kill.g3) ** growth.p) ** (1 / growth.p)
            return fraction

        def maturation(rates: SimpleNamespace, site: SimpleNamespace) -> Expression:
            """Return the maturation by IL-2 of proliferating T cells, at the half saturations that `rates` holds.

            TGF-beta suppresses it.
            """
            factor: Expression = hill(site.C1, rates.EC1_50) / (1 + site.C3 / rates.EC3_50)
            return factor

        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'site'},
                constants={'r1': self.r1, 'p': self.p, 'n': self.n, 'r2': self.r2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.A'),
                        rate=s.get_value('site.A')
                        / (
                            (1 / s.get_value('r1')) ** s.get_value('p')
                            + (s.get_value('site.A') ** (1 - s.get_value('n')) / s.get_value('r2')) ** s.get_value('p')
                        )
                        ** (1 / s.get_value('p')),
                    ),
                ],
            ),
            ReactionInteraction(
                'kill',
                target='site',
                reactants={'A': 1},
                modifiers={'E': 1},
                constants={
                    'a1': self.a1,
                    'g1': self.g1,
                    'g2': self.g2,
                    'C3_50': self.C3_50,
                    'q': self.q,
                    'g3': self.g3,
                },
                propensity=lambda s: s.a1
                * accessible(s, s.tumour_growth, s.target)
                * s.target.E
                / (s.target.E + accessible(s, s.tumour_growth, s.target) / s.g1 + s.target.ER / s.g2)
                / (1 + s.target.C3 / s.C3_50),
            ),
            Interaction(
                'antigen_uptake',
                roles={'target': 'site'},
                constants={
                    'alpha_a': self.alpha_a,
                    'C2_50': self.C2_50,
                    'ER_50': self.ER_50,
                },
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.EUD'),
                        rate=s.get_value('alpha_a')
                        * accessible(s.get_value('kill'), s.get_value('tumour_growth'), s.get_value('site'))
                        / (
                            (1 + s.get_value('site.C2') / s.get_value('C2_50'))
                            * (1 + s.get_value('site.ER') / s.get_value('ER_50'))
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'licensing',
                target='site',
                reactants={'EUD': 1},
                products={'ED': 1},
                constants={'lambda_a': self.lambda_a, 'EMH': self.EMH},
                propensity=lambda s: s.lambda_a * s.target.EUD / (1 + s.target.EUD / s.EMH),
            ),
            ReactionInteraction(
                'immature_death',
                target='site',
                reactants={'EUD': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'licensed_death',
                target='site',
                reactants={'ED': 1},
                k=self.d2,
            ),
            Interaction(
                'cytotoxic_priming',
                roles={'target': 'site'},
                constants={'a2': self.a2, 'EMC': self.EMC, 'g4': self.g4, 'EMR': self.EMR},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.EPC'),
                        rate=s.get_value('a2')
                        * s.get_value('EMC')
                        * s.get_value('site.ED')
                        / (
                            s.get_value('site.ED')
                            + s.get_value('g4')
                            * (s.get_value('EMC') + s.get_value('licensing').EMH + s.get_value('EMR'))
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'cytotoxic_precursor_death',
                target='site',
                reactants={'EPC': 1},
                k=self.d3,
            ),
            Interaction(
                'cytotoxic_maturation',
                roles={'target': 'site'},
                constants={'a3': self.a3, 'EC1_50': self.EC1_50, 'EC3_50': self.EC3_50},
                laws=lambda s: [DynamicLaw(target=s.target.E, rate=s.a3 * s.target.EPC * maturation(s, s.target))],
            ),
            ReactionInteraction(
                'cytotoxic_death',
                target='site',
                reactants={'E': 1},
                k=self.d4,
            ),
            Interaction(
                'helper_priming',
                roles={'target': 'site'},
                constants={'a4': self.a4},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.EPH'),
                        rate=s.get_value('a4')
                        * s.get_value('licensing').EMH
                        * (s.get_value('site.ED') + s.get_value('site.EUD'))
                        / (
                            s.get_value('site.ED')
                            + s.get_value('site.EUD')
                            + s.get_value('cytotoxic_priming').g4
                            * (
                                s.get_value('cytotoxic_priming').EMC
                                + s.get_value('licensing').EMH
                                + s.get_value('cytotoxic_priming').EMR
                            )
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'helper_precursor_death',
                target='site',
                reactants={'EPH': 1},
                k=self.d5,
            ),
            Interaction(
                'helper_maturation',
                roles={'target': 'site'},
                constants={'a5': self.a5},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.EH'),
                        rate=s.get_value('a5')
                        * s.get_value('site.EPH')
                        * maturation(s.get_value('cytotoxic_maturation'), s.get_value('site')),
                    ),
                ],
            ),
            ReactionInteraction(
                'conversion',
                target='site',
                reactants={'EH': 1},
                products={'ER': 1},
                modifiers={'C3': 1},
                constants={'a6': self.a6, 'g5': self.g5},
                propensity=lambda s: s.a6 * s.target.EH * s.target.C3 / (s.g5 + s.target.C3),
            ),
            ReactionInteraction(
                'helper_death',
                target='site',
                reactants={'EH': 1},
                k=self.d6,
            ),
            Interaction(
                'regulatory_priming',
                roles={'target': 'site'},
                constants={'a7': self.a7},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.EPR'),
                        rate=s.get_value('a7')
                        * s.get_value('cytotoxic_priming').EMR
                        * s.get_value('site.ED')
                        / (
                            s.get_value('site.ED')
                            + s.get_value('cytotoxic_priming').g4
                            * (
                                s.get_value('cytotoxic_priming').EMC
                                + s.get_value('licensing').EMH
                                + s.get_value('cytotoxic_priming').EMR
                            )
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'regulatory_precursor_death',
                target='site',
                reactants={'EPR': 1},
                k=self.d7,
            ),
            Interaction(
                'regulatory_maturation',
                roles={'target': 'site'},
                constants={'a8': self.a8},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.ER'),
                        rate=s.get_value('a8')
                        * s.get_value('site.EPR')
                        * hill(s.get_value('site.C1'), s.get_value('cytotoxic_maturation').EC1_50),
                    ),
                ],
            ),
            ReactionInteraction(
                'regulatory_death',
                target='site',
                reactants={'ER': 1},
                k=self.d8,
            ),
            Interaction(
                'il2_secretion',
                roles={'target': 'site'},
                constants={'a9': self.a9, 'CC3_50': self.CC3_50, 'CC2_50': self.CC2_50},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.C1'),
                        rate=s.get_value('a9')
                        * s.get_value('site.EPH')
                        / (
                            (1 + s.get_value('site.C3') / s.get_value('CC3_50'))
                            * (1 + s.get_value('site.C2') / s.get_value('CC2_50'))
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'il2_loss',
                target='site',
                reactants={'C1': 1},
                constants={'tau1': self.tau1},
                propensity=lambda s: s.target.C1 / s.tau1,
            ),
            Interaction(
                'regulatory_il10',
                roles={'target': 'site'},
                constants={'r3': self.r3},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.C2'), rate=s.get_value('r3') * s.get_value('site.ER')),
                ],
            ),
            Interaction(
                'tumour_il10',
                roles={'target': 'site'},
                constants={'r4': self.r4},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.C2'), rate=s.get_value('r4') * s.get_value('site.A')),
                ],
            ),
            ReactionInteraction(
                'il10_loss',
                target='site',
                reactants={'C2': 1},
                constants={'tau2': self.tau2},
                propensity=lambda s: s.target.C2 / s.tau2,
            ),
            Interaction(
                'regulatory_tgf_beta',
                roles={'target': 'site'},
                constants={'r5': self.r5},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.C3'), rate=s.get_value('r5') * s.get_value('site.ER')),
                ],
            ),
            Interaction(
                'tumour_tgf_beta',
                roles={'target': 'site'},
                constants={'r6': self.r6},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.C3'), rate=s.get_value('r6') * s.get_value('site.A')),
                ],
            ),
            ReactionInteraction(
                'tgf_beta_loss',
                target='site',
                reactants={'C3': 1},
                constants={'tau3': self.tau3},
                propensity=lambda s: s.target.C3 / s.tau3,
            ),
        ]
        return System(self.label, components=[site, *interactions], solver=STIFF_SOLVER)


SYSTEM = 'tumour_immune_suppression'

solver = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    TumourImmuneSuppressionSystem()
    .set_params(solver=solver)
    .prepare()
    .simulate(horizon=np.arange(201.0), observers=[observer])
)

# %%
# Antigenicity decides escape
# ---------------------------
# Below an antigenicity of about `10^-4` the tumour should escape, first growing exponentially and then as the square
# root of its size. At `10^-3` it should oscillate, and from `10^-2` on the cytotoxic T cells should hold it to a few
# cells.

fig, (tumour, cells) = plt.subplots(1, 2, figsize=(10, 4))
for antigenicity in (1e-5, 1e-4, 1e-3, 1e-2, 1.0, 100.0):
    trajectory = (
        TumourImmuneSuppressionSystem(alpha_a=antigenicity)
        .set_params(solver=solver)
        .prepare()
        .simulate(horizon=np.arange(201.0))
    )
    tumour.semilogy(trajectory.times, trajectory.get_values('site.A'), label=f'alpha_a = {antigenicity:g}')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells')
tumour.set_title('Weakly antigenic tumours escape')
tumour.legend()
default = trajectory
for state, name in (('E', 'cytotoxic T cells'), ('EH', 'helper T cells'), ('ER', 'regulatory T cells')):
    cells.semilogy(default.times, default.get_values(f'site.{state}').clip(1e-6), label=name)
cells.set_xlabel('time (days)')
cells.set_ylabel('cells')
cells.set_title('The response at alpha_a = 0.001')
cells.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# A weakly antigenic tumour escapes to a large size, and a strongly antigenic one is held below a cell.


def _run(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF_SOLVER).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(TumourImmuneSuppressionSystem(solver=solver))
weak = _run(TumourImmuneSuppressionSystem(alpha_a=1e-5), until=200.0, dt=1.0)
strong = _run(TumourImmuneSuppressionSystem(alpha_a=100.0), until=200.0, dt=1.0)
assert weak.get_values('site.A')[-1] > 1e8
assert strong.get_values('site.A')[-1] < 1.0
