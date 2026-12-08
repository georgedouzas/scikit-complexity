"""Chemotherapy combined with other therapies.

The other therapies are immunotherapy, viruses, antibodies, and antiangiogenic drugs.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, log, oo, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.errors import ParameterError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations
from ...general.reactions import ReactionInteraction
from ..common.kinetics import MichaelisMentenInteraction
from ..common.pharmacokinetics import DosingInteraction

INFUSIONS = ('constant', 'exponential', 'periodic')
CHEMOIMMUNOTHERAPY_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-06, atol=1e-06)
HER2_TARGETED_THERAPY_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-08, atol=1e-10)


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
    the parameters.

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

    Examples:
        >>> from skcomplex.systems.biology.oncology import AngiogenesisImmunotherapyTumourElement
        >>> AngiogenesisImmunotherapyTumourElement('tumour').Vb
        625.0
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


class ChemoimmunotherapyTumourElement(Element):
    """Tumour with NK cells, CD8 T cells, and circulating lymphocytes under therapy.

    The therapy is chemotherapy, IL-2, and TIL injection.

    The tumour `A` grows logistically and NK cells `N` and CD8 T cells `E` kill it. CD8 T cells kill at the rate
    `D = a1 (E / A)^l / (g1 + (E / A)^l)`. The circulating lymphocytes `C` feed the NK cells. The chemotherapy `M`
    kills a fraction `1 - exp(-M)` of every population at its own rate, IL-2 `I` stimulates the CD8 T cells, and a TIL
    injection adds CD8 T cells. All three drugs follow the same schedule of doses at the rates `u_til`, `u_il2`, and
    `u_chemo`. Cells are counted, and time is in days.

    The element holds the states and has no laws of its own. The interactions of `ChemoimmunotherapySystem` hold the
    parameters.

    Args:
        label:
            The label of the tumour.

        A:
            The initial number of tumour cells.

        N:
            The initial number of NK cells.

        E:
            The initial number of CD8 T cells.

        C:
            The initial number of circulating lymphocytes.

        I:
            The initial amount of IL-2.

        M:
            The initial amount of chemotherapeutic drug.

    Examples:
        >>> from skcomplex.systems.biology.oncology import ChemoimmunotherapyTumourElement
        >>> ChemoimmunotherapyTumourElement('tumour').A
        1000000.0
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 1000000.0,
        N: Annotated[float, RealSet.closed_open(0, oo)] = 50000.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        C: Annotated[float, RealSet.closed_open(0, oo)] = 11000000.0,
        I: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        M: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.A = A
        self.N = N
        self.E = E
        self.C = C
        self.I = I
        self.M = M


class ChemovirotherapyTumourElement(Element):
    """Uninfected and infected tumour cells, an oncolytic virus, and a drug.

    The drug is chemotherapeutic.

    The uninfected cells `AU` grow logistically, the virus `V` infects them, and infected cells `AV` burst at the rate
    `a2`, releasing `beta_v` virions each. The drug `U` kills both kinds of cells and is infused at the rate `u1`,
    constantly, as `u1 exp(-d_u t)`, or as `u1 sin(d_u t)^2`. One unit of cells is a million cells, and one unit of time
    is two days.

    The element holds the states and has no laws of its own. The interactions of `ChemovirotherapySystem` hold the
    parameters.

    Args:
        label:
            The label of the tumour.

        AU:
            The initial number of uninfected cells.

        AV:
            The initial number of infected cells.

        V:
            The initial number of virions.

        U:
            The initial amount of drug.

    Examples:
        >>> from skcomplex.systems.biology.oncology import ChemovirotherapyTumourElement
        >>> ChemovirotherapyTumourElement('tumour', AU=1.0).AU
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        AU: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        AV: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        V: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.AU = AU
        self.AV = AV
        self.V = V
        self.U = U


class ClonalTumourElement(Element):
    """Two competing tumour clones and an immune response under therapy.

    The therapy is chemotherapy and a dendritic-cell vaccine.

    Each clone grows logistically, competes with the other clone and with the immune cells `E`, and dies at the
    chemotherapy rate `u_chemo1` or `u_chemo2` and at the rate `b UIm E` of the vaccine-recruited immune cells. The
    immune cells grow logistically to `theta` and are recruited by both clones. Cells are counted, and time is in days.

    The element holds the states and has no laws of its own. The interactions of `ClonalChemoimmunotherapySystem` hold
    the parameters.

    Args:
        label:
            The label of the tumour.

        A1:
            The initial number of cells of the first clone.

        A2:
            The initial number of cells of the second clone.

        E:
            The initial number of immune cells.

    Examples:
        >>> from skcomplex.systems.biology.oncology import ClonalTumourElement
        >>> ClonalTumourElement('tumour').A1
        90000.0
    """

    def __init__(
        self,
        label: str,
        *,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 90000.0,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 40000.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 500.0,
    ) -> None:
        super().__init__(label)
        self.A1 = A1
        self.A2 = A2
        self.E = E


class GliomaBrainElement(Element):
    """Glia, neurons, and a glioma under temozolomide and an oncolytic virus.

    Normal glia `G` and the glioma compete. Neurons `N` die in proportion to the loss of glia,
    `psi dG/dt H(-dG/dt) N`. The drug `U` kills glia, neurons, and glioma with saturating kills. The virus `V` infects
    only glioma cells, and the infected cells `AV` burst. Cells and virions are counted, the drug is in mg per m², and
    time is in days.

    The element holds the states and has no laws of its own. The interactions of `GliomaChemovirotherapySystem` hold the
    parameters.

    Args:
        label:
            The label of the brain.

        G:
            The initial number of glial cells.

        N:
            The initial number of neurons.

        AU:
            The initial number of uninfected glioma cells.

        AV:
            The initial number of infected glioma cells.

        V:
            The initial number of virions.

        U:
            The initial amount of drug.

    Examples:
        >>> from skcomplex.systems.biology.oncology import GliomaBrainElement
        >>> GliomaBrainElement('brain').G
        5940000000000.0
    """

    def __init__(
        self,
        label: str,
        *,
        G: Annotated[float, RealSet.closed_open(0, oo)] = 5940000000000.0,
        N: Annotated[float, RealSet.closed_open(0, oo)] = 5940000000000.0,
        AU: Annotated[float, RealSet.closed_open(0, oo)] = 60000000000.0,
        AV: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        V: Annotated[float, RealSet.closed_open(0, oo)] = 1000000000.0,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.G = G
        self.N = N
        self.AU = AU
        self.AV = AV
        self.V = V
        self.U = U


class ChemoimmunotherapySystem(BaseSystem):
    """A tumour with NK cells, CD8 T cells, and lymphocytes under therapy.

    The therapy is chemotherapy, IL-2, and TIL injection.

    The tumour, implanted in a mouse, grows toward a high equilibrium that the immune cells cannot hold back. The doses
    of chemotherapy shrink it, and the injected tumour-infiltrating lymphocytes clear what the drug leaves. The
    parameters are the table of the book, except the decay rates of the drugs, which the book's table swaps. The
    chemotherapeutic drug decays at 0.9 per day and IL-2 at 10 per day, as in de Pillis et al. 2006. The schedule of
    three weekly one-day doses from day 7 is a choice, since the book gives none. Cells are counted, and time is in
    days. The system has the states `tumour.A`, `tumour.N`, `tumour.E`, `tumour.C`, `tumour.I`, and `tumour.M`.

    `simulate()` runs to time 60 in frames 0.2 apart by default.

    Args:
        A:
            The initial number of tumour cells.

        N:
            The initial number of NK cells.

        E:
            The initial number of CD8 T cells.

        C:
            The initial number of circulating lymphocytes.

        u_til:
            The rate of TIL injection during a dose, in cells per day.

        u_il2:
            The rate of IL-2 injection during a dose.

        u_chemo:
            The rate of chemotherapy infusion during a dose.

        start:
            The time of the first dose.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose.

        doses:
            The number of doses.

        r1:
            The growth rate of the tumour.

        b1:
            The reciprocal carrying capacity of the tumour.

        c1:
            The rate at which NK cells kill tumour cells.

        a1:
            The highest rate at which CD8 T cells kill tumour cells.

        g1:
            The half-saturation of the CD8 T cell kill.

        l:
            The exponent of the CD8 T cell kill.

        a2:
            The chemotherapy kill rate of tumour cells.

        m1:
            The rate at which circulating lymphocytes become NK cells.

        d1:
            The death rate of NK cells.

        r2:
            The highest recruitment rate of NK cells by the tumour.

        g2:
            The half-saturation of the NK cell recruitment, in cells².

        psi1:
            The rate at which the tumour inactivates NK cells.

        a3:
            The chemotherapy kill rate of NK cells.

        r3:
            The highest recruitment rate of CD8 T cells by the tumour kill.

        g3:
            The half-saturation of the CD8 T cell recruitment, in cells².

        d2:
            The death rate of CD8 T cells.

        psi2:
            The rate at which the tumour inactivates CD8 T cells.

        psi3:
            The rate at which NK cells regulate CD8 T cells.

        r4:
            The rate at which the NK cell kill of tumour cells activates CD8 T cells.

        r5:
            The rate at which circulating lymphocytes meeting tumour cells activate CD8 T cells.

        a4:
            The chemotherapy kill rate of CD8 T cells.

        r6:
            The highest rate at which IL-2 stimulates CD8 T cells.

        g4:
            The half-saturation of the IL-2 stimulation.

        s1:
            The influx of circulating lymphocytes.

        d3:
            The death rate of circulating lymphocytes.

        a5:
            The chemotherapy kill rate of circulating lymphocytes.

        d_u1:
            The decay rate of IL-2.

        d_u2:
            The decay rate of the chemotherapeutic drug.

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
        - de Pillis, Gu, and Radunskaya 2006

    Examples:
        >>> from skcomplex.systems.biology.oncology import ChemoimmunotherapySystem
        >>> ChemoimmunotherapySystem(u_til=0.0).prepare().system_.get_params()['til_infusion__dose']
        0.0
    """

    _horizon = np.arange(301) * 0.2

    _topics = ('chemotherapy', 'immunotherapy', 'combination therapy', 'ode', 'dosing')

    def __init__(
        self,
        *,
        A: float = 1000000.0,
        N: float = 50000.0,
        E: float = 100.0,
        C: float = 11000000.0,
        u_til: float = 10000000.0,
        u_il2: float = 10000000.0,
        u_chemo: float = 2.0,
        start: float = 7.0,
        period: float = 7.0,
        width: float = 1.0,
        doses: int = 3,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.431,
        b1: Annotated[float, RealSet.open(0, oo)] = 2.17e-08,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 7.13e-10,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 8.17,
        g1: Annotated[float, RealSet.open(0, oo)] = 0.618,
        l: Annotated[float, RealSet.open(0, oo)] = 0.657,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.00129,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0412,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.4198,
        g2: Annotated[float, RealSet.open(0, oo)] = 20200000.0,
        psi1: Annotated[float, RealSet.closed_open(0, oo)] = 1e-07,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.996,
        g3: Annotated[float, RealSet.open(0, oo)] = 303000.0,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        psi2: Annotated[float, RealSet.closed_open(0, oo)] = 3.42e-10,
        psi3: Annotated[float, RealSet.closed_open(0, oo)] = 1.8e-08,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 1.1e-07,
        r5: Annotated[float, RealSet.closed_open(0, oo)] = 3e-11,
        a4: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        r6: Annotated[float, RealSet.closed_open(0, oo)] = 0.125,
        g4: Annotated[float, RealSet.open(0, oo)] = 20000000.0,
        s1: Annotated[float, RealSet.closed_open(0, oo)] = 121000.0,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.012,
        a5: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        d_u1: Annotated[float, RealSet.open(0, oo)] = 10.0,
        d_u2: Annotated[float, RealSet.open(0, oo)] = 0.9,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = CHEMOIMMUNOTHERAPY_SOLVER,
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
        self.N = N
        self.E = E
        self.C = C
        self.u_til = u_til
        self.u_il2 = u_il2
        self.u_chemo = u_chemo
        self.start = start
        self.period = period
        self.width = width
        self.doses = doses
        self.r1 = r1
        self.b1 = b1
        self.c1 = c1
        self.a1 = a1
        self.g1 = g1
        self.l = l
        self.a2 = a2
        self.m1 = m1
        self.d1 = d1
        self.r2 = r2
        self.g2 = g2
        self.psi1 = psi1
        self.a3 = a3
        self.r3 = r3
        self.g3 = g3
        self.d2 = d2
        self.psi2 = psi2
        self.psi3 = psi3
        self.r4 = r4
        self.r5 = r5
        self.a4 = a4
        self.r6 = r6
        self.g4 = g4
        self.s1 = s1
        self.d3 = d3
        self.a5 = a5
        self.d_u1 = d_u1
        self.d_u2 = d_u2

    @staticmethod
    def _get_effector_kill(kill: SimpleNamespace, tumour: SimpleNamespace) -> Expression:
        """Return the ratio-dependent kill rate of tumour cells by effector cells.

        The rate is `D = a1 (E^l) / (g1 A^l + E^l)`, with the parameters that `kill` holds.
        """
        ratio = abs(tumour.E) ** kill.l
        rate: Expression = kill.a1 * ratio / (kill.g1 * abs(tumour.A) ** kill.l + ratio)
        return rate

    def _build_system(self) -> System:
        """Return the system of a tumour with NK cells."""
        tumour = ChemoimmunotherapyTumourElement(
            'tumour',
            A=self.A,
            N=self.N,
            E=self.E,
            C=self.C,
        )
        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'tumour'},
                params={'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [RateLaw(s.target.A, s.r1 * s.target.A * (1 - s.b1 * s.target.A))],
            ),
            ReactionInteraction(
                'nk_kill',
                target='tumour',
                reactants={'A': 1},
                modifiers={'N': 1},
                params={'c1': self.c1},
                propensity=lambda s: s.c1 * s.target.N * s.target.A,
            ),
            ReactionInteraction(
                'effector_kill',
                target='tumour',
                reactants={'A': 1},
                params={'l': self.l, 'a1': self.a1, 'g1': self.g1},
                propensity=lambda s: self._get_effector_kill(s, s.target) * s.target.A,
            ),
            ReactionInteraction(
                'chemo_tumour_kill',
                target='tumour',
                reactants={'A': 1},
                params={'a2': self.a2},
                propensity=lambda s: s.a2 * (1 - exp(-s.target.M)) * s.target.A,
            ),
            Interaction(
                'nk_production',
                roles={'target': 'tumour'},
                params={'m1': self.m1},
                laws=lambda s: [RateLaw(s.target.N, s.m1 * s.target.C)],
            ),
            ReactionInteraction(
                'nk_death',
                target='tumour',
                reactants={'N': 1},
                k=self.d1,
            ),
            Interaction(
                'nk_recruitment',
                roles={'target': 'tumour'},
                params={'r2': self.r2, 'g2': self.g2},
                laws=lambda s: [
                    RateLaw(s.target.N, s.r2 * s.target.A**2 / (s.g2 + s.target.A**2) * s.target.N),
                ],
            ),
            ReactionInteraction(
                'nk_inactivation',
                target='tumour',
                reactants={'N': 1},
                modifiers={'A': 1},
                params={'psi1': self.psi1},
                propensity=lambda s: s.psi1 * s.target.N * s.target.A,
            ),
            ReactionInteraction(
                'chemo_nk_kill',
                target='tumour',
                reactants={'N': 1},
                params={'a3': self.a3},
                propensity=lambda s: s.a3 * (1 - exp(-s.target.M)) * s.target.N,
            ),
            Interaction(
                'effector_recruitment',
                roles={'target': 'tumour'},
                params={'r3': self.r3, 'g3': self.g3},
                laws=lambda s: [
                    RateLaw(
                        s.target.E,
                        s.r3
                        * (self._get_effector_kill(s.effector_kill, s.target) * s.target.A) ** 2
                        / (s.g3 + (self._get_effector_kill(s.effector_kill, s.target) * s.target.A) ** 2)
                        * s.target.E,
                    ),
                ],
            ),
            ReactionInteraction(
                'effector_death',
                target='tumour',
                reactants={'E': 1},
                k=self.d2,
            ),
            ReactionInteraction(
                'effector_inactivation',
                target='tumour',
                reactants={'E': 1},
                modifiers={'A': 1},
                params={'psi2': self.psi2},
                propensity=lambda s: s.psi2 * s.target.E * s.target.A,
            ),
            ReactionInteraction(
                'nk_regulation',
                target='tumour',
                reactants={'E': 1},
                params={'psi3': self.psi3},
                propensity=lambda s: s.psi3 * s.target.N * s.target.E**2,
            ),
            ReactionInteraction(
                'chemo_effector_kill',
                target='tumour',
                reactants={'E': 1},
                params={'a4': self.a4},
                propensity=lambda s: s.a4 * (1 - exp(-s.target.M)) * s.target.E,
            ),
            Interaction(
                'effector_activation',
                roles={'target': 'tumour'},
                params={'r4': self.r4, 'r5': self.r5},
                laws=lambda s: [
                    RateLaw(s.target.E, (s.r4 * s.target.N + s.r5 * s.target.C) * s.target.A),
                ],
            ),
            MichaelisMentenInteraction(
                'il2_proliferation',
                target='tumour',
                products={'E': 1},
                substrate='I',
                vmax=self.r6,
                km=self.g4,
                modifiers={'E': 1},
            ),
            DosingInteraction(
                'til_infusion',
                target='tumour',
                state='E',
                dose=self.u_til,
                period=self.period,
                width=self.width,
                start=self.start,
                n_pulses=self.doses,
            ),
            Interaction(
                'lymphocyte_production',
                roles={'target': 'tumour'},
                params={'s1': self.s1},
                laws=lambda s: [RateLaw(s.target.C, s.s1)],
            ),
            ReactionInteraction(
                'lymphocyte_death',
                target='tumour',
                reactants={'C': 1},
                k=self.d3,
            ),
            ReactionInteraction(
                'chemo_lymphocyte_kill',
                target='tumour',
                reactants={'C': 1},
                params={'a5': self.a5},
                propensity=lambda s: s.a5 * (1 - exp(-s.target.M)) * s.target.C,
            ),
            ReactionInteraction(
                'il2_clearance',
                target='tumour',
                reactants={'I': 1},
                k=self.d_u1,
            ),
            DosingInteraction(
                'il2_infusion',
                target='tumour',
                state='I',
                dose=self.u_il2,
                period=self.period,
                width=self.width,
                start=self.start,
                n_pulses=self.doses,
            ),
            ReactionInteraction(
                'chemo_clearance',
                target='tumour',
                reactants={'M': 1},
                k=self.d_u2,
            ),
            DosingInteraction(
                'chemo_infusion',
                target='tumour',
                state='M',
                dose=self.u_chemo,
                period=self.period,
                width=self.width,
                start=self.start,
                n_pulses=self.doses,
            ),
        ]
        return System(
            self.label,
            elements=[tumour],
            interactions=interactions,
        )


class ClonalChemoimmunotherapySystem(BaseSystem):
    """Two competing tumour clones under a drug and a vaccine.

    One clone is sensitive and the other resistant to chemotherapy.

    The chemotherapy kills the sensitive first clone ten times faster than the resistant second clone. Alone, it removes
    the sensitive clone and frees the resistant clone from competition, so the tumour relapses resistant. With the
    dendritic-cell vaccine, the recruited immune cells clear both clones. The book does not system the drugs, so their
    effects are constant rates, and their values are a choice. The competition rates take a value in the book's range of
    0.01 to 1. Cells are counted, and time is in days. The system has the clones `tumour.A1` and `tumour.A2` and the
    immune cells `tumour.E`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        A1:
            The initial number of cells of the sensitive clone.

        A2:
            The initial number of cells of the resistant clone.

        E:
            The initial number of immune cells.

        c1:
            The competition of the second clone on the first.

        c3:
            The competition of the first clone on the second.

        u_chemo1:
            The chemotherapy kill rate of the first clone.

        u_chemo2:
            The chemotherapy kill rate of the second clone.

        u_vaccine:
            The level of the immunotherapeutic agent.

        r1:
            The growth rate of the first clone.

        r2:
            The growth rate of the second clone.

        b1:
            The reciprocal carrying capacity of the first clone.

        b2:
            The reciprocal carrying capacity of the second clone.

        c2:
            The competition of the immune cells on the first clone.

        c4:
            The competition of the immune cells on the second clone.

        r3:
            The growth rate of the immune cells.

        theta:
            The immune threshold.

        s1:
            The rate at which the first clone recruits immune cells.

        s2:
            The rate at which the second clone recruits immune cells.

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
        - Piretto, Delitala, and Ferraro 2018

    Examples:
        >>> from skcomplex.systems.biology.oncology import ClonalChemoimmunotherapySystem
        >>> built = ClonalChemoimmunotherapySystem(u_vaccine=0.0).prepare().system_
        >>> built.get_params()['first_vaccine_kill__u_vaccine']
        0.0
    """

    _horizon = np.arange(301.0)

    _topics = ('chemotherapy', 'immunotherapy', 'combination therapy', 'heterogeneity', 'resistance', 'ode')

    def __init__(
        self,
        *,
        A1: float = 90000.0,
        A2: float = 40000.0,
        E: float = 500.0,
        c1: float = 0.1,
        c3: float = 0.1,
        u_chemo1: float = 0.2,
        u_chemo2: float = 0.02,
        u_vaccine: float = 20.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.15,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.11,
        b1: Annotated[float, RealSet.open(0, oo)] = 2e-08,
        b2: Annotated[float, RealSet.open(0, oo)] = 2e-08,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 5.5,
        c4: Annotated[float, RealSet.closed_open(0, oo)] = 5.5,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        theta: Annotated[float, RealSet.open(0, oo)] = 300000.0,
        s1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0018,
        s2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0018,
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
        self.A1 = A1
        self.A2 = A2
        self.E = E
        self.c1 = c1
        self.c3 = c3
        self.u_chemo1 = u_chemo1
        self.u_chemo2 = u_chemo2
        self.u_vaccine = u_vaccine
        self.r1 = r1
        self.r2 = r2
        self.b1 = b1
        self.b2 = b2
        self.c2 = c2
        self.c4 = c4
        self.r3 = r3
        self.theta = theta
        self.s1 = s1
        self.s2 = s2

    def _build_system(self) -> System:
        """Return the system of two competing tumour clones."""
        tumour = ClonalTumourElement(
            'tumour',
            A1=self.A1,
            A2=self.A2,
            E=self.E,
        )
        interactions = [
            Interaction(
                'first_growth',
                roles={'target': 'tumour'},
                params={'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [RateLaw(s.target.A1, s.r1 * s.target.A1 * (1 - s.b1 * s.target.A1))],
            ),
            ReactionInteraction(
                'first_competition',
                target='tumour',
                reactants={'A1': 1},
                modifiers={'A2': 1},
                params={'c1': self.c1},
                propensity=lambda s: s.c1 * s.target.A2 * s.first_growth.b1 * s.target.A1,
            ),
            ReactionInteraction(
                'first_immune_kill',
                target='tumour',
                reactants={'A1': 1},
                modifiers={'E': 1},
                params={'c2': self.c2},
                propensity=lambda s: s.c2 * s.target.E * s.first_growth.b1 * s.target.A1,
            ),
            ReactionInteraction(
                'first_chemotherapy',
                target='tumour',
                reactants={'A1': 1},
                k=self.u_chemo1,
            ),
            ReactionInteraction(
                'first_vaccine_kill',
                target='tumour',
                reactants={'A1': 1},
                modifiers={'E': 1},
                params={'u_vaccine': self.u_vaccine},
                propensity=lambda s: s.first_growth.b1 * s.u_vaccine * s.target.A1 * s.target.E,
            ),
            Interaction(
                'second_growth',
                roles={'target': 'tumour'},
                params={'r2': self.r2, 'b2': self.b2},
                laws=lambda s: [RateLaw(s.target.A2, s.r2 * s.target.A2 * (1 - s.b2 * s.target.A2))],
            ),
            ReactionInteraction(
                'second_competition',
                target='tumour',
                reactants={'A2': 1},
                modifiers={'A1': 1},
                params={'c3': self.c3},
                propensity=lambda s: s.c3 * s.target.A1 * s.second_growth.b2 * s.target.A2,
            ),
            ReactionInteraction(
                'second_immune_kill',
                target='tumour',
                reactants={'A2': 1},
                modifiers={'E': 1},
                params={'c4': self.c4},
                propensity=lambda s: s.c4 * s.target.E * s.second_growth.b2 * s.target.A2,
            ),
            ReactionInteraction(
                'second_chemotherapy',
                target='tumour',
                reactants={'A2': 1},
                k=self.u_chemo2,
            ),
            ReactionInteraction(
                'second_vaccine_kill',
                target='tumour',
                reactants={'A2': 1},
                modifiers={'E': 1},
                propensity=lambda s: s.second_growth.b2 * s.first_vaccine_kill.u_vaccine * s.target.A2 * s.target.E,
            ),
            Interaction(
                'immune_growth',
                roles={'target': 'tumour'},
                params={'r3': self.r3, 'theta': self.theta},
                laws=lambda s: [RateLaw(s.target.E, s.r3 * s.target.E * (1 - s.target.E / s.theta))],
            ),
            Interaction(
                'immune_stimulation',
                roles={'target': 'tumour'},
                params={'s1': self.s1, 's2': self.s2},
                laws=lambda s: [
                    RateLaw(
                        s.target.E,
                        (s.s1 * s.target.A1 + s.s2 * s.target.A2) * s.target.E / s.immune_growth.theta,
                    ),
                ],
            ),
        ]
        return System(self.label, elements=[tumour], interactions=interactions)


class ChemovirotherapySystem(BaseSystem):
    """Uninfected and infected tumour cells, an oncolytic virus, and a drug.

    The drug is chemotherapeutic.

    The virus infects the growing tumour, and the drug kills both uninfected and infected cells. Over the default run of
    64 days, before the virus bursts through the tumour, the combination leaves the smallest tumour. Later the virus
    alone clears the tumour slightly faster, because the drug also kills the infected cells that make the virus. The
    infusion rate is a choice, since the book gives none. One unit of cells is a million cells, and one unit of time is
    two days. The system has the cells `tumour.AU` and `tumour.AV`, the virus `tumour.V`, and the drug `tumour.U`.

    `simulate()` runs to time 32 in frames 0.1 apart by default.

    Args:
        AU:
            The initial number of uninfected cells.

        V:
            The initial number of virions, 0 for chemotherapy alone.

        U:
            The initial amount of drug.

        u1:
            The infusion rate of the drug, 0 for virotherapy alone.

        infusion:
            The form of the infusion, `'constant'`, `'exponential'`, or `'periodic'`.

        r1:
            The growth rate of uninfected cells.

        b:
            The reciprocal carrying capacity.

        alpha:
            The infection rate.

        a1:
            The drug kill rate of uninfected cells.

        a2:
            The rate at which the virus kills infected cells.

        a3:
            The drug kill rate of infected cells.

        beta_v:
            The burst size.

        d1:
            The decay rate of the virus.

        d_u:
            The decay rate of the drug.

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
        - Malinzi 2019

    Examples:
        >>> from skcomplex.systems.biology.oncology import ChemovirotherapySystem
        >>> ChemovirotherapySystem(infusion='exponential').prepare().system_.get_params()['infusion__u1']
        10.0
    """

    _horizon = np.arange(321) * 0.1

    _topics = ('chemotherapy', 'virotherapy', 'combination therapy', 'oncolytic virus', 'ode')

    def __init__(
        self,
        *,
        AU: float = 1.0,
        V: float = 0.1,
        U: float = 0.1,
        u1: float = 10.0,
        infusion: str = 'constant',
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.206,
        b: Annotated[float, RealSet.open(0, oo)] = 1e-06,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5115,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.006,
        beta_v: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d_u: Annotated[float, RealSet.open(0, oo)] = 4.16,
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
        self.AU = AU
        self.V = V
        self.U = U
        self.u1 = u1
        self.infusion = infusion
        self.r1 = r1
        self.b = b
        self.alpha = alpha
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.beta_v = beta_v
        self.d1 = d1
        self.d_u = d_u

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.infusion not in INFUSIONS:
            error_msg = (
                f'ChemovirotherapySystem {self.label!r}: the infusion must be one of {INFUSIONS}, got '
                f'{self.infusion!r}.'
            )
            raise ParameterError(error_msg)

    @staticmethod
    def _get_infusion_shape(d_u: Expression, t: Expression, infusion: str) -> Expression:
        """Return the shape in time of an infusion, at the clearance rate `d_u` of the drug.

        The infusion is constant, exponentially decaying, or periodic.
        """
        shapes = {'constant': 1, 'exponential': exp(-d_u * t), 'periodic': sin(d_u * t) ** 2}
        shape: Expression = shapes[infusion]
        return shape

    def _build_system(self) -> System:
        """Return the system of tumour cells, an oncolytic virus, and a drug.

        The tumour cells are uninfected and infected, and the drug is chemotherapeutic.
        """
        tumour = ChemovirotherapyTumourElement('tumour', AU=self.AU, V=self.V, U=self.U)
        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'tumour'},
                params={'r1': self.r1, 'b': self.b},
                laws=lambda s: [
                    RateLaw(s.target.AU, s.r1 * s.target.AU * (1 - s.b * (s.target.AU + s.target.AV))),
                ],
            ),
            ReactionInteraction(
                'infection',
                target='tumour',
                reactants={'AU': 1, 'V': 1},
                products={'AV': 1},
                params={'alpha': self.alpha},
                propensity=lambda s: s.alpha * s.target.AU * s.target.V,
            ),
            ReactionInteraction(
                'drug_kill',
                target='tumour',
                reactants={'AU': 1},
                modifiers={'U': 1},
                params={'a1': self.a1},
                propensity=lambda s: s.a1 * s.target.AU * s.target.U,
            ),
            ReactionInteraction(
                'lysis',
                target='tumour',
                reactants={'AV': 1},
                k=self.a2,
            ),
            ReactionInteraction(
                'infected_drug_kill',
                target='tumour',
                reactants={'AV': 1},
                modifiers={'U': 1},
                params={'a3': self.a3},
                propensity=lambda s: s.a3 * s.target.AV * s.target.U,
            ),
            Interaction(
                'burst',
                roles={'target': 'tumour'},
                params={'beta_v': self.beta_v},
                laws=lambda s: [RateLaw(s.target.V, s.beta_v * s.lysis.k * s.target.AV)],
            ),
            ReactionInteraction(
                'virus_clearance',
                target='tumour',
                reactants={'V': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'drug_clearance',
                target='tumour',
                reactants={'U': 1},
                k=self.d_u,
            ),
            Interaction(
                'infusion',
                roles={'target': 'tumour'},
                params={'u1': self.u1},
                laws=lambda s: [
                    RateLaw(s.target.U, s.u1 * self._get_infusion_shape(s.drug_clearance.k, s.t, self.infusion)),
                ],
            ),
        ]
        return System(self.label, elements=[tumour], interactions=interactions)


class GliomaChemovirotherapySystem(BaseSystem):
    """Glia, neurons, and a glioma under temozolomide and an oncolytic virus.

    The temozolomide infusion is constant.

    Untreated, the glioma grows and crowds out the glia, and the neurons die with the glia. The virus or the drug clears
    the glioma, and the neurons survive. The drug also kills some neurons. The book gives no initial virus or drug, so
    the run starts with no drug and with a billion virions. Cells and virions are counted, the drug is in mg per m², and
    time is in days. The system has the glia `brain.G`, the neurons `brain.N`, the glioma `brain.AU` and `brain.AV`, the
    virus `brain.V`, and the drug `brain.U`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        AU:
            The initial number of glioma cells.

        V:
            The initial number of virions, 0 for chemotherapy alone.

        u1:
            The infusion rate of temozolomide, in mg per m² per day, 0 for virotherapy alone.

        r1:
            The growth rate of glia.

        r2:
            The growth rate of the glioma.

        b:
            The reciprocal carrying capacity of glia and glioma.

        c1:
            The competition of the glioma on glia.

        c2:
            The competition of glia on the glioma.

        a1:
            The drug kill rate of glia.

        a2:
            The drug kill rate of neurons.

        a3:
            The drug kill rate of the glioma.

        g1:
            The half-saturation of the drug kill of glia.

        g2:
            The half-saturation of the drug kill of neurons.

        g3:
            The half-saturation of the drug kill of the glioma.

        psi:
            The loss of neurons per glial cell lost.

        alpha:
            The infection rate.

        a4:
            The rate at which the virus kills infected cells.

        beta_v:
            The burst size.

        d_u1:
            The decay rate of the virus.

        d_u2:
            The clearance rate of the drug.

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
        - Urenda-Cázares, Gallegos, and Macías-Díaz 2020
        - Iarosz et al. 2015

    Examples:
        >>> from skcomplex.systems.biology.oncology import GliomaChemovirotherapySystem
        >>> GliomaChemovirotherapySystem(u1=0.0).prepare().system_.get_params()['infusion__dose']
        0.0
    """

    _horizon = np.arange(301.0)

    _topics = ('chemotherapy', 'virotherapy', 'combination therapy', 'glioma', 'neurons', 'ode')

    def __init__(
        self,
        *,
        AU: float = 60000000000.0,
        V: float = 1000000000.0,
        u1: float = 400.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0068,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.012,
        b: Annotated[float, RealSet.open(0, oo)] = 1.67e-13,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 3.0769e-15,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 3.0769e-16,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 280800.0,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 280800.0,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 280800000.0,
        g1: Annotated[float, RealSet.open(0, oo)] = 6000000000000.0,
        g2: Annotated[float, RealSet.open(0, oo)] = 6000000000000.0,
        g3: Annotated[float, RealSet.open(0, oo)] = 6000000000000.0,
        psi: Annotated[float, RealSet.closed_open(0, oo)] = 3.418e-13,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.2e-10,
        a4: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        beta_v: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        d_u1: Annotated[float, RealSet.closed_open(0, oo)] = 24.0,
        d_u2: Annotated[float, RealSet.open(0, oo)] = 0.2,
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
        self.AU = AU
        self.V = V
        self.u1 = u1
        self.r1 = r1
        self.r2 = r2
        self.b = b
        self.c1 = c1
        self.c2 = c2
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.g1 = g1
        self.g2 = g2
        self.g3 = g3
        self.psi = psi
        self.alpha = alpha
        self.a4 = a4
        self.beta_v = beta_v
        self.d_u1 = d_u1
        self.d_u2 = d_u2

    @staticmethod
    def _get_glia_rate(s: SimpleNamespace) -> Expression:
        """Return the net rate of the glia, whose decline kills neurons.

        It reads the rates of the growth, the competition, and the drug kill of the glia.
        """
        G = s.target.G
        growth = s.glia_growth.r1 * G * (1 - s.glia_growth.b * G)
        competition = s.glia_competition.c1 * G * s.target.AU
        kill = s.glia_drug_kill.vmax * G * s.target.U / (s.glia_drug_kill.km + G)
        rate: Expression = growth - competition - kill
        return rate

    def _build_system(self) -> System:
        """Return glia, neurons, and a glioma under temozolomide and an oncolytic virus.

        The loss of neurons reads the rates of the glia from the interactions of the glia, the glioma growth reads the
        crowding `b` of the glia growth, and the burst reads the lysis rate, as `s.<label>.<name>`.
        """
        brain = GliomaBrainElement('brain', AU=self.AU, V=self.V)
        interactions = [
            Interaction(
                'glia_growth',
                roles={'target': 'brain'},
                params={'r1': self.r1, 'b': self.b},
                laws=lambda s: [RateLaw(s.target.G, s.r1 * s.target.G * (1 - s.b * s.target.G))],
            ),
            ReactionInteraction(
                'glia_competition',
                target='brain',
                reactants={'G': 1},
                modifiers={'AU': 1},
                params={'c1': self.c1},
                propensity=lambda s: s.c1 * s.target.G * s.target.AU,
            ),
            MichaelisMentenInteraction(
                'glia_drug_kill',
                target='brain',
                reactants={'G': 1},
                substrate='G',
                vmax=self.a1,
                km=self.g1,
                modifiers={'U': 1},
            ),
            ReactionInteraction(
                'neuron_loss',
                target='brain',
                reactants={'N': 1},
                params={'psi': self.psi},
                propensity=lambda s: (
                    -s.psi * where(self._get_glia_rate(s) < 0, self._get_glia_rate(s), 0) * s.target.N
                ),
            ),
            MichaelisMentenInteraction(
                'neuron_drug_kill',
                target='brain',
                reactants={'N': 1},
                substrate='N',
                vmax=self.a2,
                km=self.g2,
                modifiers={'U': 1},
            ),
            Interaction(
                'glioma_growth',
                roles={'target': 'brain'},
                params={'r2': self.r2},
                laws=lambda s: [
                    RateLaw(s.target.AU, s.r2 * s.target.AU * (1 - s.glia_growth.b * (s.target.AU + s.target.AV))),
                ],
            ),
            ReactionInteraction(
                'glioma_competition',
                target='brain',
                reactants={'AU': 1},
                modifiers={'G': 1},
                params={'c2': self.c2},
                propensity=lambda s: s.c2 * s.target.G * s.target.AU,
            ),
            MichaelisMentenInteraction(
                'glioma_drug_kill',
                target='brain',
                reactants={'AU': 1},
                substrate='AU',
                vmax=self.a3,
                km=self.g3,
                modifiers={'U': 1},
            ),
            ReactionInteraction(
                'infection',
                target='brain',
                reactants={'AU': 1, 'V': 1},
                products={'AV': 1},
                params={'alpha': self.alpha},
                propensity=lambda s: s.alpha * s.target.AU * s.target.V,
            ),
            ReactionInteraction(
                'lysis',
                target='brain',
                reactants={'AV': 1},
                k=self.a4,
            ),
            Interaction(
                'burst',
                roles={'target': 'brain'},
                params={'beta_v': self.beta_v},
                laws=lambda s: [RateLaw(s.target.V, s.beta_v * s.lysis.k * s.target.AV)],
            ),
            ReactionInteraction(
                'virus_clearance',
                target='brain',
                reactants={'V': 1},
                k=self.d_u1,
            ),
            ReactionInteraction(
                'drug_clearance',
                target='brain',
                reactants={'U': 1},
                k=self.d_u2,
            ),
            DosingInteraction('infusion', target='brain', state='U', dose=self.u1),
        ]
        return System(self.label, elements=[brain], interactions=interactions)


class HER2TargetedTherapySystem(DynamicalSystem):
    """HER2+ breast cancer cells under trastuzumab and paclitaxel.

    The model includes antibody binding and drug uptake.

    The free antibody and the free paclitaxel are drivers held at their levels from their doses on. The antibody binds
    the receptors, which are in excess, so the bound antibody rises to the free antibody, and from the time `t_a` on it
    lowers the growth rate to `r (1 - a1 Ab)`. The paclitaxel enters the cells and briefly lowers the carrying capacity.
    The cytotoxicity falls from one at the dose, so `t_p` is the dose time. The book's units cannot hold 35,000 cells
    with a capacity of 0.67, so cells are counted in millions and the antibody in millions of molecules. The dose levels
    and times are a choice. Time is in days. The system has the cells `tumour.A`, the bound antibody `tumour.Ab`, and
    the internalized paclitaxel `tumour.Pin`.

    `simulate()` runs to time 10 in frames 0.02 apart by default.

    Args:
        A:
            The initial number of cells, in millions.

        antibody:
            The level of free antibody from its dose on.

        paclitaxel:
            The level of free paclitaxel from its dose on, in pmol.

        t_antibody:
            The time of the antibody dose.

        t_a:
            The time from which the bound antibody inhibits proliferation.

        t_p:
            The time of the paclitaxel dose.

        sigma:
            The synergy of the two drugs, 1 for none.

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
        - Jarrett et al. 2019

    Examples:
        >>> from skcomplex.systems.biology.oncology import HER2TargetedTherapySystem
        >>> HER2TargetedTherapySystem(sigma=1.5).prepare().system_.get_params()['equations__sigma']
        1.5
    """

    _horizon = np.arange(501) * 0.02

    _topics = ('chemotherapy', 'targeted therapy', 'combination therapy', 'HER2', 'antibody', 'ode')

    def __init__(
        self,
        *,
        A: float = 0.035,
        antibody: float = 0.2,
        paclitaxel: float = 2.0,
        t_antibody: float = 1.0,
        t_a: float = 2.0,
        t_p: float = 1.0,
        sigma: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = HER2_TARGETED_THERAPY_SOLVER,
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
        self.A = A
        self.antibody = antibody
        self.paclitaxel = paclitaxel
        self.t_antibody = t_antibody
        self.t_a = t_a
        self.t_p = t_p
        self.sigma = sigma

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'A': self.A,
            'Ab': 0.0,
            'Pin': 0.0,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'r': 0.83,
            'kc': 0.67,
            'a1': 2.51,
            'a2': 23.0,
            'gamma_p': 6.35,
            'sigma': self.sigma,
            'theta_ab': 8.78,
            'theta_r': 1940000.0,
            'alpha_p': 0.68,
            'antibody': self.antibody,
            'paclitaxel': self.paclitaxel,
        }

    def _get_equations(self) -> Equations:
        """Return the tumour growth, the antibody binding, and the paclitaxel uptake."""
        return {'A': self._get_growth, 'Ab': self._get_binding, 'Pin': self._get_uptake}

    def _get_growth(self, s: SimpleNamespace) -> Expression:
        """Return the logistic growth of the cells, slowed by the antibody and capped by the paclitaxel."""
        tumour = s.target
        inhibition = where(s.t > self.t_a, s.a1 * tumour.Ab, 0)
        cytotoxicity = where(
            s.t >= self.t_p,
            s.sigma * s.a2 * exp(-s.gamma_p * (s.t - self.t_p)) * tumour.Pin,
            0,
        )
        return s.r * (1 - inhibition) * (1 - tumour.A / (s.kc - cytotoxicity)) * tumour.A

    def _get_binding(self, s: SimpleNamespace) -> Expression:
        """Return the binding of the free antibody to the receptors while it is present."""
        tumour = s.target
        free_antibody = where(s.t >= self.t_antibody, s.antibody, 0)
        binding = s.theta_ab * (free_antibody - tumour.Ab) * (s.theta_r * tumour.A - tumour.Ab)
        return where(free_antibody > 0, binding, 0)

    def _get_uptake(self, s: SimpleNamespace) -> Expression:
        """Return the uptake of the free paclitaxel into the cells while it is present."""
        tumour = s.target
        free_paclitaxel = where(s.t >= self.t_p, s.paclitaxel, 0)
        return where(free_paclitaxel > 0, s.alpha_p * (free_paclitaxel - tumour.Pin) * tumour.A, 0)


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

    `simulate()` runs to time 150 in frames 0.25 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.oncology import AngiogenesisImmunotherapySystem
        >>> AngiogenesisImmunotherapySystem(dose_an=0.0).prepare().system_.get_params()['dosing_an__dose']
        0.0
    """

    _horizon = np.arange(601) * 0.25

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
                params={'v1': self.v1},
                laws=lambda s: [RateLaw(s.target.A, -s.v1 * s.target.A * log(s.target.A / s.target.Vb))],
            ),
            ReactionInteraction(
                'immune_kill',
                target='tumour',
                reactants={'A': 1},
                modifiers={'E': 1},
                params={'a1': self.a1},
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
                params={'xi_s': self.xi_s},
                laws=lambda s: [RateLaw(s.target.Vb, s.xi_s * s.target.A)],
            ),
            ReactionInteraction(
                'inhibition',
                target='tumour',
                reactants={'Vb': 1},
                params={'xi_i': self.xi_i},
                propensity=lambda s: s.xi_i * s.target.Vb * s.target.A ** (2 / 3),
            ),
            ReactionInteraction(
                'pruning',
                target='tumour',
                reactants={'Vb': 1},
                params={'g': self.g, 'delta_r': self.delta_r, 'a2': self.a2, 'u50': self.u50_an},
                propensity=lambda s: s.a2 * s.target.Vb * self._get_drug_effect(s, s.u50, s.target.c_an, s.target.R_an),
            ),
            Interaction(
                'immune_growth',
                roles={'target': 'tumour'},
                params={'r1': self.r1, 'c1': self.c1},
                laws=lambda s: [
                    RateLaw(s.target.E, s.r1 * (s.target.A - s.c1 * s.target.A**2) * s.target.E),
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
                params={'s_e': self.s_e},
                laws=lambda s: [RateLaw(s.target.E, s.s_e)],
            ),
            Interaction(
                'immune_boost',
                roles={'target': 'tumour'},
                params={'a3': self.a3, 'u50': self.u50_im},
                laws=lambda s: [
                    RateLaw(
                        s.target.E,
                        s.a3 * s.target.E * self._get_drug_effect(s.pruning, s.u50, s.target.c_im, s.target.R_im),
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
                params={'alpha_an': self.alpha_an, 'beta_an': self.beta_an, 'tox_an': self.tox_an},
                laws=lambda s: [
                    RateLaw(s.target.c_an, -s.alpha_an * s.beta_an / s.redistribution_an.k * s.target.c_an),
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
                params={'u_theta': self.u_theta},
                laws=lambda s: [
                    RateLaw(
                        s.target.R_an,
                        where(s.target.c_an < s.u_theta, s.u_theta - s.target.c_an, 0),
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
                params={'alpha_im': self.alpha_im, 'beta_im': self.beta_im, 'tox_im': self.tox_im},
                laws=lambda s: [
                    RateLaw(s.target.c_im, -s.alpha_im * s.beta_im / s.redistribution_im.k * s.target.c_im),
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
                    RateLaw(
                        s.target.R_im,
                        where(s.target.c_im < s.resistance_an.u_theta, s.resistance_an.u_theta - s.target.c_im, 0),
                    ),
                ],
            ),
        ]
        return System(self.label, elements=[tumour], interactions=interactions)
