"""Normal, malignant, and leukaemic stem cells and their lineages.

The stem cells feed the lineages.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Literal

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, exp, log, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import pulse
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state
from ...general.reactions import ReactionInteraction

THERAPIES = ('none', 'pulsed', 'continuous')
BONE_MARROW_BLOOD_LEUKAEMIA_SOLVER = ScipyODESolver(method='BDF')


class BoneMarrowBloodElement(Element):
    """Normal and malignant cells in the bone marrow and blood, and cancer stem cells.

    The blood is the peripheral blood.

    Normal marrow cells renew as `r1 NBM log((b1 + b2) / (theta1 + NBM))`, mutate into blasts at the rate `m1` and
    into cancer stem cells at the rate `m3`, and move to the blood, where they arrive after the maturation time
    `tau1` with the survival `exp(-alpha1 tau1 - r2 APB(t - tau1))`. Blasts grow as `r3 ABM log(b3 / (theta3 + ABM))`
    and move to the blood at the rate `m4`. Cancer stem cells renew logistically and convert into blasts after the
    time `tau2`. Malignant cells inhibit normal ones in both places.

    The element holds the states and parameters and has no laws of its own: the interactions of
    `BoneMarrowBloodLeukaemiaSystem` read its parameters.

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

        r1:
            The growth rate of normal marrow cells.

        b1:
            The carrying capacity of normal marrow cells.

        b2:
            The carrying capacity of normal blood cells.

        theta1:
            The threshold of the renewal of normal marrow cells.

        m1:
            The mutation rate of normal marrow cells into blasts.

        m2:
            The largest release rate of normal marrow cells into the blood.

        theta2:
            The number of normal blood cells that halves the release.

        r2:
            The inhibition of the release by blood blasts.

        m3:
            The mutation rate of normal marrow cells into cancer stem cells.

        c1:
            The inhibition of normal marrow cells by marrow blasts.

        alpha1:
            The loss rate of normal cells during maturation.

        tau1:
            The maturation time of normal cells.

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

        tau2:
            The conversion time of cancer stem cells into blasts.

        r4:
            The inhibition of the conversion by blood blasts.

        d2:
            The loss rate of blood blasts.

        r5:
            The renewal rate of cancer stem cells.

        b4:
            The reciprocal carrying capacity of cancer stem cells.

    Examples:
        >>> from skcomplex.systems.biology.oncology import BoneMarrowBloodElement
        >>> BoneMarrowBloodElement('patient').tau1
        96.0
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
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.149,
        b1: Annotated[float, RealSet.open(0, oo)] = 58000000000000.0,
        b2: Annotated[float, RealSet.open(0, oo)] = 10000000000000.0,
        theta1: Annotated[float, RealSet.open(0, oo)] = 10000000000.0,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0013,
        m2: Annotated[float, RealSet.closed_open(0, oo)] = 27000.0,
        theta2: Annotated[float, RealSet.open(0, oo)] = 10000000000.0,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 1e-12,
        m3: Annotated[float, RealSet.closed_open(0, oo)] = 1e-07,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 1e-14,
        alpha1: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        tau1: Annotated[float, RealSet.open(0, oo)] = 96.0,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 1e-14,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0083,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.00396,
        b3: Annotated[float, RealSet.open(0, oo)] = 368800000000000.0,
        theta3: Annotated[float, RealSet.open(0, oo)] = 10000000000.0,
        m4: Annotated[float, RealSet.closed_open(0, oo)] = 0.0065,
        m5: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        alpha2: Annotated[float, RealSet.closed_open(0, oo)] = 0.002,
        tau2: Annotated[float, RealSet.open(0, oo)] = 576.0,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 1e-12,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        r5: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        b4: Annotated[float, RealSet.closed_open(0, oo)] = 1e-06,
    ) -> None:
        super().__init__(label)
        self.NBM = NBM
        self.NPB = NPB
        self.ABM = ABM
        self.APB = APB
        self.AS = AS
        self.r1 = r1
        self.b1 = b1
        self.b2 = b2
        self.theta1 = theta1
        self.m1 = m1
        self.m2 = m2
        self.theta2 = theta2
        self.r2 = r2
        self.m3 = m3
        self.c1 = c1
        self.alpha1 = alpha1
        self.tau1 = tau1
        self.c2 = c2
        self.d1 = d1
        self.r3 = r3
        self.b3 = b3
        self.theta3 = theta3
        self.m4 = m4
        self.m5 = m5
        self.alpha2 = alpha2
        self.tau2 = tau2
        self.r4 = r4
        self.d2 = d2
        self.r5 = r5
        self.b4 = b4


class LeukaemiaStemCellsElement(Element):
    """Normal and leukaemic stem cells that share a niche.

    Their progeny feeds back on them.

    Stem cells renew symmetrically at the rate `r e^-psi1` and differentiate symmetrically at the rate
    `m e^-psi1 e^-psi3`, where `psi1 = beta1 (NS + AS)` counts the stem cells in the niche and
    `psi2 = beta2 (NPr + ND + AD)` and `psi3 = beta3 (NPr + ND + AD)` count their progeny. Asymmetric division at
    the rate `r e^-psi1 e^-psi2` and symmetric differentiation feed the progenitors and the leukaemic cells.

    The element holds the states and parameters and has no laws of its own: the interactions of
    `LeukaemiaStemCellsSystem` read its parameters.

    Args:
        label:
            The label of the niche.

        NS:
            The initial normal stem cells.

        NPr:
            The initial normal progenitors.

        ND:
            The initial normal differentiated cells.

        AS:
            The initial leukaemic stem cells.

        AD:
            The initial differentiated leukaemic cells.

        r1:
            The symmetric renewal rate of normal stem cells.

        m1:
            The symmetric differentiation rate of normal stem cells.

        d1:
            The death rate of normal stem cells.

        r2:
            The asymmetric division rate of normal stem cells.

        r3:
            The proliferation rate of progenitors.

        d2:
            The rate at which progenitors leave their compartment.

        m2:
            The fraction of leaving progenitors that become differentiated cells.

        d3:
            The death rate of differentiated cells.

        r4:
            The symmetric renewal rate of leukaemic stem cells.

        m3:
            The symmetric differentiation rate of leukaemic stem cells.

        d4:
            The death rate of leukaemic stem cells.

        r5:
            The asymmetric division rate of leukaemic stem cells.

        d5:
            The death rate of differentiated leukaemic cells.

        beta1:
            The feedback gain of the stem cells.

        beta2:
            The feedback gain of the progeny on asymmetric division.

        beta3:
            The feedback gain of the progeny on differentiation.

    Examples:
        >>> from skcomplex.systems.biology.oncology import LeukaemiaStemCellsElement
        >>> LeukaemiaStemCellsElement('niche').beta1
        0.01
    """

    def __init__(
        self,
        label: str,
        *,
        NS: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        NPr: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        ND: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        AS: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
        m2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 0.7,
        m3: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        d4: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        r5: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        d5: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        beta1: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        beta2: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        beta3: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.NS = NS
        self.NPr = NPr
        self.ND = ND
        self.AS = AS
        self.AD = AD
        self.r1 = r1
        self.m1 = m1
        self.d1 = d1
        self.r2 = r2
        self.r3 = r3
        self.d2 = d2
        self.m2 = m2
        self.d3 = d3
        self.r4 = r4
        self.m3 = m3
        self.d4 = d4
        self.r5 = r5
        self.d5 = d5
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3


class StemCellDifferentiationElement(Element):
    """Normal and malignant lineages of stem cells and their progeny.

    The stem cells are quiescent, and the progeny are progenitors, basal cells, and differentiated cells.

    In each lineage the quiescent stem cells become progenitors at the rate `k12` and progenitors return at the rate
    `k21 (1 - NPr / (NPr + NPinf))`. Progenitors renew logistically, become basal cells, and basal cells
    differentiate. The renewal of normal progenitors gets the feedback `beta0 (1 - ND / (ND + kappa0))` of the
    differentiated cells. Normal progenitors mutate into malignant ones at the rate `m1`. A therapy multiplies the
    death rates of the progenitors and the basal cells by its dose, and that of the normal progenitors also by
    `1 + delta` times their renewal rate. A pulsed therapy multiplies them by 4 more for the time of its pulse.

    The element holds the states and parameters and has no laws of its own: the interactions of
    `StemCellDifferentiationSystem` read its parameters.

    Args:
        label:
            The label of the tissue.

        NSq:
            The initial normal quiescent stem cells.

        NPr:
            The initial normal progenitors.

        NBs:
            The initial normal basal cells.

        ND:
            The initial normal differentiated cells.

        ASq:
            The initial malignant quiescent stem cells.

        APr:
            The initial malignant progenitors.

        ABs:
            The initial malignant basal cells.

        AD:
            The initial malignant differentiated cells.

        d1:
            The death rate of normal quiescent stem cells.

        d2:
            The death rate of normal progenitors.

        d3:
            The death rate of normal basal cells.

        d4:
            The death rate of normal differentiated cells.

        d5:
            The death rate of malignant quiescent stem cells.

        d6:
            The death rate of malignant progenitors.

        d7:
            The death rate of malignant basal cells.

        d8:
            The death rate of malignant differentiated cells.

        k12:
            The rate at which normal quiescent stem cells become progenitors.

        k21:
            The largest rate at which normal progenitors return to quiescence.

        k23:
            The rate at which normal progenitors become basal cells.

        k34:
            The rate at which normal basal cells differentiate.

        k56:
            The rate at which malignant quiescent stem cells become progenitors.

        k65:
            The largest rate at which malignant progenitors return to quiescence.

        k67:
            The rate at which malignant progenitors become basal cells.

        k78:
            The rate at which malignant basal cells differentiate.

        r1:
            The renewal rate of normal progenitors.

        r2:
            The renewal rate of normal basal cells.

        r3:
            The renewal rate of malignant progenitors.

        r4:
            The renewal rate of malignant basal cells.

        m1:
            The mutation rate of normal progenitors.

        NPinf:
            The saturation constant of the return of normal progenitors.

        APinf:
            The saturation constant of the return of malignant progenitors.

        NPmax:
            The largest number of normal progenitors.

        APmax:
            The largest number of malignant progenitors.

        Nbmax:
            The largest number of normal basal cells.

        Abmax:
            The largest number of malignant basal cells.

        beta0:
            The feedback constant.

        kappa0:
            The number of differentiated cells that halves the feedback.

        delta:
            The weight of the renewal in the death the therapy causes to normal progenitors.

        up:
            The dose of the pulsed therapy.

        uc:
            The dose of the continuous therapy.

    Examples:
        >>> from skcomplex.systems.biology.oncology import StemCellDifferentiationElement
        >>> StemCellDifferentiationElement('tissue', uc=5.0).uc
        5.0
    """

    def __init__(
        self,
        label: str,
        *,
        NSq: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        NPr: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        NBs: Annotated[float, RealSet.closed_open(0, oo)] = 2000.0,
        ND: Annotated[float, RealSet.closed_open(0, oo)] = 2000.0,
        ASq: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        APr: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        ABs: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        d4: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d5: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d6: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        d7: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        d8: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        k12: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        k21: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        k23: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        k34: Annotated[float, RealSet.closed_open(0, oo)] = 0.06,
        k56: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        k65: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        k67: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        k78: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        NPinf: Annotated[float, RealSet.open(0, oo)] = 100.0,
        APinf: Annotated[float, RealSet.open(0, oo)] = 100.0,
        NPmax: Annotated[float, RealSet.open(0, oo)] = 10000.0,
        APmax: Annotated[float, RealSet.open(0, oo)] = 50000.0,
        Nbmax: Annotated[float, RealSet.open(0, oo)] = 10000.0,
        Abmax: Annotated[float, RealSet.open(0, oo)] = 5000.0,
        beta0: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        kappa0: Annotated[float, RealSet.open(0, oo)] = 2000.0,
        delta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        up: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
        uc: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.NSq = NSq
        self.NPr = NPr
        self.NBs = NBs
        self.ND = ND
        self.ASq = ASq
        self.APr = APr
        self.ABs = ABs
        self.AD = AD
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.d4 = d4
        self.d5 = d5
        self.d6 = d6
        self.d7 = d7
        self.d8 = d8
        self.k12 = k12
        self.k21 = k21
        self.k23 = k23
        self.k34 = k34
        self.k56 = k56
        self.k65 = k65
        self.k67 = k67
        self.k78 = k78
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        self.r4 = r4
        self.m1 = m1
        self.NPinf = NPinf
        self.APinf = APinf
        self.NPmax = NPmax
        self.APmax = APmax
        self.Nbmax = Nbmax
        self.Abmax = Abmax
        self.beta0 = beta0
        self.kappa0 = kappa0
        self.delta = delta
        self.up = up
        self.uc = uc


class StemCellDifferentiationSystem(BaseSystem):
    """The eight-compartment system of normal and malignant stem-cell lineages.

    The system includes feedback and therapy.

    Each lineage runs from quiescent stem cells through progenitors and basal cells to differentiated cells, and normal
    progenitors mutate into malignant ones. The mutation rate `m1 = m0 (1 + w)` carries the random factor `w`, which is
    drawn once per run from the uniform distribution on `[0, 1)` with the seed. The parameters and the initial cells are
    those of the book's table, with `beta0` at the top of its range. The book gives no value for `delta`, so it defaults
    to 1, and no times for the pulse of a pulsed therapy. The book prints the death rates off the pulse as the death
    rates times the dose, and the system keeps that. Time is in the units of the source. Under the continuous therapy
    the lineages settle on a steady state in which the mutation feeds a small malignant population. The system has the
    normal cells `tissue.NSq`, `tissue.NPr`, `tissue.NBs`, and `tissue.ND` and the malignant cells `tissue.ASq`,
    `tissue.APr`, `tissue.ABs`, and `tissue.AD`.

    Args:
        m0:
            The mutation rate without the random factor.

        beta0:
            The feedback constant.

        delta:
            The weight of the renewal in the death the therapy causes to normal progenitors.

        therapy:
            The mode of therapy, `'none'`, `'pulsed'`, or `'continuous'`.

        start:
            The time the pulse of a pulsed therapy starts.

        duration:
            The duration of the pulse of a pulsed therapy.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random factor of the mutation rate.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Calmelet et al. 2010

    Examples:
        >>> from skcomplex.systems.biology.oncology import StemCellDifferentiationSystem
        >>> 0.005 <= StemCellDifferentiationSystem(random_state=1).prepare().system_.elements[0].m1 < 0.01
        True
    """

    _topics = ('stem cells', 'cancer stem cells', 'ode', 'feedback', 'random')

    def __init__(
        self,
        *,
        m0: float = 0.005,
        beta0: float = 5.0,
        delta: float = 1.0,
        therapy: Literal['none', 'pulsed', 'continuous'] = 'continuous',
        start: float = 100.0,
        duration: float = 100.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 2000.0,
        dt: float | None = 10.0,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.m0 = m0
        self.beta0 = beta0
        self.delta = delta
        self.therapy = therapy
        self.start = start
        self.duration = duration

    def _check(self) -> None:
        """Raise an error for an unknown therapy or a negative start or duration of the pulse.

        Raises:
            ValidationError:
                The therapy is unknown, or the start or the duration of the pulse is negative.
        """
        super()._check()
        if self.therapy not in THERAPIES:
            error_msg = (
                f'The therapy of StemCellDifferentiationSystem {self.label!r} is {self.therapy!r}. Use one of '
                f'{", ".join(THERAPIES)}.'
            )
            raise ValidationError(error_msg)
        for name in ('start', 'duration'):
            if getattr(self, name) < 0:
                error_msg = (
                    f'The {name} of StemCellDifferentiationSystem {self.label!r} is {getattr(self, name)!r}. Give a '
                    'nonnegative number.'
                )
                raise ValidationError(error_msg)

    @staticmethod
    def _get_normal_renewal(target: SimpleNamespace) -> Expression:
        """Return the renewal rate of normal progenitors.

        The feedback of the differentiated cells raises it.
        """
        feedback = target.beta0 * (1 - target.ND / (target.ND + target.kappa0))
        renewal: Expression = (target.r1 + feedback) * (1 - target.NPr / target.NPmax)
        return renewal

    def _get_therapy_deaths(
        self,
        s: SimpleNamespace,
        therapy: str,
        start: float,
        duration: float,
    ) -> tuple[Expression, Expression]:
        """Return the death rate of normal progenitors under a therapy.

        The factor of the other death rates comes with it.
        """
        target = s.target
        if therapy == 'continuous':
            return target.d2 * target.uc * (1 + target.delta * self._get_normal_renewal(target)), target.uc
        if therapy == 'pulsed':
            on = pulse(s.t, start, duration)
            return target.d2 * target.up * (1 + on * target.delta * self._get_normal_renewal(target)), target.up * (
                1 + 3 * on
            )
        return target.d2, SR(1)

    def _prepare(self, context: None = None) -> None:
        """Set the system of the eight-compartment system of stem-cell lineages.

        The lineages are normal and malignant.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        m1 = self.m0 * (1 + check_random_state(self.random_state).uniform())
        tissue = StemCellDifferentiationElement(
            'tissue',
            m1=m1,
            beta0=self.beta0,
            delta=self.delta,
        )
        interactions = [
            ReactionInteraction(
                'normal_quiescent_death',
                target='tissue',
                reactants={'NSq': 1},
                propensity=lambda s: s.target.d1 * s.target.NSq,
            ),
            ReactionInteraction(
                'normal_activation',
                target='tissue',
                reactants={'NSq': 1},
                products={'NPr': 1},
                propensity=lambda s: s.target.k12 * s.target.NSq,
            ),
            ReactionInteraction(
                'normal_return',
                target='tissue',
                reactants={'NPr': 1},
                products={'NSq': 1},
                propensity=lambda s: s.target.k21 * (1 - s.target.NPr / (s.target.NPr + s.target.NPinf)) * s.target.NPr,
            ),
            Interaction(
                'normal_renewal',
                roles={'target': 'tissue'},
                laws=lambda s: [RateLaw(s.target.NPr, self._get_normal_renewal(s.target) * s.target.NPr)],
            ),
            Interaction(
                'normal_progenitor_death',
                roles={'target': 'tissue'},
                laws=lambda s: [
                    RateLaw(
                        s.target.NPr,
                        -self._get_therapy_deaths(s, self.therapy, self.start, self.duration)[0] * s.target.NPr,
                    ),
                ],
            ),
            ReactionInteraction(
                'mutation',
                target='tissue',
                reactants={'NPr': 1},
                products={'APr': 1},
                propensity=lambda s: s.target.m1 * s.target.NPr,
            ),
            ReactionInteraction(
                'normal_commitment',
                target='tissue',
                reactants={'NPr': 1},
                products={'NBs': 1},
                propensity=lambda s: s.target.k23 * s.target.NPr,
            ),
            Interaction(
                'normal_basal_death',
                roles={'target': 'tissue'},
                laws=lambda s: [
                    RateLaw(
                        s.target.NBs,
                        -s.target.d3
                        * self._get_therapy_deaths(s, self.therapy, self.start, self.duration)[1]
                        * s.target.NBs,
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_differentiation',
                target='tissue',
                reactants={'NBs': 1},
                products={'ND': 1},
                propensity=lambda s: s.target.k34 * s.target.NBs,
            ),
            Interaction(
                'normal_basal_growth',
                roles={'target': 'tissue'},
                laws=lambda s: [
                    RateLaw(s.target.NBs, s.target.r2 * (1 - s.target.NBs / s.target.Nbmax) * s.target.NBs),
                ],
            ),
            ReactionInteraction(
                'normal_death',
                target='tissue',
                reactants={'ND': 1},
                propensity=lambda s: s.target.d4 * s.target.ND,
            ),
            ReactionInteraction(
                'malignant_quiescent_death',
                target='tissue',
                reactants={'ASq': 1},
                propensity=lambda s: s.target.d5 * s.target.ASq,
            ),
            ReactionInteraction(
                'malignant_activation',
                target='tissue',
                reactants={'ASq': 1},
                products={'APr': 1},
                propensity=lambda s: s.target.k56 * s.target.ASq,
            ),
            ReactionInteraction(
                'malignant_return',
                target='tissue',
                reactants={'APr': 1},
                products={'ASq': 1},
                propensity=lambda s: s.target.k65 * (1 - s.target.APr / (s.target.APr + s.target.APinf)) * s.target.APr,
            ),
            Interaction(
                'malignant_renewal',
                roles={'target': 'tissue'},
                laws=lambda s: [
                    RateLaw(s.target.APr, s.target.r3 * (1 - s.target.APr / s.target.APmax) * s.target.APr),
                ],
            ),
            Interaction(
                'malignant_progenitor_death',
                roles={'target': 'tissue'},
                laws=lambda s: [
                    RateLaw(
                        s.target.APr,
                        -s.target.d6
                        * self._get_therapy_deaths(s, self.therapy, self.start, self.duration)[1]
                        * s.target.APr,
                    ),
                ],
            ),
            ReactionInteraction(
                'malignant_commitment',
                target='tissue',
                reactants={'APr': 1},
                products={'ABs': 1},
                propensity=lambda s: s.target.k67 * s.target.APr,
            ),
            Interaction(
                'malignant_basal_death',
                roles={'target': 'tissue'},
                laws=lambda s: [
                    RateLaw(
                        s.target.ABs,
                        -s.target.d7
                        * self._get_therapy_deaths(s, self.therapy, self.start, self.duration)[1]
                        * s.target.ABs,
                    ),
                ],
            ),
            ReactionInteraction(
                'malignant_differentiation',
                target='tissue',
                reactants={'ABs': 1},
                products={'AD': 1},
                propensity=lambda s: s.target.k78 * s.target.ABs,
            ),
            Interaction(
                'malignant_basal_growth',
                roles={'target': 'tissue'},
                laws=lambda s: [
                    RateLaw(s.target.ABs, s.target.r4 * (1 - s.target.ABs / s.target.Abmax) * s.target.ABs),
                ],
            ),
            ReactionInteraction(
                'malignant_death',
                target='tissue',
                reactants={'AD': 1},
                propensity=lambda s: s.target.d8 * s.target.AD,
            ),
        ]
        self.system_ = System(self.label, elements=[tissue], interactions=interactions)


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

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, by default the one the system is tuned to, or `'auto'` for the one the
            problem chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Afenya, Ouifki, and Mundle 2019

    Examples:
        >>> from skcomplex.systems.biology.oncology import BoneMarrowBloodLeukaemiaSystem
        >>> BoneMarrowBloodLeukaemiaSystem(tau1=144.0).prepare().system_.elements[0].tau1
        144.0
    """

    _topics = ('leukaemia', 'stem cells', 'delay', 'bone marrow')

    def __init__(
        self,
        *,
        m1: float = 0.0013,
        m3: float = 1e-07,
        tau1: float = 96.0,
        tau2: float = 576.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 3000.0,
        dt: float | None = 10.0,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = BONE_MARROW_BLOOD_LEUKAEMIA_SOLVER,
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.m1 = m1
        self.m3 = m3
        self.tau1 = tau1
        self.tau2 = tau2

    def _prepare(self, context: None = None) -> None:
        """Set the system of the bone marrow and blood system of leukaemia.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        patient = BoneMarrowBloodElement('patient', m1=self.m1, m3=self.m3, tau1=self.tau1, tau2=self.tau2)
        interactions = [
            Interaction(
                'marrow_growth',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(
                        s.target.NBM,
                        s.target.r1
                        * s.target.NBM
                        * log((s.target.b1 + s.target.b2) / (s.target.theta1 + s.target.NBM)),
                    ),
                ],
            ),
            ReactionInteraction(
                'mutation',
                target='patient',
                reactants={'NBM': 1},
                products={'ABM': 1},
                propensity=lambda s: s.target.m1 * s.target.NBM,
            ),
            ReactionInteraction(
                'stem_mutation',
                target='patient',
                reactants={'NBM': 1},
                products={'AS': 1},
                propensity=lambda s: s.target.m3 * s.target.NBM,
            ),
            Interaction(
                'release',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(
                        s.target.NBM,
                        -s.target.m2
                        * s.target.NBM
                        * exp(-s.target.r2 * s.target.APB)
                        / (s.target.theta2 + s.target.NPB),
                    ),
                ],
            ),
            Interaction(
                'arrival',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(
                        s.target.NPB,
                        s.target.m2
                        * s.target.NBM(t=s.t - s.target.tau1)
                        * exp(-s.target.alpha1 * s.target.tau1 - s.target.r2 * s.target.APB(t=s.t - s.target.tau1))
                        / (s.target.theta2 + s.target.NPB(t=s.t - s.target.tau1)),
                    ),
                ],
            ),
            ReactionInteraction(
                'marrow_competition',
                target='patient',
                reactants={'NBM': 1},
                modifiers={'ABM': 1},
                propensity=lambda s: s.target.c1 * s.target.NBM * s.target.ABM,
            ),
            ReactionInteraction(
                'blood_competition',
                target='patient',
                reactants={'NPB': 1},
                modifiers={'APB': 1},
                propensity=lambda s: s.target.c2 * s.target.NPB * s.target.APB,
            ),
            ReactionInteraction(
                'blood_death',
                target='patient',
                reactants={'NPB': 1},
                propensity=lambda s: s.target.d1 * s.target.NPB,
            ),
            Interaction(
                'leukaemic_growth',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(
                        s.target.ABM,
                        s.target.r3 * s.target.ABM * log(s.target.b3 / (s.target.theta3 + s.target.ABM)),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_release',
                target='patient',
                reactants={'ABM': 1},
                products={'APB': 1},
                propensity=lambda s: s.target.m4 * s.target.ABM,
            ),
            Interaction(
                'conversion_arrival',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(
                        s.target.ABM,
                        s.target.m5
                        * exp(-s.target.alpha2 * s.target.tau2 - s.target.r4 * s.target.APB(t=s.t - s.target.tau2))
                        * s.target.AS(t=s.t - s.target.tau2),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_death',
                target='patient',
                reactants={'APB': 1},
                propensity=lambda s: s.target.d2 * s.target.APB,
            ),
            Interaction(
                'stem_growth',
                roles={'target': 'patient'},
                laws=lambda s: [RateLaw(s.target.AS, s.target.r5 * s.target.AS * (1 - s.target.b4 * s.target.AS))],
            ),
            Interaction(
                'conversion',
                roles={'target': 'patient'},
                laws=lambda s: [RateLaw(s.target.AS, -s.target.m5 * exp(-s.target.r4 * s.target.APB) * s.target.AS)],
            ),
        ]
        self.system_ = System(
            self.label,
            elements=[patient],
            interactions=interactions,
        )


class LeukaemiaStemCellsSystem(BaseSystem):
    """Normal and leukaemic stem cells that compete for one niche.

    They compete through the feedback of their progeny.

    Both kinds of stem cells renew at the rate `r e^-psi1 - m e^-psi1 e^-psi3`, where `psi1` counts the stem cells in
    the niche and `psi3` their progeny, so the kind with the larger net renewal excludes the other. With the defaults
    the leukaemic stem cells win and take over, and with `r4 = 0.5` the leukaemia is controlled. The book gives ranges
    for the rates, and the defaults are values in them with the feedback gains `0.01` of the book. The book gives no
    initial cells, so a niche of 100 normal stem cells receives one leukaemic stem cell. The system has the normal cells
    `niche.NS`, `niche.NPr`, and `niche.ND` and the leukaemic cells `niche.AS` and `niche.AD`.

    Args:
        NS:
            The initial normal stem cells.

        AS:
            The initial leukaemic stem cells.

        r1:
            The symmetric renewal rate of normal stem cells.

        m1:
            The symmetric differentiation rate of normal stem cells.

        d1:
            The death rate of normal stem cells.

        r4:
            The symmetric renewal rate of leukaemic stem cells.

        m3:
            The symmetric differentiation rate of leukaemic stem cells.

        d4:
            The death rate of leukaemic stem cells.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - MacLean, Lo Celso, and Stumpf 2013

    Examples:
        >>> from skcomplex.systems.biology.oncology import LeukaemiaStemCellsSystem
        >>> LeukaemiaStemCellsSystem(r4=0.5).prepare().system_.elements[0].r4
        0.5
    """

    _topics = ('leukaemia', 'stem cells', 'ode', 'feedback', 'competition')

    def __init__(
        self,
        *,
        NS: float = 100.0,
        AS: float = 1.0,
        r1: float = 0.6,
        m1: float = 0.2,
        d1: float = 0.1,
        r4: float = 0.7,
        m3: float = 0.2,
        d4: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 500.0,
        dt: float | None = 1.0,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.NS = NS
        self.AS = AS
        self.r1 = r1
        self.m1 = m1
        self.d1 = d1
        self.r4 = r4
        self.m3 = m3
        self.d4 = d4

    def _prepare(self, context: None = None) -> None:
        """Set the system of normal and leukaemic stem cells.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        niche = LeukaemiaStemCellsElement(
            'niche',
            NS=self.NS,
            AS=self.AS,
            r1=self.r1,
            m1=self.m1,
            d1=self.d1,
            r4=self.r4,
            m3=self.m3,
            d4=self.d4,
        )
        interactions = [
            Interaction(
                'normal_renewal',
                roles={'target': 'niche'},
                laws=lambda s: [
                    RateLaw(
                        s.target.NS,
                        s.target.r1 * s.target.NS * exp(-s.target.beta1 * (s.target.NS + s.target.AS)),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_differentiation',
                target='niche',
                reactants={'NS': 1},
                products={'NPr': 2},
                propensity=lambda s: s.target.m1
                * exp(-s.target.beta3 * (s.target.NPr + s.target.ND + s.target.AD))
                * s.target.NS
                * exp(-s.target.beta1 * (s.target.NS + s.target.AS)),
            ),
            ReactionInteraction(
                'normal_death',
                target='niche',
                reactants={'NS': 1},
                propensity=lambda s: s.target.d1 * s.target.NS,
            ),
            Interaction(
                'normal_division',
                roles={'target': 'niche'},
                laws=lambda s: [
                    RateLaw(
                        s.target.NPr,
                        s.target.r2
                        * exp(-s.target.beta2 * (s.target.NPr + s.target.ND + s.target.AD))
                        * s.target.NS
                        * exp(-s.target.beta1 * (s.target.NS + s.target.AS)),
                    ),
                ],
            ),
            Interaction(
                'progenitor_growth',
                roles={'target': 'niche'},
                laws=lambda s: [RateLaw(s.target.NPr, s.target.r3 * s.target.NPr)],
            ),
            Interaction(
                'progenitor_loss',
                roles={'target': 'niche'},
                laws=lambda s: [RateLaw(s.target.NPr, -s.target.d2 * s.target.NPr)],
            ),
            Interaction(
                'maturation',
                roles={'target': 'niche'},
                laws=lambda s: [RateLaw(s.target.ND, s.target.m2 * s.target.d2 * s.target.NPr)],
            ),
            ReactionInteraction(
                'differentiated_death',
                target='niche',
                reactants={'ND': 1},
                propensity=lambda s: s.target.d3 * s.target.ND,
            ),
            Interaction(
                'leukaemic_renewal',
                roles={'target': 'niche'},
                laws=lambda s: [
                    RateLaw(
                        s.target.AS,
                        s.target.r4 * s.target.AS * exp(-s.target.beta1 * (s.target.NS + s.target.AS)),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_differentiation',
                target='niche',
                reactants={'AS': 1},
                products={'AD': 2},
                propensity=lambda s: s.target.m3
                * exp(-s.target.beta3 * (s.target.NPr + s.target.ND + s.target.AD))
                * s.target.AS
                * exp(-s.target.beta1 * (s.target.NS + s.target.AS)),
            ),
            ReactionInteraction(
                'leukaemic_death',
                target='niche',
                reactants={'AS': 1},
                propensity=lambda s: s.target.d4 * s.target.AS,
            ),
            Interaction(
                'leukaemic_division',
                roles={'target': 'niche'},
                laws=lambda s: [
                    RateLaw(
                        s.target.AD,
                        s.target.r5
                        * exp(-s.target.beta2 * (s.target.NPr + s.target.ND + s.target.AD))
                        * s.target.AS
                        * exp(-s.target.beta1 * (s.target.NS + s.target.AS)),
                    ),
                ],
            ),
            ReactionInteraction(
                'leukaemic_progeny_death',
                target='niche',
                reactants={'AD': 1},
                propensity=lambda s: s.target.d5 * s.target.AD,
            ),
        ]
        self.system_ = System(self.label, elements=[niche], interactions=interactions)
