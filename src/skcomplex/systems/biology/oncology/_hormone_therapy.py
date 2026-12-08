"""Oncology systems: prostate and breast cancers under hormone therapy."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, log, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import BaseLaw, EventLaw, RateLaw
from ....core.components.laws.utils import hill, pulse_train
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.reactions import ReactionInteraction
from ..common.pharmacokinetics import DosingInteraction

PATIENT_FACTORS = {
    1: {
        'on': (0.956156, 0.00130716, 0.995718, 0.0, 0.0, 1.00181),
        'off': (1.00223, 0.1, 1.00392, 0.8),
        'cells': (17.84, 0.778, 0.382),
    },
    2: {
        'on': (0.925733, 0.00737385, 0.990242, 0.000130721, 0.0, 1.00339),
        'off': (1.00089, 0.1, 1.00147, 1.00079),
        'cells': (13.43, 1.57, 0.0),
    },
    3: {
        'on': (0.931568, 0.0, 0.992614, 0.00083635, 0.0, 1.00242),
        'off': (1.00306, 0.1, 1.0025, 1.00282),
        'cells': (11.02, 0.976, 0.0),
    },
}
PROSTATE_ANDROGEN_RECEPTOR_SOLVER = ScipyODESolver(method='LSODA')
TAMOXIFEN_CELL_CYCLE_SOLVER = ScipyODESolver(method='LSODA')


class AndrogenReceptorProstateElement(Element):
    """Normal epithelium and prostate cancer cells with tissue and serum PSA.

    The cells are driven by activated androgen receptors.

    The normal cells follow `dN/dt = r1 N (1 - (N + c1 (AD + AI)) / b1) - d1 N`, the dependent cells
    `dAD/dt = r2 AD (1 - m1)(1 - L) - d2 AD`, and the independent cells `dAI/dt = r3 AI (1 - (c1 N + AD + AI) / b3)
    - d3 AI + m1 r2 AD (1 - L)`, where `L = (c1 N + AD + AI) / b2`. The rates are
    `r_i = psi1_i UD^2 / (psi2^2 + UD^2) + phi1_i UT^2 / (phi2^2 + UT^2)` and `d_i = psi3_i / (psi4 + UD + UT)` for
    the receptors activated by DHT, `UD`, and by testosterone, `UT`. The tissue PSA follows
    `dUIP/dt = -du1 UIP Nf - gamma_p UIP (AD + AI)^2 / (KP + AD + AI) - du2 UIP + r4`, with the production
    `r4 = sum_i beta_i (UT + UD + sigma) X_i` over the cell types, and the serum PSA gains the leaks and is cleared
    at `du3`. The capacity of the normal cells `b1` and their share `Nf = N / b1` follow the prostate volume
    `v1 a^phi / (v2^phi + a^phi) + v3` at the age `a`, divided by the volume `Vc` of a billion cells.

    The element holds the states and has no laws of its own. The interactions of `ProstateAndrogenReceptorSystem` hold
    the parameters.

    Args:
        label:
            The label of the prostate.

        N:
            The initial normal epithelial cells.

        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        UIP:
            The initial tissue PSA.

        UP:
            The initial serum PSA.

    Examples:
        >>> from skcomplex.systems.biology.oncology import AndrogenReceptorProstateElement
        >>> AndrogenReceptorProstateElement('prostate').N
        1.5
    """

    def __init__(
        self,
        label: str,
        *,
        N: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        AI: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        UIP: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        UP: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.N = N
        self.AD = AD
        self.AI = AI
        self.UIP = UIP
        self.UP = UP


class AndrogenSuppressionElement(Element):
    """Androgen-dependent and androgen-independent prostate cancer cells.

    The cells are under continuous androgen suppression.

    The dependent cells follow `dAD/dt = r1 U (1 - b (AD + c1 AI)) AD - (d1 + m1)(1 - U / U0) AD`, the independent
    cells `dAI/dt = r2 (1 - b (AI + c2 AD)) AI + m1 (1 - U / U0) AD`, and the serum androgen
    `du/dt = -du (U - U0) - U0 du a`, which the drug efficacy `a` lowers to `U0 (1 - a)`.

    The element holds the states and has no laws of its own. The interactions of `ContinuousAndrogenSuppressionSystem`
    hold the parameters.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial number of androgen-dependent cells.

        AI:
            The initial number of androgen-independent cells.

        U:
            The initial serum androgen concentration.

    Examples:
        >>> from skcomplex.systems.biology.oncology import AndrogenSuppressionElement
        >>> AndrogenSuppressionElement('tumour', AD=12.0).AD
        12.0
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        AI: Annotated[float, RealSet.closed_open(0, oo)] = 0.14,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AI = AI
        self.U = U


class CellQuotaProstateElement(Element):
    """Prostate cancer cells that follow their androgen cell quota.

    The growth and the mutation of the cells follow the quota, and the cells release PSA.

    The cells grow at the Droop rate `rm (1 - q_i / Q_i)`, die at `d_i`, and switch from dependent to independent at
    `mx1 m501^n / (Q1^n + m501^n)` and back at `mx2 Q2^n / (Q2^n + m502^n)`. The quotas follow
    `dQ_i/dt = vm (qm - Q_i) / (qm - q_i) U / (U + v50) - rm (Q_i - q_i) - d3 Q_i`, and the serum PSA
    `dP/dt = r0 (AD + AI) + r1 AD Q1^theta / (Q1^theta + rho1^theta) + r2 AI Q2^theta / (Q2^theta + rho2^theta)
    - du P`. The serum androgen relaxes at the rate `du1` to `Umin` during the `width` days of therapy that open
    every `period` days and to `U0` otherwise.

    The element holds the states and has no laws of its own. The interactions of `ProstateCellQuotaSystem` hold the
    parameters.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial number of androgen-dependent cells.

        AI:
            The initial number of androgen-independent cells.

        Q1:
            The initial cell quota of the dependent cells.

        Q2:
            The initial cell quota of the independent cells.

        P:
            The initial serum PSA.

        U:
            The initial serum androgen.

    Examples:
        >>> from skcomplex.systems.biology.oncology import CellQuotaProstateElement
        >>> CellQuotaProstateElement('tumour').AD
        15.0
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
        AI: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        Q1: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        Q2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        P: Annotated[float, RealSet.closed_open(0, oo)] = 3.4,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AI = AI
        self.Q1 = Q1
        self.Q2 = Q2
        self.P = P
        self.U = U


class IntermittentSuppressionElement(Element):
    """Prostate cancer cells under androgen suppression switched by PSA.

    PSA thresholds switch the suppression on and off.

    The dependent cells follow `dAD/dt = r1 (k1 + (1 - k1) U / (U + k2)) AD - d1 (k3 + (1 - k3) U / (U + k4)) AD
    - m1 (1 - U / U0) AD`, the independent cells `dAI/dt = m1 (1 - U / U0) AD + r2 (1 - U / U0) AI - d2 AI`, and
    the serum androgen `du/dt = -du (U - U0) - U0 du u`. The therapy `u` turns 1 when the PSA `x1 AD + x2 AI` rises
    through `h1` and 0 when it falls through `h0`.

    The element holds the states and has no laws of its own. The interactions of
    `IdetaIntermittentAndrogenSystem` hold the parameters.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial number of androgen-dependent cells.

        AI:
            The initial number of androgen-independent cells.

        U:
            The initial serum androgen concentration.

        u:
            The initial therapy, 1 on and 0 off.

    Examples:
        >>> from skcomplex.systems.biology.oncology import IntermittentSuppressionElement
        >>> IntermittentSuppressionElement('tumour').AD
        5.0
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        AI: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
        u: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AI = AI
        self.U = U
        self.u = u


class PiecewiseLinearProstateElement(Element):
    """Prostate cancer cells under intermittent therapy.

    The cells are androgen-dependent, reversibly independent, or irreversibly independent.

    During therapy, `u = 1`, the cells follow `dAD/dt = w11_on AD`, `dAIR/dt = w21_on AD + w22_on AIR`, and
    `dAII/dt = w31_on AD + w32_on AIR + w33_on AII`. Off therapy they follow `dAD/dt = w11_off AD + w12_off AIR`,
    `dAIR/dt = w22_off AIR`, and `dAII/dt = w33_off AII`. Switches on the PSA `x1 AD + x2 AIR + x3 AII` set the
    therapy `u`.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial androgen-dependent cells.

        AIR:
            The initial reversibly independent cells.

        AII:
            The initial irreversibly independent cells.

        u:
            The initial therapy, 1 on and 0 off.

    Examples:
        >>> from skcomplex.systems.biology.oncology import PiecewiseLinearProstateElement
        >>> PiecewiseLinearProstateElement('tumour').u
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 17.84,
        AIR: Annotated[float, RealSet.closed_open(0, oo)] = 0.778,
        AII: Annotated[float, RealSet.closed_open(0, oo)] = 0.382,
        u: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AIR = AIR
        self.AII = AII
        self.u = u


class PiecewiseLinearAndrogenInteraction(Interaction):
    """The linear growth and transitions of each mode.

    The laws read the values of the target, a `PiecewiseLinearProstateElement`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element whose values the laws change.

        w11_on:
            The net growth rate of the dependent cells during therapy.

        w21_on:
            The rate at which dependent cells adapt during therapy.

        w22_on:
            The net growth rate of the adapted cells during therapy.

        w31_on:
            The rate at which dependent cells mutate during therapy.

        w32_on:
            The rate at which adapted cells mutate during therapy.

        w33_on:
            The net growth rate of the mutated cells during therapy.

        w11_off:
            The net growth rate of the dependent cells off therapy.

        w12_off:
            The rate at which adapted cells return to dependence off therapy.

        w22_off:
            The net growth rate of the adapted cells off therapy.

        w33_off:
            The net growth rate of the mutated cells off therapy.

    Examples:
        >>> from skcomplex.systems.biology.oncology import PiecewiseLinearAndrogenInteraction
        >>> PiecewiseLinearAndrogenInteraction('piecewise_linear_androgen', target='target').target
        'target'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        w11_on: float = -0.043844,
        w21_on: float = 0.00130716,
        w22_on: float = -0.004282,
        w31_on: float = 0.0,
        w32_on: float = 0.0,
        w33_on: float = 0.00181,
        w11_off: float = 0.00223,
        w12_off: float = 0.1,
        w22_off: float = 0.00392,
        w33_off: float = -0.2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.w11_on = w11_on
        self.w21_on = w21_on
        self.w22_on = w22_on
        self.w31_on = w31_on
        self.w32_on = w32_on
        self.w33_on = w33_on
        self.w11_off = w11_off
        self.w12_off = w12_off
        self.w22_off = w22_off
        self.w33_off = w33_off

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the linear growth and transitions of each mode.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        s = context.target
        on, off = s.u, 1 - s.u
        self.laws_: list[BaseLaw] = [
            RateLaw(s.AD, on * context.w11_on * s.AD + off * (context.w11_off * s.AD + context.w12_off * s.AIR)),
            RateLaw(s.AIR, on * (context.w21_on * s.AD + context.w22_on * s.AIR) + off * context.w22_off * s.AIR),
            RateLaw(
                s.AII,
                on * (context.w31_on * s.AD + context.w32_on * s.AIR + context.w33_on * s.AII)
                + off * context.w33_off * s.AII,
            ),
        ]


class TamoxifenTumourElement(Element):
    """Breast tumour in three Gompertzian cell-cycle phases under tamoxifen.

    The model includes the metabolite of tamoxifen and the lymphocytes.

    The phases follow `dAg/dt = -mg Ag L + 2 mm Am L - a1 Ag (UX + delta1 UH)`, `dAs/dt = -ms As + mg Ag L`, and
    `dAm/dt = -mm Am L + ms As`, with `L = log(Asat / (Ag + As + Am))`. Tamoxifen passes from the gut `X0` through
    `X1` to the plasma `X2`, `dX0/dt = -k01 X0 + u(t)`, `dX1/dt = k01 X0 - k12 X1`,
    `dX2/dt = k12 X1 - (du1 + k23) X2`, and the plasma turns it into 4-hydroxytamoxifen,
    `dX3/dt = k23 X2 - du2 X3`, with the concentrations `UX = X2 / V` and `UH = X3 / V`. The lymphocytes follow
    `dE/dt = s - d1 E - a2 E (UX + delta2 UH)`, and tamoxifen enters the gut at the constant rate `u`.

    The element holds the states and has no laws of its own. The interactions of `TamoxifenCellCycleSystem` hold the
    parameters.

    Args:
        label:
            The label of the tumour.

        Ag:
            The initial volume of cells in the growth phase.

        As:
            The initial volume of cells in the synthesis phase.

        Am:
            The initial volume of cells in mitosis.

        X0:
            The initial tamoxifen in the gut.

        X1:
            The initial tamoxifen in the second compartment.

        X2:
            The initial tamoxifen in the plasma.

        X3:
            The initial 4-hydroxytamoxifen.

        E:
            The initial circulating lymphocytes, in millions.

    Examples:
        >>> from skcomplex.systems.biology.oncology import TamoxifenTumourElement
        >>> TamoxifenTumourElement('tumour').Ag
        900.0
    """

    def __init__(
        self,
        label: str,
        *,
        Ag: Annotated[float, RealSet.closed_open(0, oo)] = 900.0,
        As: Annotated[float, RealSet.closed_open(0, oo)] = 50.0,
        Am: Annotated[float, RealSet.closed_open(0, oo)] = 50.0,
        X0: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        X1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        X2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        X3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.Ag = Ag
        self.As = As
        self.Am = Am
        self.X0 = X0
        self.X1 = X1
        self.X2 = X2
        self.X3 = X3
        self.E = E


class TherapySwitchInteraction(Interaction):
    """Switch of the therapy state of a tumour when a signal crosses a threshold.

    The switch sets the state to a value when the signal crosses in a direction.

    A pair of switches, one that sets the therapy to 1 when the signal rises through a high threshold and one that
    sets it to 0 when the signal falls through a low one, is the relay with hysteresis of intermittent therapy. Every
    switch is an event labelled by the interaction.

    Args:
        label:
            The label of the interaction and of its events.

        target:
            The path of the tumour.

        signal:
            A function of the namespace that returns the signal, such as the PSA of the tumour.

        threshold:
            The value of the signal at the switch.

        value:
            The value of the therapy state after the switch.

        state:
            The name of the therapy state.

        direction:
            The direction of the crossing, 1 for a rising and -1 for a falling signal.

        params:
            The parameters the signal reads as `s.<name>`, by name, or `None` for none.

    Raises:
        ValidationError:
            The direction is not -1, 0, or 1, or the signal is not a function.

    Examples:
        >>> from skcomplex.systems.biology.oncology import TherapySwitchInteraction
        >>> switch = TherapySwitchInteraction('on', target='tumour', signal=lambda s: s.target.AD, threshold=15.0)
        >>> switch.threshold
        15.0
    """

    _law_classes = (EventLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        signal: Callable[[SimpleNamespace], object],
        threshold: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        value: float = 1.0,
        state: str = 'u',
        direction: int = 1,
        params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, params=params)
        self.target = target
        self.signal = signal
        self.threshold = threshold
        self.value = value
        self.state = state
        self.direction = direction

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The direction is not -1, 0, or 1, or the signal is not a function.
        """
        super()._check()
        if self.direction not in (-1, 0, 1):
            error_msg = f'The direction of crossing {self.label!r} is {self.direction!r}. Use -1, 0, or 1.'
            raise ValidationError(error_msg)
        if not callable(self.signal):
            error_msg = f'The signal of {self.label!r} is {self.signal!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the switch, an event when the signal crosses the threshold in the direction.

        Args:
            context:
                The namespace of the tumour.
        """
        super()._prepare(context)
        guard = SR(self.signal(context) - context.threshold)
        reset = {getattr(context.target, self.state): SR(self.value)}
        self.laws_: list[BaseLaw] = [EventLaw(guard, reset, self.direction, False, label=self.label)]


class ContinuousAndrogenSuppressionSystem(BaseSystem):
    """Prostate cancer under continuous androgen suppression.

    Androgen-independent cells survive the suppression.

    The suppression lowers the serum androgen from `U0` to `U0 (1 - a)` at the rate `du`. The androgen-dependent cells
    grow in proportion to the androgen and die and turn independent in proportion to the deprivation `1 - U / U0`, so
    they decline once the suppression is deep enough, while the independent cells grow regardless and cause the relapse.
    Cells are counted, androgen is in ng/mL, and time is in days. The book's efficacy lies between 0.6 and 0.9, and only
    the upper end makes the dependent cells decline. The system has the cells `tumour.AD` and `tumour.AI` and the
    androgen `tumour.U`.

    `simulate()` runs to time 1500 in frames 5 apart by default.

    Args:
        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        U:
            The initial serum androgen.

        r1:
            The growth rate of the dependent cells per unit of androgen.

        r2:
            The growth rate of the independent cells.

        b:
            The reciprocal carrying capacity.

        c1:
            The competition of the independent cells on the dependent ones.

        c2:
            The competition of the dependent cells on the independent ones.

        d1:
            The death rate of the dependent cells under androgen deprivation.

        m1:
            The rate at which androgen deprivation turns dependent cells independent.

        U0:
            The normal androgen concentration.

        du:
            The elimination rate of the androgen.

        a:
            The efficacy of the suppression.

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
        - Zazoua and Wang 2019

    Examples:
        >>> from skcomplex.systems.biology.oncology import ContinuousAndrogenSuppressionSystem
        >>> ContinuousAndrogenSuppressionSystem(a=0.6).prepare().system_.get_params()['suppression__a']
        0.6
    """

    _horizon = np.arange(301) * 5.0

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'androgen')

    def __init__(
        self,
        *,
        AD: float = 10.0,
        AI: float = 0.14,
        U: float = 20.0,
        r1: float = 0.025,
        r2: float = 0.006,
        b: float = 9.1e-11,
        c1: float = 0.9,
        c2: float = 0.8,
        d1: float = 0.064,
        m1: float = 5e-05,
        U0: float = 20.0,
        du: float = 0.08,
        a: float = 0.9,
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
        self.AD = AD
        self.AI = AI
        self.U = U
        self.r1 = r1
        self.r2 = r2
        self.b = b
        self.c1 = c1
        self.c2 = c2
        self.d1 = d1
        self.m1 = m1
        self.U0 = U0
        self.du = du
        self.a = a

    def _build_system(self) -> System:
        """Return the system of prostate cancer under continuous androgen suppression."""
        tumour = AndrogenSuppressionElement(
            'tumour',
            AD=self.AD,
            AI=self.AI,
            U=self.U,
        )
        interactions = [
            Interaction(
                'dependent_growth',
                roles={'target': 'tumour'},
                params={'r1': self.r1, 'b': self.b, 'c1': self.c1},
                laws=lambda s: [
                    RateLaw(
                        s.target.AD,
                        s.r1 * s.target.U * (1 - s.b * (s.target.AD + s.c1 * s.target.AI)) * s.target.AD,
                    ),
                ],
            ),
            ReactionInteraction(
                'deprivation_death',
                target='tumour',
                reactants={'AD': 1},
                params={'d1': self.d1},
                propensity=lambda s: s.d1 * (1 - s.target.U / s.androgen_production.U0) * s.target.AD,
            ),
            ReactionInteraction(
                'mutation',
                target='tumour',
                reactants={'AD': 1},
                products={'AI': 1},
                params={'m1': self.m1},
                propensity=lambda s: s.m1 * (1 - s.target.U / s.androgen_production.U0) * s.target.AD,
            ),
            Interaction(
                'independent_growth',
                roles={'target': 'tumour'},
                params={'r2': self.r2, 'c2': self.c2},
                laws=lambda s: [
                    RateLaw(
                        s.target.AI,
                        s.r2 * (1 - s.dependent_growth.b * (s.target.AI + s.c2 * s.target.AD)) * s.target.AI,
                    ),
                ],
            ),
            Interaction(
                'androgen_production',
                roles={'target': 'tumour'},
                params={'du': self.du, 'U0': self.U0},
                laws=lambda s: [RateLaw(s.target.U, -s.du * (s.target.U - s.U0))],
            ),
            Interaction(
                'suppression',
                roles={'target': 'tumour'},
                params={'a': self.a},
                laws=lambda s: [RateLaw(s.target.U, -s.androgen_production.U0 * s.androgen_production.du * s.a)],
            ),
        ]
        return System(self.label, elements=[tumour], interactions=interactions)


class IdetaIntermittentAndrogenSystem(BaseSystem):
    """The Ideta system of intermittent androgen suppression.

    PSA thresholds switch the suppression on and off.

    The therapy starts when the serum PSA, the number of cancer cells, rises through `h1` and stops when it falls
    through `h0`. The androgen follows with the delay `1 / du`, so the dependent cells shrink during therapy and regrow
    after it, and the PSA cycles between the thresholds while the independent cells stay few. Cells are counted, the PSA
    is in ng/mL, the androgen in nmol/L, starting at its normal level `U0` within the book's 8 to 35, and time is in
    days. The system has the cells `tumour.AD` and `tumour.AI`, the androgen `tumour.U`, the therapy `tumour.u`, and the
    switches as `on` and `off` events.

    `simulate()` runs to time 600 in frames 2 apart by default.

    Args:
        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        r1:
            The growth rate of the dependent cells.

        r2:
            The growth rate of the independent cells.

        d1:
            The death rate of the dependent cells.

        d2:
            The death rate of the independent cells.

        m1:
            The maximum rate at which dependent cells turn independent.

        k1:
            The growth of the dependent cells without androgen, relative to `r1`.

        k2:
            The androgen at which the growth of the dependent cells is half way.

        k3:
            The death of the dependent cells without androgen, relative to `d1`.

        k4:
            The androgen at which the death of the dependent cells is half way.

        U0:
            The normal androgen concentration.

        du:
            The elimination rate of the androgen.

        h0:
            The PSA below which the therapy stops.

        h1:
            The PSA above which the therapy starts.

        x1:
            The PSA per dependent cell.

        x2:
            The PSA per independent cell.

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
        - Ideta et al. 2008

    Examples:
        >>> from skcomplex.systems.biology.oncology import IdetaIntermittentAndrogenSystem
        >>> IdetaIntermittentAndrogenSystem(h1=20.0).prepare().system_.interactions[-2].threshold
        20.0
    """

    _horizon = np.arange(301) * 2.0

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'events', 'intermittent')

    @staticmethod
    def _get_switches(
        signal: Callable[[SimpleNamespace], object],
        h0: float,
        h1: float,
        weights: Mapping[str, float],
    ) -> list[BaseInteraction]:
        """Return the relay with hysteresis of a signal that starts and stops the therapy.

        The relay starts the therapy above `h1` and stops it below `h0`, and both switches hold the PSA weights the
        signal reads.
        """
        return [
            TherapySwitchInteraction(
                label,
                target='tumour',
                signal=signal,
                threshold=threshold,
                value=value,
                direction=direction,
                params=dict(weights),
            )
            for label, threshold, value, direction in (('on', h1, 1.0, 1), ('off', h0, 0.0, -1))
        ]

    def __init__(
        self,
        *,
        AD: float = 5.0,
        AI: float = 0.0,
        r1: float = 0.0204,
        r2: float = 0.0242,
        d1: float = 0.0076,
        d2: float = 0.0168,
        m1: float = 5e-05,
        k1: float = 0.0,
        k2: float = 2.0,
        k3: float = 8.0,
        k4: float = 0.5,
        U0: float = 30.0,
        du: float = 0.08,
        h0: float = 10.0,
        h1: float = 15.0,
        x1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        x2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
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
        self.AD = AD
        self.AI = AI
        self.r1 = r1
        self.r2 = r2
        self.d1 = d1
        self.d2 = d2
        self.m1 = m1
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.k4 = k4
        self.U0 = U0
        self.du = du
        self.h0 = h0
        self.h1 = h1
        self.x1 = x1
        self.x2 = x2

    def _build_system(self) -> System:
        """Return the system of the Ideta system of intermittent androgen suppression."""
        tumour = IntermittentSuppressionElement(
            'tumour',
            AD=self.AD,
            AI=self.AI,
            U=self.U0,
        )
        switches = IdetaIntermittentAndrogenSystem._get_switches(
            lambda s: s.x1 * s.target.AD + s.x2 * s.target.AI,
            self.h0,
            self.h1,
            {'x1': self.x1, 'x2': self.x2},
        )
        interactions = [
            Interaction(
                'dependent_growth',
                roles={'target': 'tumour'},
                params={'r1': self.r1, 'k1': self.k1, 'k2': self.k2},
                laws=lambda s: [
                    RateLaw(
                        s.target.AD,
                        s.r1 * (s.k1 + (1 - s.k1) * s.target.U / (s.target.U + s.k2)) * s.target.AD,
                    ),
                ],
            ),
            ReactionInteraction(
                'dependent_death',
                target='tumour',
                reactants={'AD': 1},
                params={'d1': self.d1, 'k3': self.k3, 'k4': self.k4},
                propensity=lambda s: s.d1 * (s.k3 + (1 - s.k3) * s.target.U / (s.target.U + s.k4)) * s.target.AD,
            ),
            ReactionInteraction(
                'mutation',
                target='tumour',
                reactants={'AD': 1},
                products={'AI': 1},
                params={'m1': self.m1},
                propensity=lambda s: s.m1 * (1 - s.target.U / s.androgen_production.U0) * s.target.AD,
            ),
            Interaction(
                'independent_growth',
                roles={'target': 'tumour'},
                params={'r2': self.r2},
                laws=lambda s: [
                    RateLaw(s.target.AI, s.r2 * (1 - s.target.U / s.androgen_production.U0) * s.target.AI),
                ],
            ),
            ReactionInteraction(
                'independent_death',
                target='tumour',
                reactants={'AI': 1},
                k=self.d2,
            ),
            Interaction(
                'androgen_production',
                roles={'target': 'tumour'},
                params={'du': self.du, 'U0': self.U0},
                laws=lambda s: [RateLaw(s.target.U, -s.du * (s.target.U - s.U0))],
            ),
            Interaction(
                'suppression',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    RateLaw(s.target.U, -s.androgen_production.U0 * s.androgen_production.du * s.target.u),
                ],
            ),
            *switches,
        ]
        return System(self.label, elements=[tumour], interactions=interactions)


class ProstateCellQuotaSystem(BaseSystem):
    """The Portz cell-quota system of prostate cancer.

    The cells grow on their internal androgen.

    The androgen-dependent and independent cells grow at the Droop rate `rm (1 - q_i / Q_i)` of their cell quotas, which
    take up serum androgen, and the PSA they release follows the quotas. A deprived dependent cell turns independent
    faster, and an independent cell full of androgen turns back. The serum androgen follows the exponential relaxation
    of the book's equation 7.18 between the normal level `U0` and `Umin`, with therapy during the first `width` days of
    every `period`. The book gives neither the steepness `n` of the mutation rates nor `theta` of the PSA production,
    nor the serum levels, their relaxation rate, and the schedule, so these defaults are chosen, and the other defaults
    lie within the book's ranges. Cells are in billions, quotas in nM, PSA in ng/mL, and time in days. The PSA starts
    near its value for the initial quotas. The system has the cells `tumour.AD` and `tumour.AI`, the quotas `tumour.Q1`
    and `tumour.Q2`, the PSA `tumour.P`, and the androgen `tumour.U`.

    `simulate()` runs to time 1500 in frames 5 apart by default.

    Args:
        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        rm:
            The maximum proliferation rate.

        q1:
            The minimum quota of the dependent cells.

        q2:
            The minimum quota of the independent cells.

        d1:
            The death rate of the dependent cells.

        d2:
            The death rate of the independent cells.

        r0:
            The baseline PSA production per cell.

        r1:
            The androgen-driven PSA production per dependent cell.

        r2:
            The androgen-driven PSA production per independent cell.

        n:
            The steepness of the mutation rates.

        theta:
            The steepness of the PSA production.

        U0:
            The normal serum androgen.

        Umin:
            The serum androgen under therapy.

        du1:
            The rate at which the serum androgen relaxes.

        period:
            The time between the starts of therapy periods.

        width:
            The duration of a therapy period.

        d3:
            The degradation rate of the quota.

        qm:
            The maximum quota.

        vm:
            The maximum uptake rate of androgen.

        v50:
            The serum androgen at which the uptake is half way.

        mx1:
            The maximum mutation rate from dependent to independent.

        mx2:
            The maximum mutation rate from independent to dependent.

        m501:
            The quota at which the mutation to independence is half way.

        m502:
            The quota at which the mutation back to dependence is half way.

        rho1:
            The quota at which the PSA production of the dependent cells is half way.

        rho2:
            The quota at which the PSA production of the independent cells is half way.

        du:
            The clearance rate of the PSA.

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
        - Portz, Kuang, and Nagy 2012

    Examples:
        >>> from skcomplex.systems.biology.oncology import ProstateCellQuotaSystem
        >>> ProstateCellQuotaSystem(q1=0.45).prepare().system_.get_params()['dependent_growth__q1']
        0.45
    """

    _horizon = np.arange(301) * 5.0

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'cell quota', 'intermittent')

    def __init__(
        self,
        *,
        AD: float = 15.0,
        AI: float = 0.0,
        rm: float = 0.025,
        q1: float = 0.3,
        q2: float = 0.15,
        d1: float = 0.015,
        d2: float = 0.015,
        r0: float = 0.01,
        r1: float = 0.15,
        r2: float = 0.15,
        n: float = 3.0,
        theta: float = 3.0,
        U0: float = 15.0,
        Umin: float = 0.5,
        du1: float = 0.08,
        period: float = 500.0,
        width: float = 250.0,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.09,
        qm: Annotated[float, RealSet.open(0, oo)] = 5.0,
        vm: Annotated[float, RealSet.closed_open(0, oo)] = 0.275,
        v50: Annotated[float, RealSet.open(0, oo)] = 4.0,
        mx1: Annotated[float, RealSet.closed_open(0, oo)] = 0.00015,
        mx2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        m501: Annotated[float, RealSet.open(0, oo)] = 0.08,
        m502: Annotated[float, RealSet.open(0, oo)] = 1.7,
        rho1: Annotated[float, RealSet.open(0, oo)] = 1.3,
        rho2: Annotated[float, RealSet.open(0, oo)] = 1.1,
        du: Annotated[float, RealSet.closed_open(0, oo)] = 0.08,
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
        self.AD = AD
        self.AI = AI
        self.rm = rm
        self.q1 = q1
        self.q2 = q2
        self.d1 = d1
        self.d2 = d2
        self.r0 = r0
        self.r1 = r1
        self.r2 = r2
        self.n = n
        self.theta = theta
        self.U0 = U0
        self.Umin = Umin
        self.du1 = du1
        self.period = period
        self.width = width
        self.d3 = d3
        self.qm = qm
        self.vm = vm
        self.v50 = v50
        self.mx1 = mx1
        self.mx2 = mx2
        self.m501 = m501
        self.m502 = m502
        self.rho1 = rho1
        self.rho2 = rho2
        self.du = du

    @staticmethod
    def _get_quota_uptake(rates: SimpleNamespace, U: Expression, Q: Expression, q: Expression) -> Expression:
        """Return the uptake of androgen into a quota.

        The uptake slows as the quota fills, at the rates `vm`, `qm`, and `v50` that `rates` holds.
        """
        uptake: Expression = rates.vm * (rates.qm - Q) / (rates.qm - q) * U / (U + rates.v50)
        return uptake

    def _build_system(self) -> System:
        """Return the system of the Portz cell-quota system of prostate cancer.

        The dependent growth holds `rm` and `q1`, the independent growth `q2`, the change to independent cells the
        exponent `n`, and the dependent uptake the uptake rates, which the other interactions read as
        `s.<label>.<name>`.
        """
        tumour = CellQuotaProstateElement(
            'tumour',
            AD=self.AD,
            AI=self.AI,
            U=self.U0,
        )
        interactions = [
            Interaction(
                'dependent_growth',
                roles={'target': 'tumour'},
                params={'rm': self.rm, 'q1': self.q1},
                laws=lambda s: [RateLaw(s.target.AD, s.rm * (1 - s.q1 / s.target.Q1) * s.target.AD)],
            ),
            ReactionInteraction(
                'dependent_death',
                target='tumour',
                reactants={'AD': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'to_independent',
                target='tumour',
                reactants={'AD': 1},
                products={'AI': 1},
                params={'mx1': self.mx1, 'm501': self.m501, 'n': self.n},
                propensity=lambda s: s.mx1 * (1 - hill(s.target.Q1, s.m501, s.n)) * s.target.AD,
            ),
            ReactionInteraction(
                'to_dependent',
                target='tumour',
                reactants={'AI': 1},
                products={'AD': 1},
                params={'mx2': self.mx2, 'm502': self.m502},
                propensity=lambda s: s.mx2 * hill(s.target.Q2, s.m502, s.to_independent.n) * s.target.AI,
            ),
            Interaction(
                'independent_growth',
                roles={'target': 'tumour'},
                params={'q2': self.q2},
                laws=lambda s: [RateLaw(s.target.AI, s.dependent_growth.rm * (1 - s.q2 / s.target.Q2) * s.target.AI)],
            ),
            ReactionInteraction(
                'independent_death',
                target='tumour',
                reactants={'AI': 1},
                k=self.d2,
            ),
            Interaction(
                'dependent_uptake',
                roles={'target': 'tumour'},
                params={'vm': self.vm, 'qm': self.qm, 'v50': self.v50},
                laws=lambda s: [
                    RateLaw(s.target.Q1, self._get_quota_uptake(s, s.target.U, s.target.Q1, s.dependent_growth.q1)),
                ],
            ),
            Interaction(
                'dependent_use',
                roles={'target': 'tumour'},
                laws=lambda s: [RateLaw(s.target.Q1, -s.dependent_growth.rm * (s.target.Q1 - s.dependent_growth.q1))],
            ),
            Interaction(
                'degradation',
                roles={'target': 'tumour'},
                params={'d3': self.d3},
                laws=lambda s: [RateLaw(s.target.Q1, -s.d3 * s.target.Q1), RateLaw(s.target.Q2, -s.d3 * s.target.Q2)],
            ),
            Interaction(
                'independent_uptake',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    RateLaw(
                        s.target.Q2,
                        self._get_quota_uptake(s.dependent_uptake, s.target.U, s.target.Q2, s.independent_growth.q2),
                    ),
                ],
            ),
            Interaction(
                'independent_use',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    RateLaw(s.target.Q2, -s.dependent_growth.rm * (s.target.Q2 - s.independent_growth.q2)),
                ],
            ),
            Interaction(
                'psa_leak',
                roles={'target': 'tumour'},
                params={'r0': self.r0},
                laws=lambda s: [RateLaw(s.target.P, s.r0 * (s.target.AD + s.target.AI))],
            ),
            Interaction(
                'psa_production',
                roles={'target': 'tumour'},
                params={'r1': self.r1, 'rho1': self.rho1, 'theta': self.theta, 'r2': self.r2, 'rho2': self.rho2},
                laws=lambda s: [
                    RateLaw(
                        s.target.P,
                        s.r1 * s.target.AD * hill(s.target.Q1, s.rho1, s.theta)
                        + s.r2 * s.target.AI * hill(s.target.Q2, s.rho2, s.theta),
                    ),
                ],
            ),
            ReactionInteraction(
                'psa_clearance',
                target='tumour',
                reactants={'P': 1},
                k=self.du,
            ),
            Interaction(
                'androgen',
                roles={'target': 'tumour'},
                params={'Umin': self.Umin, 'period': self.period, 'width': self.width, 'du1': self.du1, 'U0': self.U0},
                laws=lambda s: [
                    RateLaw(
                        s.target.U,
                        s.du1 * (s.U0 - (s.U0 - s.Umin) * pulse_train(s.t, s.period, s.width) - s.target.U),
                    ),
                ],
            ),
        ]
        return System(self.label, elements=[tumour], interactions=interactions)


class ProstateAndrogenReceptorSystem(BaseSystem):
    """The Jain system of prostate epithelium and cancer, with PSA.

    The cells are driven by activated androgen receptors.

    The growth and death rates of the normal, androgen-dependent, and androgen-independent cells follow the receptors
    activated by testosterone, `UT`, and dihydrotestosterone, `UD`, which are parameters, so androgen ablation is a
    lower activation. The normal cells fill a capacity that grows with the age-dependent prostate volume, and the PSA
    the cells produce in the tissue leaks into the serum through the normal epithelium and, faster, through the tumour.
    Cells are in billions, receptors in nM, PSA in ng/mL, and time in hours, the age in years. The book leaves several
    values open, filled as follows. The half saturations `psi2`, `phi2`, and `psi4` of the cancer cells are those of the
    normal cells. The death rate is `psi3_i / (psi4 + UD + UT)`. One activation `UT`, `UD` holds for all cell types, and
    so does `sigma`. The independent cells gain the part `m1` of the divisions of the dependent cells. The negligible
    interaction `c1` is 0. The capacity of the normal cells is the prostate volume over the volume of a billion cells,
    and the PSA leak rate per million cells becomes `0.3125` per billion. The system has the cells `prostate.N`,
    `prostate.AD`, and `prostate.AI`, and the PSA `prostate.UIP` in the tissue and `prostate.UP` in the serum.

    `simulate()` runs to time 26280 in frames 168 apart by default.

    Args:
        N:
            The initial normal epithelial cells.

        AD:
            The initial androgen-dependent cells.

        AI:
            The initial androgen-independent cells.

        UT:
            The concentration of receptors activated by testosterone.

        UD:
            The concentration of receptors activated by dihydrotestosterone.

        m1:
            The fraction of the divisions of dependent cells that yields independent cells.

        age:
            The age of the patient at the start.

        b2:
            The carrying capacity of the dependent cells.

        b3:
            The carrying capacity of the independent cells.

        c1:
            The interaction between normal and cancer cells.

        psi1_n:
            The maximum growth of the normal cells driven by DHT.

        psi1_d:
            The maximum growth of the dependent cells driven by DHT.

        psi1_i:
            The maximum growth of the independent cells driven by DHT.

        phi1_n:
            The maximum growth of the normal cells driven by testosterone.

        phi1_d:
            The maximum growth of the dependent cells driven by testosterone.

        phi1_i:
            The maximum growth of the independent cells driven by testosterone.

        psi2:
            The DHT-activated receptors at which the growth is half way.

        phi2:
            The testosterone-activated receptors at which the growth is half way.

        psi3_n:
            The death of the normal cells.

        psi3_d:
            The death of the dependent cells.

        psi3_i:
            The death of the independent cells.

        psi4:
            The activated receptors at which the death is halved.

        Vc:
            The volume of a billion cells.

        v1:
            The prostate volume that ageing adds.

        v2:
            The age at which half of that volume is added.

        v3:
            The prostate volume of a young man.

        phi:
            The steepness of the growth of the prostate with age.

        du1:
            The rate at which tissue PSA leaks through normal epithelium.

        du2:
            The decay rate of tissue PSA.

        du3:
            The clearance rate of serum PSA.

        gamma_p:
            The rate at which tissue PSA leaks through cancer cells.

        KP:
            The cancer cells at which the leak per cell is half its maximum.

        beta_n:
            The PSA production of the normal cells.

        beta_d:
            The PSA production of the dependent cells.

        beta_i:
            The PSA production of the independent cells.

        sigma:
            The PSA production independent of the receptors.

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
        - Jain et al. 2011

    Examples:
        >>> from skcomplex.systems.biology.oncology import ProstateAndrogenReceptorSystem
        >>> ProstateAndrogenReceptorSystem(UT=5.0).prepare().system_.get_params()['normal_growth__UT']
        5.0
    """

    _horizon = np.append(np.arange(157) * 168.0, 26280.0)

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'androgen receptor', 'PSA')

    def __init__(
        self,
        *,
        N: float = 1.5,
        AD: float = 1.0,
        AI: float = 0.0,
        UT: float = 40.0,
        UD: float = 40.0,
        m1: float = 0.0001,
        age: float = 60.0,
        b2: Annotated[float, RealSet.open(0, oo)] = 22.4,
        b3: Annotated[float, RealSet.open(0, oo)] = 22.4,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        psi1_n: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001202,
        psi1_d: Annotated[float, RealSet.closed_open(0, oo)] = 0.001048,
        psi1_i: Annotated[float, RealSet.closed_open(0, oo)] = 9.8e-05,
        phi1_n: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001281,
        phi1_d: Annotated[float, RealSet.closed_open(0, oo)] = 0.00111,
        phi1_i: Annotated[float, RealSet.closed_open(0, oo)] = 0.000279,
        psi2: Annotated[float, RealSet.open(0, oo)] = 12.355,
        phi2: Annotated[float, RealSet.open(0, oo)] = 49.587,
        psi3_n: Annotated[float, RealSet.closed_open(0, oo)] = 0.008,
        psi3_d: Annotated[float, RealSet.closed_open(0, oo)] = 0.15,
        psi3_i: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        psi4: Annotated[float, RealSet.open(0, oo)] = 62.162,
        Vc: Annotated[float, RealSet.open(0, oo)] = 5.56,
        v1: Annotated[float, RealSet.closed_open(0, oo)] = 18.397,
        v2: Annotated[float, RealSet.open(0, oo)] = 63.753,
        v3: Annotated[float, RealSet.open(0, oo)] = 28.4,
        phi: Annotated[float, RealSet.open(0, oo)] = 12.0,
        du1: Annotated[float, RealSet.closed_open(0, oo)] = 0.001515,
        du2: Annotated[float, RealSet.closed_open(0, oo)] = 0.05635,
        du3: Annotated[float, RealSet.closed_open(0, oo)] = 5.776,
        gamma_p: Annotated[float, RealSet.closed_open(0, oo)] = 0.3125,
        KP: Annotated[float, RealSet.open(0, oo)] = 800.0,
        beta_n: Annotated[float, RealSet.closed_open(0, oo)] = 0.0022622,
        beta_d: Annotated[float, RealSet.closed_open(0, oo)] = 0.002,
        beta_i: Annotated[float, RealSet.closed_open(0, oo)] = 0.003,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = PROSTATE_ANDROGEN_RECEPTOR_SOLVER,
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
        self.N = N
        self.AD = AD
        self.AI = AI
        self.UT = UT
        self.UD = UD
        self.m1 = m1
        self.age = age
        self.b2 = b2
        self.b3 = b3
        self.c1 = c1
        self.psi1_n = psi1_n
        self.psi1_d = psi1_d
        self.psi1_i = psi1_i
        self.phi1_n = phi1_n
        self.phi1_d = phi1_d
        self.phi1_i = phi1_i
        self.psi2 = psi2
        self.phi2 = phi2
        self.psi3_n = psi3_n
        self.psi3_d = psi3_d
        self.psi3_i = psi3_i
        self.psi4 = psi4
        self.Vc = Vc
        self.v1 = v1
        self.v2 = v2
        self.v3 = v3
        self.phi = phi
        self.du1 = du1
        self.du2 = du2
        self.du3 = du3
        self.gamma_p = gamma_p
        self.KP = KP
        self.beta_n = beta_n
        self.beta_d = beta_d
        self.beta_i = beta_i
        self.sigma = sigma

    @staticmethod
    def _get_prostate_volume(volume: SimpleNamespace, t: Expression) -> Expression:
        """Return the prostate volume in cm³ at the age of the patient.

        The volume is `v1 a^phi / (v2^phi + a^phi) + v3`, with the parameters that the normal growth holds.
        """
        age = volume.age + t / 8760
        size: Expression = volume.v1 * age**volume.phi / (volume.v2**volume.phi + age**volume.phi) + volume.v3
        return size

    @staticmethod
    def _get_receptor_growth(receptors: SimpleNamespace, psi1: Expression, phi1: Expression) -> Expression:
        """Return the growth rate that the activated receptors drive.

        The receptors are activated by DHT and testosterone, whose parameters `receptors`, the normal growth, holds.
        """
        UD, UT = receptors.UD, receptors.UT
        growth: Expression = psi1 * UD**2 / (receptors.psi2**2 + UD**2) + phi1 * UT**2 / (receptors.phi2**2 + UT**2)
        return growth

    @staticmethod
    def _get_receptor_death(receptors: SimpleNamespace, psi4: Expression, psi3: Expression) -> Expression:
        """Return the death rate that the activated receptors lower."""
        death: Expression = psi3 / (psi4 + receptors.UD + receptors.UT)
        return death

    def _get_dependent_division(
        self,
        receptors: SimpleNamespace,
        division: SimpleNamespace,
        cells: SimpleNamespace,
    ) -> Expression:
        """Return the division of androgen-dependent cells.

        The normal and the cancer cells crowd the division, whose parameters `division` holds.
        """
        crowding = (receptors.c1 * cells.N + cells.AD + cells.AI) / division.b2
        growth = self._get_receptor_growth(receptors, division.psi1_d, division.phi1_d)
        rate: Expression = growth * cells.AD * (1 - crowding)
        return rate

    def _build_system(self) -> System:
        """Return the Jain system of prostate epithelium and cancer, with PSA.

        The normal growth holds the activations, the half saturations of the growth, the crowding `c1`, and the prostate
        volume, the normal death holds `psi4`, and the dependent division its own rates, which the other interactions
        read as `s.<label>.<name>`.
        """
        prostate = AndrogenReceptorProstateElement(
            'prostate',
            N=self.N,
            AD=self.AD,
            AI=self.AI,
        )
        interactions = [
            Interaction(
                'normal_growth',
                roles={'target': 'prostate'},
                params={
                    'UD': self.UD,
                    'UT': self.UT,
                    'psi2': self.psi2,
                    'phi2': self.phi2,
                    'age': self.age,
                    'v1': self.v1,
                    'phi': self.phi,
                    'v2': self.v2,
                    'v3': self.v3,
                    'psi1_n': self.psi1_n,
                    'phi1_n': self.phi1_n,
                    'c1': self.c1,
                    'Vc': self.Vc,
                },
                laws=lambda s: [
                    RateLaw(
                        s.target.N,
                        self._get_receptor_growth(s, s.psi1_n, s.phi1_n)
                        * s.target.N
                        * (
                            1
                            - (s.target.N + s.c1 * (s.target.AD + s.target.AI))
                            / (self._get_prostate_volume(s, s.t) / s.Vc)
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_death',
                target='prostate',
                reactants={'N': 1},
                params={'psi4': self.psi4, 'psi3_n': self.psi3_n},
                propensity=lambda s: self._get_receptor_death(s.normal_growth, s.psi4, s.psi3_n) * s.target.N,
            ),
            Interaction(
                'dependent_division',
                roles={'target': 'prostate'},
                params={'b2': self.b2, 'psi1_d': self.psi1_d, 'phi1_d': self.phi1_d},
                laws=lambda s: [RateLaw(s.target.AD, self._get_dependent_division(s.normal_growth, s, s.target))],
            ),
            ReactionInteraction(
                'mutation',
                target='prostate',
                reactants={'AD': 1},
                products={'AI': 1},
                params={'m1': self.m1},
                propensity=lambda s: s.m1
                * self._get_dependent_division(s.normal_growth, s.dependent_division, s.target),
            ),
            ReactionInteraction(
                'dependent_death',
                target='prostate',
                reactants={'AD': 1},
                params={'psi3_d': self.psi3_d},
                propensity=lambda s: self._get_receptor_death(s.normal_growth, s.normal_death.psi4, s.psi3_d)
                * s.target.AD,
            ),
            Interaction(
                'independent_growth',
                roles={'target': 'prostate'},
                params={'psi1_i': self.psi1_i, 'phi1_i': self.phi1_i, 'b3': self.b3},
                laws=lambda s: [
                    RateLaw(
                        s.target.AI,
                        self._get_receptor_growth(s.normal_growth, s.psi1_i, s.phi1_i)
                        * s.target.AI
                        * (1 - (s.normal_growth.c1 * s.target.N + s.target.AD + s.target.AI) / s.b3),
                    ),
                ],
            ),
            ReactionInteraction(
                'independent_death',
                target='prostate',
                reactants={'AI': 1},
                params={'psi3_i': self.psi3_i},
                propensity=lambda s: self._get_receptor_death(s.normal_growth, s.normal_death.psi4, s.psi3_i)
                * s.target.AI,
            ),
            Interaction(
                'psa_production',
                roles={'target': 'prostate'},
                params={
                    'sigma': self.sigma,
                    'beta_n': self.beta_n,
                    'beta_d': self.beta_d,
                    'beta_i': self.beta_i,
                },
                laws=lambda s: [
                    RateLaw(
                        s.target.UIP,
                        (s.normal_growth.UT + s.normal_growth.UD + s.sigma)
                        * (s.beta_n * s.target.N + s.beta_d * s.target.AD + s.beta_i * s.target.AI),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_leak',
                target='prostate',
                reactants={'UIP': 1},
                products={'UP': 1},
                params={'du1': self.du1},
                propensity=lambda s: s.du1
                * s.target.UIP
                * s.target.N
                / (self._get_prostate_volume(s.normal_growth, s.t) / s.normal_growth.Vc),
            ),
            ReactionInteraction(
                'cancer_leak',
                target='prostate',
                reactants={'UIP': 1},
                products={'UP': 1},
                params={'gamma_p': self.gamma_p, 'KP': self.KP},
                propensity=lambda s: s.gamma_p
                * s.target.UIP
                * (s.target.AD + s.target.AI) ** 2
                / (s.KP + s.target.AD + s.target.AI),
            ),
            ReactionInteraction(
                'intracellular_clearance',
                target='prostate',
                reactants={'UIP': 1},
                k=self.du2,
            ),
            ReactionInteraction(
                'serum_clearance',
                target='prostate',
                reactants={'UP': 1},
                k=self.du3,
            ),
        ]
        return System(
            self.label,
            elements=[prostate],
            interactions=interactions,
        )


class PiecewiseLinearIASSystem(BaseSystem):
    """The Hirata piecewise-linear system of intermittent androgen suppression.

    The system holds for one of three patient types.

    The androgen-dependent, adapted, and mutated cells grow and change into each other linearly, with one set of rates
    during therapy and one off therapy, and the therapy switches on when the PSA, the sum of the cells, rises through
    `h1` and off when it falls through `h0`. The rates are the book's daily factors, `w = omega - 1` on the diagonal and
    `w = omega` off it. Patient 1 does not relapse, patient 2 relapses late, and patient 3 relapses, once the mutated
    cells outgrow the therapy. The book only states that therapy starts above 10 ng/mL, so the therapy stops below 4
    ng/mL and is on at the start when the PSA exceeds `h1`. The cells are in units of the PSA, ng/mL, and time is in
    days. The system has the cells `tumour.AD`, `tumour.AIR`, and `tumour.AII`, the therapy `tumour.u`, and the switches
    as `on` and `off` events.

    `simulate()` runs to time 1500 in frames 5 apart by default.

    Args:
        patient:
            The patient type, 1, 2, or 3, which sets the rates and the initial cells.

        h0:
            The PSA below which the therapy stops.

        h1:
            The PSA above which the therapy starts.

        x1:
            The PSA per dependent cell.

        x2:
            The PSA per adapted cell.

        x3:
            The PSA per mutated cell.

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

    Raises:
        ValidationError:
            The patient type is not 1, 2, or 3.

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Hirata, Bruchovsky, and Aihara 2010

    Examples:
        >>> from skcomplex.systems.biology.oncology import PiecewiseLinearIASSystem
        >>> PiecewiseLinearIASSystem(patient=3).prepare().system_.elements[0].AD
        11.02
    """

    _horizon = np.arange(301) * 5.0

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'piecewise linear', 'events', 'intermittent')

    def __init__(
        self,
        *,
        patient: int = 1,
        h0: float = 4.0,
        h1: float = 10.0,
        x1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        x2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        x3: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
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
        self.patient = patient
        self.h0 = h0
        self.h1 = h1
        self.x1 = x1
        self.x2 = x2
        self.x3 = x3

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.patient not in PATIENT_FACTORS:
            error_msg = (
                f'PiecewiseLinearIASSystem {self.label!r}: the patient type must be 1, 2, or 3, got {self.patient!r}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the Hirata piecewise-linear system of intermittent androgen suppression."""
        factors = PATIENT_FACTORS[self.patient]
        on11, on21, on22, on31, on32, on33 = factors['on']
        off11, off12, off22, off33 = factors['off']
        AD, AIR, AII = factors['cells']
        tumour = PiecewiseLinearProstateElement(
            'tumour',
            AD=AD,
            AIR=AIR,
            AII=AII,
            u=float(self.h1 < AD + AIR + AII),
        )
        switches = IdetaIntermittentAndrogenSystem._get_switches(
            lambda s: s.x1 * s.target.AD + s.x2 * s.target.AIR + s.x3 * s.target.AII,
            self.h0,
            self.h1,
            {'x1': self.x1, 'x2': self.x2, 'x3': self.x3},
        )
        dynamics = PiecewiseLinearAndrogenInteraction(
            'dynamics',
            target='tumour',
            w11_on=on11 - 1,
            w21_on=on21,
            w22_on=on22 - 1,
            w31_on=on31,
            w32_on=on32,
            w33_on=on33 - 1,
            w11_off=off11 - 1,
            w12_off=off12,
            w22_off=off22 - 1,
            w33_off=off33 - 1,
        )
        return System(self.label, elements=[tumour], interactions=[dynamics, *switches])


class TamoxifenCellCycleSystem(BaseSystem):
    """A breast tumour in Gompertzian cell-cycle phases under daily tamoxifen.

    The active metabolite of tamoxifen also acts on the tumour.

    The cells pass from the growth phase through synthesis to mitosis and divide back into the growth phase, at rates
    that slow as the tumour approaches `Asat`. Tamoxifen is absorbed from the gut into the plasma, where it is
    metabolized into 4-hydroxytamoxifen, and both kill cells in the growth phase, the metabolite 25 times more. They
    also kill circulating lymphocytes, which stay at `s / d1` without the drug. The book gives no infusion rate, so the
    default `u` is 300 μg a day, given continuously. Volumes are in mm³, drug masses in μg, concentrations in μg/mL,
    lymphocytes in millions, and time in hours. The system has the phases `tumour.Ag`, `tumour.As`, and `tumour.Am`, the
    drug masses `tumour.X0` to `tumour.X3`, and the lymphocytes `tumour.E`.

    `simulate()` runs to time 2400 in frames 8 apart by default.

    Args:
        Ag:
            The initial volume of cells in the growth phase.

        As:
            The initial volume of cells in the synthesis phase.

        Am:
            The initial volume of cells in mitosis.

        u:
            The infusion rate of tamoxifen.

        a1:
            The kill rate of the tumour per unit of drug.

        a2:
            The kill rate of the lymphocytes per unit of drug.

        mg:
            The transit rate out of the growth phase.

        ms:
            The transit rate out of the synthesis phase.

        mm:
            The transit rate out of mitosis.

        Asat:
            The volume at which growth saturates.

        delta1:
            The tumour kill of the metabolite relative to tamoxifen.

        delta2:
            The lymphocyte kill of the metabolite relative to tamoxifen.

        k01:
            The transfer rate from the gut.

        k12:
            The transfer rate to the plasma.

        k23:
            The rate at which the plasma metabolizes tamoxifen.

        du1:
            The elimination rate of tamoxifen.

        du2:
            The elimination rate of the metabolite.

        V:
            The volume of distribution.

        s:
            The influx of lymphocytes, in millions per unit of time.

        d1:
            The death rate of lymphocytes.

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
        - Chen, Kirkby, and Jena 2012

    Examples:
        >>> from skcomplex.systems.biology.oncology import TamoxifenCellCycleSystem
        >>> TamoxifenCellCycleSystem(u=0.0).prepare().system_.get_params()['dosing__dose']
        0.0
    """

    _horizon = np.arange(301) * 8.0

    _topics = ('hormone therapy', 'ode', 'breast cancer', 'cell cycle', 'pharmacokinetics')

    def __init__(
        self,
        *,
        Ag: float = 900.0,
        As: float = 50.0,
        Am: float = 50.0,
        u: float = 12.5,
        a1: float = 0.0062,
        a2: float = 0.01,
        mg: Annotated[float, RealSet.closed_open(0, oo)] = 0.0013,
        ms: Annotated[float, RealSet.closed_open(0, oo)] = 0.039,
        mm: Annotated[float, RealSet.closed_open(0, oo)] = 0.0169,
        Asat: Annotated[float, RealSet.open(0, oo)] = 10000.0,
        delta1: Annotated[float, RealSet.closed_open(0, oo)] = 25.0,
        delta2: Annotated[float, RealSet.closed_open(0, oo)] = 25.0,
        k01: Annotated[float, RealSet.closed_open(0, oo)] = 0.048,
        k12: Annotated[float, RealSet.closed_open(0, oo)] = 0.993,
        k23: Annotated[float, RealSet.closed_open(0, oo)] = 35.932,
        du1: Annotated[float, RealSet.closed_open(0, oo)] = 1.145,
        du2: Annotated[float, RealSet.closed_open(0, oo)] = 39.525,
        V: Annotated[float, RealSet.open(0, oo)] = 8.592,
        s: Annotated[float, RealSet.closed_open(0, oo)] = 0.121,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.012,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TAMOXIFEN_CELL_CYCLE_SOLVER,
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
        self.Ag = Ag
        self.As = As
        self.Am = Am
        self.u = u
        self.a1 = a1
        self.a2 = a2
        self.mg = mg
        self.ms = ms
        self.mm = mm
        self.Asat = Asat
        self.delta1 = delta1
        self.delta2 = delta2
        self.k01 = k01
        self.k12 = k12
        self.k23 = k23
        self.du1 = du1
        self.du2 = du2
        self.V = V
        self.s = s
        self.d1 = d1

    @staticmethod
    def _get_room(cycle: SimpleNamespace, tumour: SimpleNamespace) -> Expression:
        """Return the Gompertz room `log(Asat / (Ag + As + Am))`, with the saturation `Asat` that `cycle` holds.

        The room slows the passage through the cell cycle.
        """
        room: Expression = log(cycle.Asat / (tumour.Ag + tumour.As + tumour.Am))
        return room

    def _build_system(self) -> System:
        """Return a breast tumour in Gompertzian cell-cycle phases under daily tamoxifen.

        The exit from G1 holds the saturation `Asat` and the drug kill the volume `V`, which the mitosis and the kill of
        effectors read as `s.<label>.<name>`.
        """
        tumour = TamoxifenTumourElement('tumour', Ag=self.Ag, As=self.As, Am=self.Am)
        interactions = [
            ReactionInteraction(
                'g1_exit',
                target='tumour',
                reactants={'Ag': 1},
                products={'As': 1},
                params={'Asat': self.Asat, 'mg': self.mg},
                propensity=lambda s: s.mg * s.target.Ag * self._get_room(s, s.target),
            ),
            ReactionInteraction(
                'synthesis',
                target='tumour',
                reactants={'As': 1},
                products={'Am': 1},
                k=self.ms,
            ),
            ReactionInteraction(
                'mitosis',
                target='tumour',
                reactants={'Am': 1},
                products={'Ag': 2},
                params={'mm': self.mm},
                propensity=lambda s: s.mm * s.target.Am * self._get_room(s.g1_exit, s.target),
            ),
            ReactionInteraction(
                'drug_kill',
                target='tumour',
                reactants={'Ag': 1},
                params={'a1': self.a1, 'V': self.V, 'delta1': self.delta1},
                propensity=lambda s: s.a1 * s.target.Ag * (s.target.X2 / s.V + s.delta1 * s.target.X3 / s.V),
            ),
            DosingInteraction('dosing', target='tumour', state='X0', dose=self.u),
            ReactionInteraction(
                'absorption',
                target='tumour',
                reactants={'X0': 1},
                products={'X1': 1},
                k=self.k01,
            ),
            ReactionInteraction(
                'transport',
                target='tumour',
                reactants={'X1': 1},
                products={'X2': 1},
                k=self.k12,
            ),
            ReactionInteraction(
                'metabolism',
                target='tumour',
                reactants={'X2': 1},
                products={'X3': 1},
                k=self.k23,
            ),
            ReactionInteraction(
                'tamoxifen_clearance',
                target='tumour',
                reactants={'X2': 1},
                k=self.du1,
            ),
            ReactionInteraction(
                'metabolite_clearance',
                target='tumour',
                reactants={'X3': 1},
                k=self.du2,
            ),
            Interaction(
                'effector_source',
                roles={'target': 'tumour'},
                params={'s': self.s},
                laws=lambda s: [RateLaw(s.target.E, s.s)],
            ),
            ReactionInteraction(
                'effector_death',
                target='tumour',
                reactants={'E': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'effector_drug_kill',
                target='tumour',
                reactants={'E': 1},
                params={'a2': self.a2, 'delta2': self.delta2},
                propensity=lambda s: s.a2
                * s.target.E
                * (s.target.X2 / s.drug_kill.V + s.delta2 * s.target.X3 / s.drug_kill.V),
            ),
        ]
        return System(
            self.label,
            elements=[tumour],
            interactions=interactions,
        )
