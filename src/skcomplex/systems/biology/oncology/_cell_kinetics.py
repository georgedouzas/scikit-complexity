"""Cell-cycle compartments and red-cell production under chemotherapy."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.reactions import ReactionInteraction


class CellCycleElement(Element):
    """Tumour cells in three phases of the cell cycle.

    The cells are under a killing and a blocking agent.

    The compartments hold the cells in G0 and G1 `A1`, in S `A2`, and in G2 and M `A3`, and follow
    `dA1/dt = -l1 A1 + 2 (1 - u1) l3 A3`, `dA2/dt = l1 A1 - (1 - u2) l2 A2`, and `dA3/dt = (1 - u2) l2 A2 - l3 A3`.
    The killing agent kills the fraction `u1` of the cells that divide, and the blocking agent slows the transit
    through S by the fraction `u2`.

    The element holds the states and has no laws of its own. The interactions of `CellCycleChemotherapySystem` hold the
    parameters.

    Args:
        label:
            The label of the tumour.

        A1:
            The initial cells in G0 and G1.

        A2:
            The initial cells in S.

        A3:
            The initial cells in G2 and M.

    Examples:
        >>> from skcomplex.systems.biology.oncology import CellCycleElement
        >>> CellCycleElement('tumour').A1
        15.0
    """

    def __init__(
        self,
        label: str,
        *,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 3.8,
        A3: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
    ) -> None:
        super().__init__(label)
        self.A1 = A1
        self.A2 = A2
        self.A3 = A3


class DormantCellCycleElement(Element):
    """Tumour cells in a dormant phase and two cycling phases.

    The cells are under a killing and a recruiting agent.

    The compartments hold the dormant cells in G0 `A0`, the cells in G1 and S `A1`, and the cells in G2 and M `A2`.
    A fraction `b0` of the daughters enters G0 and `b1` enters G1, so `dA0/dt = -l0 (1 + v) A0 + 2 b0 (1 - u) l2 A2`,
    `dA1/dt = l0 (1 + v) A0 - l1 A1 + 2 b1 (1 - u) l2 A2`, and `dA2/dt = l1 A1 - l2 A2`. The killing agent kills the
    fraction `u` of the cells that divide, and the recruiting agent speeds the exit from G0 by the factor `1 + v`.

    The element holds the states and has no laws of its own. The interactions of `CellCycleChemotherapySystem` hold the
    parameters.

    Args:
        label:
            The label of the tumour.

        A0:
            The initial dormant cells.

        A1:
            The initial cells in G1 and S.

        A2:
            The initial cells in G2 and M.

    Examples:
        >>> from skcomplex.systems.biology.oncology import DormantCellCycleElement
        >>> DormantCellCycleElement('tumour').A0
        6.5
    """

    def __init__(
        self,
        label: str,
        *,
        A0: Annotated[float, RealSet.closed_open(0, oo)] = 6.5,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.A0 = A0
        self.A1 = A1
        self.A2 = A2


class ErythropoiesisElement(Element):
    """Quiescent, proliferating, and mature red cells and their mean volume.

    The cells are under a constant 6-mercaptopurine level.

    The drug sets the death rate of proliferating cells `a1 = a0 U` and the cell-cycle time
    `tau = (g1 U + MCV0) tau_h / MCV_h`. Quiescent cells enter the cycle at the rate
    `m(Q) = m0 Q50^n / (Q50^n + Q^n)`, of which the fraction `exp(-a1 tau)` survives to give two daughters, and leave
    to mature at the rate `r1`, so `dQ/dt = -r1 Q + (2 exp(-a1 tau) - 1) m(Q) Q`. The proliferating cells follow
    `dP/dt = -a1 P + (1 - exp(-a1 tau)) m(Q) Q`, the mature cells, which live `lifespan` days,
    `dL/dt = r1 Q - d1 L(t - lifespan)`, and their mean corpuscular volume
    `dMCV/dt = ((g1 U + MCV0) r1 Q - 0.85 MCV(t - lifespan) d1 L(t - lifespan) - 0.15 MCV d1 L) / L`. Before the start
    the mature cells and their volume keep their initial values.

    The element holds the states and has no laws of its own. The interactions of `ErythropoiesisMercaptopurineSystem`
    hold the parameters.

    Args:
        label:
            The label of the patient.

        L:
            The initial mature red cells.

        Q:
            The initial quiescent cells.

        P:
            The initial proliferating cells.

        MCV:
            The initial mean corpuscular volume.

    Examples:
        >>> from skcomplex.systems.biology.oncology import ErythropoiesisElement
        >>> ErythropoiesisElement('patient').L
        3.84
    """

    def __init__(
        self,
        label: str,
        *,
        L: Annotated[float, RealSet.closed_open(0, oo)] = 3.84,
        Q: Annotated[float, RealSet.closed_open(0, oo)] = 19.6,
        P: Annotated[float, RealSet.closed_open(0, oo)] = 2.16,
        MCV: Annotated[float, RealSet.closed_open(0, oo)] = 85.0,
    ) -> None:
        super().__init__(label)
        self.L = L
        self.Q = Q
        self.P = P
        self.MCV = MCV


class CellCycleChemotherapySystem(BaseSystem):
    """Tumour cells in cell-cycle compartments under chemotherapy agents.

    The agents kill, block, and recruit.

    Without a dormant phase the cells cycle through G0 and G1, S, and G2 and M, a killing agent kills a fraction `u1` of
    the dividing cells, and a blocking agent slows the transit through S by `u2`. With a dormant phase the cells rest in
    G0, cycle through G1 and S and through G2 and M, the killing agent kills `u1` of the dividing cells, and a
    recruiting agent speeds the exit from G0 by the factor `1 + v`. Each division gives `2 (1 - u1)` cells, so the
    tumour grows for `u1 < 1/2` and shrinks for `u1 > 1/2`, whatever the blocking and the recruitment. The parameters
    and initial cells are those of Tables 3.8 and 3.9 of Padmanabhan et al., in cell counts and per unit time. The book
    prints the agents as additive terms `2 l3 u1` and garbles the indices of the dormant system, so the system takes the
    form of Świerniak et al., where the agents act on the cells of the compartment they leave. Constant agents are
    given, untreated by default. The system has the cells `tumour.A1` to `tumour.A3`, or `tumour.A0` to `tumour.A2` with
    a dormant phase.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

    Args:
        dormant:
            Whether the cells have a dormant phase, the system of Table 3.9, or not, the system of Table 3.8.

        u1:
            The fraction of dividing cells the killing agent kills.

        u2:
            The fraction by which the blocking agent slows the transit through S, without a dormant phase.

        v:
            The relative increase of the exit from G0 the recruiting agent causes, with a dormant phase.

        l0:
            The rate of exit from G0, with a dormant phase.

        l1:
            The rate of exit from G0 and G1, without a dormant phase.

        l2:
            The rate of exit from S, without a dormant phase.

        l3:
            The rate of exit from G2 and M, without a dormant phase.

        l1_dormant:
            The rate of exit from G1 and S, with a dormant phase.

        l2_dormant:
            The rate of exit from G2 and M, with a dormant phase.

        b0:
            The fraction of daughters that enters G0.

        b1:
            The fraction of daughters that enters G1.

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
        - Świerniak, Ledzewicz, and Schättler 2003

    Examples:
        >>> from skcomplex.systems.biology.oncology import CellCycleChemotherapySystem
        >>> type(CellCycleChemotherapySystem(dormant=True).prepare().system_.elements[0]).__name__
        'DormantCellCycleElement'
    """

    _horizon = np.arange(201) * 0.5

    _topics = ('chemotherapy', 'ode', 'cell cycle', 'compartments')

    def __init__(
        self,
        *,
        dormant: bool = False,
        u1: float = 0.0,
        u2: float = 0.0,
        v: float = 0.0,
        l0: Annotated[float, RealSet.open(0, oo)] = 0.05,
        l1: Annotated[float, RealSet.open(0, oo)] = 0.197,
        l2: Annotated[float, RealSet.open(0, oo)] = 0.395,
        l3: Annotated[float, RealSet.open(0, oo)] = 0.107,
        l1_dormant: Annotated[float, RealSet.open(0, oo)] = 0.5,
        l2_dormant: Annotated[float, RealSet.open(0, oo)] = 1.0,
        b0: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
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
        self.dormant = dormant
        self.u1 = u1
        self.u2 = u2
        self.v = v
        self.l0 = l0
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.l1_dormant = l1_dormant
        self.l2_dormant = l2_dormant
        self.b0 = b0
        self.b1 = b1

    def _build_system(self) -> System:
        """Return the system of tumour cells in cell-cycle compartments under killing.

        The division holds the kill fraction `u1` and the rate `l3`, which the kill reads, and with dormant cells the
        mitosis holds the rate of the daughters and the dormant daughters the kill fraction, as `s.<label>.<name>`.
        """
        if self.dormant:
            dormant_interactions = [
                ReactionInteraction(
                    'recruitment',
                    target='tumour',
                    reactants={'A0': 1},
                    products={'A1': 1},
                    params={'l0': self.l0, 'v': self.v},
                    propensity=lambda s: s.l0 * (1 + s.v) * s.target.A0,
                ),
                ReactionInteraction(
                    'transit',
                    target='tumour',
                    reactants={'A1': 1},
                    products={'A2': 1},
                    k=self.l1_dormant,
                ),
                ReactionInteraction(
                    'mitosis',
                    target='tumour',
                    reactants={'A2': 1},
                    k=self.l2_dormant,
                ),
                Interaction(
                    'dormant_daughters',
                    roles={'target': 'tumour'},
                    params={'b0': self.b0, 'u': self.u1},
                    laws=lambda s: [
                        RateLaw(s.target.A0, s.b0 * 2 * (1 - s.u) * s.mitosis.k * s.target.A2),
                    ],
                ),
                Interaction(
                    'cycling_daughters',
                    roles={'target': 'tumour'},
                    params={'b1': self.b1},
                    laws=lambda s: [
                        RateLaw(s.target.A1, s.b1 * 2 * (1 - s.dormant_daughters.u) * s.mitosis.k * s.target.A2),
                    ],
                ),
            ]
            return System(
                self.label,
                elements=[DormantCellCycleElement('tumour')],
                interactions=dormant_interactions,
            )
        interactions = [
            ReactionInteraction(
                'g1_exit',
                target='tumour',
                reactants={'A1': 1},
                products={'A2': 1},
                k=self.l1,
            ),
            ReactionInteraction(
                's_exit',
                target='tumour',
                reactants={'A2': 1},
                products={'A3': 1},
                params={'u2': self.u2, 'l2': self.l2},
                propensity=lambda s: (1 - s.u2) * s.l2 * s.target.A2,
            ),
            ReactionInteraction(
                'division',
                target='tumour',
                reactants={'A3': 1},
                products={'A1': 2},
                params={'u1': self.u1, 'l3': self.l3},
                propensity=lambda s: (1 - s.u1) * s.l3 * s.target.A3,
            ),
            ReactionInteraction(
                'kill',
                target='tumour',
                reactants={'A3': 1},
                propensity=lambda s: s.division.u1 * s.division.l3 * s.target.A3,
            ),
        ]
        return System(
            self.label,
            elements=[CellCycleElement('tumour')],
            interactions=interactions,
        )


class ErythropoiesisMercaptopurineSystem(BaseSystem):
    """The production of red cells under a constant level of 6-mercaptopurine.

    The production starts from health.

    The drug kills proliferating cells and lengthens their cycle, so fewer quiescent cells survive to mature, the mature
    red cells fall, and their mean volume rises to `MCV0 + g1 U`. The cells are in 10^12 per kg, the volume in fL, the
    drug in pMol per 8 x 10^8 red cells, and time in days. The parameters are those of Table 3.10 of Padmanabhan et al.,
    with its half saturation of 2.7 x 10^10 cells per kg written as `Q50 = 0.027`. The patient starts at the healthy
    steady state, `Q = Q50 (m0 / r1 - 1)^(1/n)`, `L = r1 Q / d1`, the book's ratio of proliferating to quiescent cells
    0.71 / 6.43, and `MCV = 85`. The book garbles equation 3.36 as `-r1 AQ (2 exp(a1 tau) - 1) m(AQ) AQ`. The system
    takes the standard form of Mackey 1978 that Noble et al. use, `dQ/dt = -r1 Q + (2 exp(-a1 tau) - 1) m(Q) Q`, in
    which cells leave to mature at the rate `r1` and the cells that enter the cycle return doubled once they survive the
    drug. Its healthy steady state gives 3.8 x 10^12 mature cells per kg, within the book's range. The system has the
    cells `patient.Q`, `patient.P`, `patient.L` and the mean volume `patient.MCV`.

    `simulate()` runs to time 3000 in frames 10 apart by default.

    Args:
        U:
            The concentration of the drug, which the book ranges from 158 to 1000.

        r1:
            The rate of differentiation of quiescent cells.

        d1:
            The death rate of mature cells.

        m0:
            The maximum rate at which quiescent cells enter the cycle.

        Q50:
            The quiescent cells at which the rate of entry is half its maximum.

        n:
            The sensitivity of the rate of entry to the quiescent cells.

        a0:
            The death rate of proliferating cells per unit of drug.

        tau_h:
            The cell-cycle time of healthy cells.

        MCV_h:
            The healthy mean corpuscular volume.

        MCV0:
            The volume of new cells without the drug.

        g1:
            The increase of the volume of new cells per unit of drug.

        lifespan:
            The life span of mature cells.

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
        - Noble et al. 2010
        - Mackey 1978

    Examples:
        >>> from skcomplex.systems.biology.oncology import ErythropoiesisMercaptopurineSystem
        >>> ErythropoiesisMercaptopurineSystem(U=0.0).prepare().system_.elements[0].MCV
        85.0
    """

    _horizon = np.arange(301) * 10.0

    _topics = ('chemotherapy', 'dde', 'delay', 'haematopoiesis', 'leukaemia')

    def __init__(
        self,
        *,
        U: float = 500.0,
        r1: float = 0.00139,
        d1: float = 0.0071,
        m0: float = 1.01,
        Q50: float = 0.027,
        n: float = 1.0,
        a0: Annotated[float, RealSet.closed_open(0, oo)] = 0.00022,
        tau_h: Annotated[float, RealSet.open(0, oo)] = 0.68,
        MCV_h: Annotated[float, RealSet.open(0, oo)] = 85.0,
        MCV0: Annotated[float, RealSet.open(0, oo)] = 85.0,
        g1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0317,
        lifespan: Annotated[float, RealSet.open(0, oo)] = 120.0,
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
        self.U = U
        self.r1 = r1
        self.d1 = d1
        self.m0 = m0
        self.Q50 = Q50
        self.n = n
        self.a0 = a0
        self.tau_h = tau_h
        self.MCV_h = MCV_h
        self.MCV0 = MCV0
        self.g1 = g1
        self.lifespan = lifespan

    def _build_system(self) -> System:
        """Return the system of the production of red cells under 6-mercaptopurine.

        The level of the drug is constant. The division holds the rates of the drug damage and of the feedback, the
        maturation its rate `k`, and the senescence the death rate `d1` and the `lifespan`, which the other interactions
        read as `s.<label>.<name>`.
        """
        Q = self.Q50 * (self.m0 / self.r1 - 1) ** (1 / self.n)
        patient = ErythropoiesisElement(
            'patient',
            L=self.r1 * Q / self.d1,
            Q=Q,
            P=0.71 / 6.43 * Q,
        )
        interactions = [
            ReactionInteraction(
                'maturation',
                target='patient',
                reactants={'Q': 1},
                products={'L': 1},
                k=self.r1,
            ),
            ReactionInteraction(
                'division',
                target='patient',
                reactants={'Q': 1},
                products={'Q': 2},
                params={
                    'U': self.U,
                    'a0': self.a0,
                    'g1': self.g1,
                    'MCV0': self.MCV0,
                    'tau_h': self.tau_h,
                    'MCV_h': self.MCV_h,
                    'm0': self.m0,
                    'Q50': self.Q50,
                    'n': self.n,
                },
                propensity=lambda s: exp(
                    -s.a0 * s.U * (s.g1 * s.U + s.MCV0) * s.tau_h / s.MCV_h,
                )
                * s.m0
                * s.Q50**s.n
                / (s.Q50**s.n + s.target.Q**s.n)
                * s.target.Q,
            ),
            ReactionInteraction(
                'damage',
                target='patient',
                reactants={'Q': 1},
                products={'P': 1},
                propensity=lambda s: (
                    1
                    - exp(
                        -s.division.a0
                        * s.division.U
                        * (s.division.g1 * s.division.U + s.division.MCV0)
                        * s.division.tau_h
                        / s.division.MCV_h,
                    )
                )
                * s.division.m0
                * s.division.Q50**s.division.n
                / (s.division.Q50**s.division.n + s.target.Q**s.division.n)
                * s.target.Q,
            ),
            ReactionInteraction(
                'damaged_loss',
                target='patient',
                reactants={'P': 1},
                propensity=lambda s: s.division.a0 * s.division.U * s.target.P,
            ),
            Interaction(
                'senescence',
                roles={'target': 'patient'},
                params={'d1': self.d1, 'lifespan': self.lifespan},
                laws=lambda s: [RateLaw(s.target.L, -s.d1 * s.target.L(t=s.t - s.lifespan))],
            ),
            Interaction(
                'new_volume',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(
                        s.target.MCV,
                        (s.division.g1 * s.division.U + s.division.MCV0) * s.maturation.k * s.target.Q / s.target.L,
                    ),
                ],
            ),
            Interaction(
                'senescent_volume',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(
                        s.target.MCV,
                        -0.85
                        * s.target.MCV(t=s.t - s.senescence.lifespan)
                        * s.senescence.d1
                        * s.target.L(t=s.t - s.senescence.lifespan)
                        / s.target.L,
                    ),
                ],
            ),
            Interaction(
                'random_volume',
                roles={'target': 'patient'},
                laws=lambda s: [
                    RateLaw(s.target.MCV, -0.15 * s.target.MCV * s.senescence.d1 * s.target.L / s.target.L),
                ],
            ),
        ]
        return System(self.label, elements=[patient], interactions=interactions)
