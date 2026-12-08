"""Tumour, immune, and normal cells under chemotherapy.

The systems cover resistance, delays, and metastasis.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import clip
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations
from ...general.reactions import ReactionInteraction
from ..common.kinetics import MichaelisMentenInteraction
from ..common.pharmacokinetics import DosingInteraction
from ._tumour_immune_chemotherapy import TumourImmuneChemotherapyElement, TumourImmuneChemotherapyInteraction

DRUGS = (1, 2, 3)
RESISTANCE_CLASSES = {
    (): 'S',
    (1,): 'R1',
    (2,): 'R2',
    (3,): 'R3',
    (1, 2): 'R12',
    (1, 3): 'R13',
    (2, 3): 'R23',
    (1, 2, 3): 'R123',
}


class MetastasisChemotherapyElement(Element):
    """Normal and tumour cells at a primary and a secondary site.

    Each site has its drug, and the migration between them is delayed.

    At each site the normal and tumour cells grow logistically, compete, and a drug kills them with a saturating
    response, `a N U / (bc + N)`. The drug at a site follows `dU/dt = u - (k + g1 N / (bc + N) + g2 A / (bc + A)) U`.
    Tumour cells leave the primary site at the rate `delta`, and a fraction `epsilon` of them reaches the secondary site
    after the delay `tau`, `dAs/dt = ... + epsilon delta Ap(t - tau)`. Before the start the primary tumour keeps its
    initial value.

    The element holds the states and has no laws of its own. The interactions of `DelayedMetastasisSystem` hold the
    parameters.

    Args:
        label:
            The label of the patient.

        Np:
            The initial normal cells at the primary site.

        Ap:
            The initial tumour cells at the primary site.

        Up:
            The initial drug concentration at the primary site.

        Ns:
            The initial normal cells at the secondary site.

        As:
            The initial tumour cells at the secondary site.

        Us:
            The initial drug concentration at the secondary site.

    Examples:
        >>> from skcomplex.systems.biology.oncology import MetastasisChemotherapyElement
        >>> MetastasisChemotherapyElement('patient').Np
        1460.0
    """

    def __init__(
        self,
        label: str,
        *,
        Np: Annotated[float, RealSet.closed_open(0, oo)] = 1460.0,
        Ap: Annotated[float, RealSet.closed_open(0, oo)] = 165.0,
        Up: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        Ns: Annotated[float, RealSet.closed_open(0, oo)] = 1750.0,
        As: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        Us: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.Np = Np
        self.Ap = Ap
        self.Up = Up
        self.Ns = Ns
        self.As = As
        self.Us = Us


class MultidrugResistanceElement(Element):
    """Tumour cells split by their resistance to three drugs.

    Each drug is given by a constant infusion with its toxicity.

    The sensitive cells `S`, the cells resistant to one drug `R1`, `R2`, `R3`, to two drugs `R12`, `R13`, `R23`, and
    to all three `R123` grow at the same rate `r`. A fraction `m_i` of the offspring of a population gains resistance
    to drug `i`, so `dS/dt = r (1 - m1 - m2 - m3) S - K S`, `dRi/dt = r ((1 - mj - mk) Ri + mi S) - K Ri`, and so on,
    where `K` sums the kill `a_i (U_i - Uth) F(U_i - Uth)` of every drug the population is sensitive to. The drugs
    follow `dU_i/dt = u_i - k_i U_i` and their toxicities `dTX_i/dt = U_i - eta_i TX_i`.

    The element holds the states and has no laws of its own. The interactions of `MultidrugResistanceSystem` hold the
    parameters.

    Args:
        label:
            The label of the tumour.

        S:
            The initial sensitive cells.

        R1:
            The initial cells resistant to drug 1.

        R2:
            The initial cells resistant to drug 2.

        R3:
            The initial cells resistant to drug 3.

        R12:
            The initial cells resistant to drugs 1 and 2.

        R13:
            The initial cells resistant to drugs 1 and 3.

        R23:
            The initial cells resistant to drugs 2 and 3.

        R123:
            The initial cells resistant to all drugs.

        U1:
            The initial concentration of drug 1.

        U2:
            The initial concentration of drug 2.

        U3:
            The initial concentration of drug 3.

        TX1:
            The initial toxicity of drug 1.

        TX2:
            The initial toxicity of drug 2.

        TX3:
            The initial toxicity of drug 3.

    Examples:
        >>> from skcomplex.systems.biology.oncology import MultidrugResistanceElement
        >>> MultidrugResistanceElement('tumour').S
        460500000000.0
    """

    def __init__(
        self,
        label: str,
        *,
        S: Annotated[float, RealSet.closed_open(0, oo)] = 460500000000.0,
        R1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R12: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R13: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R23: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        R123: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        U3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        TX1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        TX2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        TX3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.S = S
        self.R1 = R1
        self.R2 = R2
        self.R3 = R3
        self.R12 = R12
        self.R13 = R13
        self.R23 = R23
        self.R123 = R123
        self.U1 = U1
        self.U2 = U2
        self.U3 = U3
        self.TX1 = TX1
        self.TX2 = TX2
        self.TX3 = TX3


class RestingHuntingChemotherapyElement(Element):
    """Hunting immune cells recruited from resting cells after a delay, and a tumour.

    A drug kills all three.

    The hunting cells follow `dE/dt = m1 E Q(t - tau) - d1 E - c1 A E - a E / (bd + E) U`, the resting cells
    `dQ/dt = r1 Q (1 - b1 Q) - m1 E Q(t - tau) - a Q / (bd + Q) U`, the tumour
    `dA/dt = r2 A (1 - b2 A) - c2 A E - a A / (bd + A) U`, and the drug
    `dU/dt = u - (k + g (E / (bd + E) + Q / (bd + Q) + A / (bd + A))) U`, which binds to the cells it kills. Before
    the start the resting cells keep their initial value.

    The element holds the states and has no laws of its own. The interactions of
    `DelayedRestingHuntingChemotherapySystem` hold the parameters.

    Args:
        label:
            The label of the patient.

        E:
            The initial hunting cells.

        Q:
            The initial resting cells.

        A:
            The initial tumour cells.

        U:
            The initial drug concentration.

    Examples:
        >>> from skcomplex.systems.biology.oncology import RestingHuntingChemotherapyElement
        >>> RestingHuntingChemotherapyElement('patient').E
        0.01
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        Q: Annotated[float, RealSet.closed_open(0, oo)] = 0.48,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.18,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.Q = Q
        self.A = A
        self.U = U


class DePillisRadunskayaSystem(BaseSystem):
    """The de Pillis-Radunskaya system of immune, tumour, and normal cells.

    The cells are under a constant drug infusion.

    The cells are normalised so that the carrying capacity of normal cells is 1, and time is in days. Untreated, a
    tumour that starts at 0.25 escapes the immune cells and settles at the high equilibrium where it outnumbers the
    normal cells. A constant infusion `u = 1` clears it, while the normal cells stay above 0.7. The parameters are those
    of Table 3.3 of Padmanabhan et al. The book's initial tumour of `1e-5` lies in the basin of the tumour-free
    equilibrium, which is stable since `r1 < c2 s / d1 + c3`, so the defaults are the initial conditions of de Pillis
    and Radunskaya 2003, `E = 0.15`, `A = 0.25`, `N = 1`. The book prints no infusion schedule, so the infusion is a
    constant rate `u` per day, untreated by default. The system has the cells `patient.E`, `patient.A`, `patient.N` and
    the drug `patient.U`.

    `simulate()` runs to time 150 in frames 0.5 apart by default.

    Args:
        E:
            The initial immune cells.

        A:
            The initial tumour cells.

        N:
            The initial normal cells.

        u:
            The constant infusion rate of the drug.

        s:
            The influx of immune cells.

        r1:
            The growth rate of the tumour.

        a2:
            The fraction of tumour cells the drug kills.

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
        - de Pillis and Radunskaya 2003

    Examples:
        >>> from skcomplex.systems.biology.oncology import DePillisRadunskayaSystem
        >>> DePillisRadunskayaSystem(u=1.0).prepare().system_.elements[0].u
        1.0
    """

    _horizon = np.arange(301) * 0.5

    _topics = ('chemotherapy', 'ode', 'tumour-immune', 'competition')

    def __init__(
        self,
        *,
        E: float = 0.15,
        A: float = 0.25,
        N: float = 1.0,
        u: float = 0.0,
        s: float = 0.33,
        r1: float = 1.5,
        a2: float = 0.3,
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
        self.E = E
        self.A = A
        self.N = N
        self.u = u
        self.s = s
        self.r1 = r1
        self.a2 = a2

    def _build_system(self) -> System:
        """Return the system of the de Pillis-Radunskaya system of immune."""
        return System(
            self.label,
            elements=[
                TumourImmuneChemotherapyElement('patient', E=self.E, A=self.A, N=self.N, u=self.u),
            ],
            interactions=[
                TumourImmuneChemotherapyInteraction('dynamics', target='patient', s=self.s, r1=self.r1, a2=self.a2),
            ],
        )


class MultidrugResistanceSystem(BaseSystem):
    """A tumour of eight populations resistant to subsets of three drugs.

    The drugs are given by constant infusions.

    Each drug kills the populations sensitive to it once its concentration exceeds a threshold, so the drugs clear the
    sensitive cells while the cells resistant to all three keep growing. Time is in days, the cells are counted, and the
    drugs are in dosage units D. The parameters are those of Table 3.4 of Padmanabhan et al. The book prints the
    triple-resistant population without its own growth, `dR123/dt = r (m1 R23 + m2 R13 + m3 R12)`, against its
    assumption that all populations grow at the same rate, so the system adds the growth `r R123`. The book prints no
    infusion schedule, so the drugs are constant infusions whose concentrations settle within the book's range of 0 to
    50. The system has the populations `tumour.S`, `tumour.R1` to `tumour.R123`, the drugs `tumour.U1` to `tumour.U3`,
    and their toxicities `tumour.TX1` to `tumour.TX3`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        S:
            The initial sensitive cells, all cells resistant to any drug starting at 0.

        r:
            The growth rate of every population.

        u1:
            The infusion rate of drug 1.

        u2:
            The infusion rate of drug 2.

        u3:
            The infusion rate of drug 3.

        Uth:
            The concentration above which a drug kills.

        m1:
            The rate of mutation to resistance against drug 1.

        m2:
            The rate of mutation to resistance against drug 2.

        m3:
            The rate of mutation to resistance against drug 3.

        a1:
            The kill rate of drug 1 per unit of concentration above the threshold.

        a2:
            The kill rate of drug 2 per unit of concentration above the threshold.

        a3:
            The kill rate of drug 3 per unit of concentration above the threshold.

        k1:
            The decay rate of drug 1, `dU1` in the book.

        k2:
            The decay rate of drug 2, `dU2` in the book.

        k3:
            The decay rate of drug 3, `dU3` in the book.

        eta1:
            The metabolic rate that lowers the toxicity of drug 1.

        eta2:
            The metabolic rate that lowers the toxicity of drug 2.

        eta3:
            The metabolic rate that lowers the toxicity of drug 3.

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
        - Tse et al. 2007

    Examples:
        >>> from skcomplex.systems.biology.oncology import MultidrugResistanceSystem
        >>> MultidrugResistanceSystem(u2=0.0).prepare().system_.get_params()['infusion_2__dose']
        0.0
    """

    _horizon = np.arange(301.0)

    _topics = ('chemotherapy', 'ode', 'drug resistance', 'toxicity')

    def __init__(
        self,
        *,
        S: float = 460500000000.0,
        r: float = 0.0099,
        u1: float = 10.0,
        u2: float = 10.0,
        u3: float = 10.0,
        Uth: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.008,
        m2: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        m3: Annotated[float, RealSet.closed_open(0, oo)] = 0.014,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0084,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0074,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0092,
        k1: Annotated[float, RealSet.closed_open(0, oo)] = 0.32,
        k2: Annotated[float, RealSet.closed_open(0, oo)] = 0.27,
        k3: Annotated[float, RealSet.closed_open(0, oo)] = 0.25,
        eta1: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
        eta2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        eta3: Annotated[float, RealSet.closed_open(0, oo)] = 0.45,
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
        self.S = S
        self.r = r
        self.u1 = u1
        self.u2 = u2
        self.u3 = u3
        self.Uth = Uth
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.eta1 = eta1
        self.eta2 = eta2
        self.eta3 = eta3

    def _build_system(self) -> System:
        """Return the system of a tumour of eight populations resistant to three drugs.

        The populations are resistant to subsets of the drugs. The growth holds the rate `r` of every population, which
        the mutations read, every mutation and kill holds the rate of its drug, and the kill of the first drug holds the
        threshold `Uth` of every kill, read as `s.<label>.<name>`.
        """
        tumour = MultidrugResistanceElement('tumour', S=self.S)
        mutation_rate = {1: self.m1, 2: self.m2, 3: self.m3}
        kill_rate = {1: self.a1, 2: self.a2, 3: self.a3}
        clearance = {1: self.k1, 2: self.k2, 3: self.k3}
        recovery = {1: self.eta1, 2: self.eta2, 3: self.eta3}
        infusion = {1: self.u1, 2: self.u2, 3: self.u3}

        def get_growths(s: SimpleNamespace) -> list[BaseLaw]:
            """Return the division of the cells of every resistance class."""
            cells = vars(s.target)
            return [RateLaw(cells[name], s.r * cells[name]) for name in RESISTANCE_CLASSES.values()]

        def mutation(drug: int) -> Interaction:
            """Return the offspring of every class sensitive to a drug that gain the resistance to it."""

            def get_laws(s: SimpleNamespace) -> list[BaseLaw]:
                """Return the flow of every sensitive class to the class with one more resistance."""
                cells = vars(s.target)
                return [
                    RateLaw(
                        {cells[name]: -1, cells[RESISTANCE_CLASSES[tuple(sorted((*resistances, drug)))]]: 1},
                        s.growth.r * s.m * cells[name],
                        label=f'{name}_{drug}',
                    )
                    for resistances, name in RESISTANCE_CLASSES.items()
                    if drug not in resistances
                ]

            return Interaction(
                f'mutation_{drug}',
                roles={'target': 'tumour'},
                params={'m': mutation_rate[drug]},
                laws=get_laws,
            )

        def kill(drug: int) -> Interaction:
            """Return the kill of every class sensitive to a drug, above the threshold of the drugs."""

            def get_laws(s: SimpleNamespace) -> list[BaseLaw]:
                """Return the kill of every sensitive class."""
                cells = vars(s.target)
                threshold = s.Uth if drug == DRUGS[0] else s.kill_1.Uth
                excess = clip(cells[f'U{drug}'] - threshold, 0)
                return [
                    RateLaw(cells[name], -s.a * excess * cells[name])
                    for resistances, name in RESISTANCE_CLASSES.items()
                    if drug not in resistances
                ]

            params = {'a': kill_rate[drug], 'Uth': self.Uth} if drug == DRUGS[0] else {'a': kill_rate[drug]}
            return Interaction(f'kill_{drug}', roles={'target': 'tumour'}, params=params, laws=get_laws)

        def pharmacokinetics(drug: int) -> list[BaseInteraction]:
            """Return the infusion and clearance of a drug, and its toxicity.

            The toxicity builds up and recovers.
            """
            return [
                DosingInteraction(
                    f'infusion_{drug}',
                    target='tumour',
                    state=f'U{drug}',
                    dose=infusion[drug],
                ),
                ReactionInteraction(
                    f'clearance_{drug}',
                    target='tumour',
                    reactants={f'U{drug}': 1},
                    k=clearance[drug],
                ),
                Interaction(
                    f'toxicity_{drug}',
                    roles={'target': 'tumour'},
                    laws=lambda s: [RateLaw(vars(s.target)[f'TX{drug}'], vars(s.target)[f'U{drug}'])],
                ),
                ReactionInteraction(
                    f'recovery_{drug}',
                    target='tumour',
                    reactants={f'TX{drug}': 1},
                    k=recovery[drug],
                ),
            ]

        growth = Interaction('growth', roles={'target': 'tumour'}, params={'r': self.r}, laws=get_growths)
        mutations = [mutation(drug) for drug in DRUGS]
        kills = [kill(drug) for drug in DRUGS]
        drugs = [interaction for drug in DRUGS for interaction in pharmacokinetics(drug)]
        return System(self.label, elements=[tumour], interactions=[growth, *mutations, *kills, *drugs])


class DrugResistanceSwitchingSystem(DynamicalSystem):
    """Sensitive cells and cells resistant by mutation or by a phenotype switch.

    The switch is reversible, and the cells are under a dose.

    The drug kills the sensitive cells, so the resistant cells, which grow slower, take the tumour over. Resistance is
    acquired spontaneously at the rates `m1` and `m2` and induced by the drug at the rates `alpha_m` and `alpha_p` per
    unit of dose, and switched cells return to sensitivity at the rate `m5`. Time and the cells are dimensionless, the
    carrying capacity being 1. The book gives values only for the two-population system of Greene, Sanchez-Tapia, and
    Sontag, its Table 3.5, which is this system without switched cells. The defaults are that system, with the induced
    rate `alpha_m = 0.01` of the table and an effective dose of 1, so switching is off until `m2`, `alpha_p`, or `m5` is
    set. The system has the cells `tumour.S`, `tumour.Rm`, and `tumour.Rp`.

    `simulate()` runs to time 400 in frames 1 apart by default.

    Args:
        S:
            The initial sensitive cells, the resistant cells starting at 0.

        u:
            The effective dose.

        m1:
            The rate of spontaneous resistance by mutation.

        m2:
            The rate of spontaneous resistance by phenotype switching.

        alpha_m:
            The rate per unit of dose of resistance induced by mutation.

        alpha_p:
            The rate per unit of dose of resistance induced by phenotype switching.

        m5:
            The rate at which switched cells become sensitive again.

        r2:
            The growth rate of mutated cells relative to sensitive cells.

        r3:
            The growth rate of switched cells relative to sensitive cells.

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
        - Greene, Sanchez-Tapia, and Sontag 2018
        - Greene, Gevertz, and Sontag 2019

    Examples:
        >>> from skcomplex.systems.biology.oncology import DrugResistanceSwitchingSystem
        >>> DrugResistanceSwitchingSystem(alpha_m=0.0).prepare().system_.get_params()['equations__alpha_m']
        0.0
    """

    _horizon = np.arange(401.0)

    _topics = ('chemotherapy', 'ode', 'drug resistance', 'phenotype switching')

    def __init__(
        self,
        *,
        S: float = 0.01,
        u: float = 1.0,
        m1: float = 1e-06,
        m2: float = 0.0,
        alpha_m: float = 0.01,
        alpha_p: float = 0.0,
        m5: float = 0.0,
        r2: float = 0.2,
        r3: float = 0.2,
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
        self.S = S
        self.u = u
        self.m1 = m1
        self.m2 = m2
        self.alpha_m = alpha_m
        self.alpha_p = alpha_p
        self.m5 = m5
        self.r2 = r2
        self.r3 = r3

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'S': self.S,
            'Rm': 0.0,
            'Rp': 0.0,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'r1': 1.0,
            'r2': self.r2,
            'r3': self.r3,
            'b': 1.0,
            'm1': self.m1,
            'm2': self.m2,
            'alpha_m': self.alpha_m,
            'alpha_p': self.alpha_p,
            'm5': self.m5,
            'a': 1.0,
            'am': 0.0,
            'ap': 0.0,
            'u': self.u,
        }

    def _get_equations(self) -> Equations:
        """Return the growth, transitions, and kill of the sensitive, mutated, and switched cells."""
        return {'S': self._get_sensitive_rate, 'Rm': self._get_mutated_rate, 'Rp': self._get_switched_rate}

    @staticmethod
    def _get_room(s: SimpleNamespace) -> Expression:
        """Return the room left for growth, `1 - b V`."""
        tumour = s.target
        return 1 - s.b * (tumour.S + tumour.Rm + tumour.Rp)

    @staticmethod
    def _get_sensitive_rate(s: SimpleNamespace) -> Expression:
        """Return the rate of the sensitive cells."""
        tumour = s.target
        room = DrugResistanceSwitchingSystem._get_room(s)
        return (
            s.r1 * room * tumour.S
            - (s.m1 + s.m2) * tumour.S
            - (s.alpha_m + s.alpha_p) * s.u * tumour.S
            - s.a * s.u * tumour.S
            + s.m5 * tumour.Rp
        )

    @staticmethod
    def _get_mutated_rate(s: SimpleNamespace) -> Expression:
        """Return the rate of the cells resistant by mutation."""
        tumour = s.target
        room = DrugResistanceSwitchingSystem._get_room(s)
        return s.r2 * room * tumour.Rm + s.m1 * tumour.S + s.alpha_m * s.u * tumour.S - s.am * s.u * tumour.Rm

    @staticmethod
    def _get_switched_rate(s: SimpleNamespace) -> Expression:
        """Return the rate of the cells resistant by phenotype switching."""
        tumour = s.target
        room = DrugResistanceSwitchingSystem._get_room(s)
        return (
            s.r3 * room * tumour.Rp
            + s.m2 * tumour.S
            + s.alpha_p * s.u * tumour.S
            - s.m5 * tumour.Rp
            - s.ap * s.u * tumour.Rp
        )


class DelayedRestingHuntingChemotherapySystem(BaseSystem):
    """The tumour-immune system of resting and hunting cells with a conversion delay.

    The system is under a drug infusion.

    Resting immune cells become hunting cells after the delay `tau`, and hunting cells kill the tumour. Time and the
    cells are dimensionless. The parameters and initial conditions are those of Table 3.6 of Padmanabhan et al., and the
    infusion is a constant rate `u`, untreated by default, within the book's range of 0 to 0.03. The system has the
    cells `patient.E`, `patient.Q`, `patient.A` and the drug `patient.U`.

    `simulate()` runs to time 1500 in frames 5 apart by default.

    Args:
        E:
            The initial hunting cells.

        Q:
            The initial resting cells, also their history.

        A:
            The initial tumour cells.

        u:
            The constant infusion rate of the drug.

        tau:
            The delay of the conversion of resting cells to hunting cells.

        a:
            The kill rate of the drug on every population.

        m1:
            The rate at which resting cells become hunting cells.

        d1:
            The death rate of hunting cells.

        c1:
            The rate at which the tumour inactivates hunting cells.

        c2:
            The rate at which hunting cells kill the tumour.

        r1:
            The growth rate of resting cells.

        b1:
            The reciprocal carrying capacity of resting cells.

        r2:
            The growth rate of the tumour.

        b2:
            The reciprocal carrying capacity of the tumour.

        bd:
            The half saturation of the kill.

        g:
            The rate at which the drug combines with every population.

        k:
            The elimination rate of the drug, `dU` in the book.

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
        - Banerjee and Sarkar 2008
        - Borges et al. 2014

    Examples:
        >>> from skcomplex.systems.biology.oncology import DelayedRestingHuntingChemotherapySystem
        >>> DelayedRestingHuntingChemotherapySystem(tau=10.0).prepare().system_.get_params()['recruitment__tau']
        10.0
    """

    _horizon = np.arange(301) * 5.0

    _topics = ('chemotherapy', 'dde', 'delay', 'tumour-immune')

    def __init__(
        self,
        *,
        E: float = 0.01,
        Q: float = 0.48,
        A: float = 0.18,
        u: float = 0.0,
        tau: float = 45.6,
        a: float = 0.001,
        m1: Annotated[float, RealSet.closed_open(0, oo)] = 0.093,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0412,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 0.005133,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 1.6515,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0245,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.18,
        b2: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        bd: Annotated[float, RealSet.open(0, oo)] = 0.0001,
        g: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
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
        self.E = E
        self.Q = Q
        self.A = A
        self.u = u
        self.tau = tau
        self.a = a
        self.m1 = m1
        self.d1 = d1
        self.c1 = c1
        self.c2 = c2
        self.r1 = r1
        self.b1 = b1
        self.r2 = r2
        self.b2 = b2
        self.bd = bd
        self.g = g
        self.k = k

    def _build_system(self) -> System:
        """Return the system of the tumour-immune system of resting and hunting cells.

        The conversion of the cells is delayed.
        """
        patient = RestingHuntingChemotherapyElement(
            'patient',
            E=self.E,
            Q=self.Q,
            A=self.A,
        )
        drug_effects = [
            interaction
            for name in ('E', 'Q', 'A')
            for interaction in (
                MichaelisMentenInteraction(
                    f'drug_kill_{name}',
                    target='patient',
                    reactants={name: 1},
                    substrate=name,
                    vmax=self.a if name == 'E' else lambda s: s.drug_kill_E.vmax,
                    km=self.bd if name == 'E' else lambda s: s.drug_kill_E.km,
                    modifiers={'U': 1},
                ),
                MichaelisMentenInteraction(
                    f'drug_uptake_{name}',
                    target='patient',
                    reactants={'U': 1},
                    substrate=name,
                    vmax=self.g if name == 'E' else lambda s: s.drug_uptake_E.vmax,
                    km=lambda s: s.drug_kill_E.km,
                    modifiers={'U': 1},
                ),
            )
        ]
        interactions = [
            ReactionInteraction(
                'recruitment',
                target='patient',
                reactants={'Q': 1},
                products={'E': 1},
                modifiers={'E': 1},
                params={'m1': self.m1, 'tau': self.tau},
                propensity=lambda s: s.m1 * s.target.E * s.target.Q(t=s.t - s.tau),
            ),
            ReactionInteraction(
                'effector_death',
                target='patient',
                reactants={'E': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'effector_inactivation',
                target='patient',
                reactants={'E': 1},
                modifiers={'A': 1},
                params={'c1': self.c1},
                propensity=lambda s: s.c1 * s.target.A * s.target.E,
            ),
            Interaction(
                'resting_growth',
                roles={'target': 'patient'},
                params={'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [RateLaw(s.target.Q, s.r1 * s.target.Q * (1 - s.b1 * s.target.Q))],
            ),
            Interaction(
                'tumour_growth',
                roles={'target': 'patient'},
                params={'r2': self.r2, 'b2': self.b2},
                laws=lambda s: [RateLaw(s.target.A, s.r2 * s.target.A * (1 - s.b2 * s.target.A))],
            ),
            ReactionInteraction(
                'tumour_kill',
                target='patient',
                reactants={'A': 1},
                modifiers={'E': 1},
                params={'c2': self.c2},
                propensity=lambda s: s.c2 * s.target.A * s.target.E,
            ),
            DosingInteraction('infusion', target='patient', state='U', dose=self.u),
            ReactionInteraction(
                'clearance',
                target='patient',
                reactants={'U': 1},
                k=self.k,
            ),
            *drug_effects,
        ]
        return System(self.label, elements=[patient], interactions=interactions)


class DelayedMetastasisSystem(BaseSystem):
    """Normal and tumour cells at a primary and a secondary site.

    The migration of tumour cells is delayed.

    Untreated, the faster tumour cells outcompete the normal cells at the primary site, and the cells that migrate seed
    a tumour that does the same at the secondary site. The parameters are those of Table 3.7 of Padmanabhan et al., with
    time in days, and the initial cells are at the upper ends of the book's ranges with the secondary site free of
    tumour. The book prints the kill at the secondary site with the infusion `us` in place of the concentration `Us`, so
    the system uses `Us` as at the primary site. The infusions are constant rates, untreated by default, within the
    book's range of 0 to 650. The system has the cells `patient.Np`, `patient.Ap`, `patient.Ns`, `patient.As` and the
    drugs `patient.Up` and `patient.Us`.

    `simulate()` runs to time 10 in frames 0.05 apart by default.

    Args:
        Np:
            The initial normal cells at the primary site.

        Ap:
            The initial tumour cells at the primary site, also their history.

        Ns:
            The initial normal cells at the secondary site.

        As:
            The initial tumour cells at the secondary site.

        up:
            The infusion rate of the drug at the primary site.

        us:
            The infusion rate of the drug at the secondary site.

        tau:
            The delay of the migration.

        bc:
            The half saturation of the kill and of the binding.

        k:
            The elimination rate of the drug at both sites, `dU1` and `dU2` in the book.

        delta:
            The rate at which tumour cells leave the primary site.

        epsilon:
            The fraction of leaving cells that reaches the secondary site.

        r1:
            The growth rate of normal cells at the primary site.

        r2:
            The growth rate of tumour cells at the primary site.

        r3:
            The growth rate of normal cells at the secondary site.

        r4:
            The growth rate of tumour cells at the secondary site.

        b1:
            The reciprocal carrying capacity of normal cells at the primary site.

        b2:
            The reciprocal carrying capacity of tumour cells at the primary site.

        b3:
            The reciprocal carrying capacity of normal cells at the secondary site.

        b4:
            The reciprocal carrying capacity of tumour cells at the secondary site.

        c1:
            The rate at which the tumour competes with normal cells at the primary site.

        c2:
            The rate at which normal cells compete with the tumour at the primary site.

        c3:
            The rate at which the tumour competes with normal cells at the secondary site.

        c4:
            The rate at which normal cells compete with the tumour at the secondary site.

        a1:
            The kill rate of the drug on normal cells at the primary site.

        a2:
            The kill rate of the drug on tumour cells at the primary site.

        a3:
            The kill rate of the drug on normal cells at the secondary site.

        a4:
            The kill rate of the drug on tumour cells at the secondary site.

        g1:
            The rate at which the drug combines with normal cells at the primary site.

        g2:
            The rate at which the drug combines with tumour cells at the primary site.

        g3:
            The rate at which the drug combines with normal cells at the secondary site.

        g4:
            The rate at which the drug combines with tumour cells at the secondary site.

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
        - Pinho, Freedman, and Nani 2002

    Examples:
        >>> from skcomplex.systems.biology.oncology import DelayedMetastasisSystem
        >>> DelayedMetastasisSystem(up=650.0).prepare().system_.get_params()['infusion_Up__dose']
        650.0
    """

    _horizon = np.arange(201) * 0.05

    _topics = ('chemotherapy', 'dde', 'delay', 'metastasis')

    def __init__(
        self,
        *,
        Np: float = 1460.0,
        Ap: float = 165.0,
        Ns: float = 1750.0,
        As: float = 0.0,
        up: float = 0.0,
        us: float = 0.0,
        tau: float = 1.0,
        bc: Annotated[float, RealSet.open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        delta: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 12.0,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 0.00068,
        b2: Annotated[float, RealSet.closed_open(0, oo)] = 0.00047,
        b3: Annotated[float, RealSet.closed_open(0, oo)] = 0.00057,
        b4: Annotated[float, RealSet.closed_open(0, oo)] = 0.00043,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0075,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        c3: Annotated[float, RealSet.closed_open(0, oo)] = 0.002,
        c4: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0008,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.08,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0006,
        a4: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        g1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0024,
        g2: Annotated[float, RealSet.closed_open(0, oo)] = 0.24,
        g3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0018,
        g4: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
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
        self.Np = Np
        self.Ap = Ap
        self.Ns = Ns
        self.As = As
        self.up = up
        self.us = us
        self.tau = tau
        self.bc = bc
        self.k = k
        self.delta = delta
        self.epsilon = epsilon
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        self.r4 = r4
        self.b1 = b1
        self.b2 = b2
        self.b3 = b3
        self.b4 = b4
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.c4 = c4
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.a4 = a4
        self.g1 = g1
        self.g2 = g2
        self.g3 = g3
        self.g4 = g4

    def _build_system(self) -> System:
        """Return the system of normal and tumour cells at a primary and a secondary site."""
        patient = MetastasisChemotherapyElement(
            'patient',
            Np=self.Np,
            Ap=self.Ap,
            Ns=self.Ns,
            As=self.As,
        )

        def population(cells: str, other: str, drug: str, rates: tuple[float, ...]) -> list[BaseInteraction]:
            """Return the growth, competition, and drug kill and uptake of the cells of a site.

            The rates are the growth `r`, the crowding `b`, the competition `c`, the kill `a`, and the uptake `g`.
            """
            r, b, c, a, g = rates
            return [
                Interaction(
                    f'growth_{cells}',
                    roles={'target': 'patient'},
                    params={'r': r, 'b': b},
                    laws=lambda s: [
                        RateLaw(
                            vars(s.target)[cells],
                            s.r * vars(s.target)[cells] * (1 - s.b * vars(s.target)[cells]),
                        ),
                    ],
                ),
                ReactionInteraction(
                    f'competition_{cells}',
                    target='patient',
                    reactants={cells: 1},
                    modifiers={other: 1},
                    k=c,
                ),
                MichaelisMentenInteraction(
                    f'drug_kill_{cells}',
                    target='patient',
                    reactants={cells: 1},
                    substrate=cells,
                    vmax=a,
                    km=self.bc if cells == 'Np' else lambda s: s.drug_kill_Np.km,
                    modifiers={drug: 1},
                ),
                MichaelisMentenInteraction(
                    f'drug_uptake_{cells}',
                    target='patient',
                    reactants={drug: 1},
                    substrate=cells,
                    vmax=g,
                    km=lambda s: s.drug_kill_Np.km,
                    modifiers={drug: 1},
                ),
            ]

        def drug(name: str, dose: float) -> list[BaseInteraction]:
            """Return the infusion and the clearance of the drug at a site.

            The clearance at the primary site holds the rate `k`, which the clearance at the secondary site reads.
            """
            clearance = (
                ReactionInteraction(f'clearance_{name}', target='patient', reactants={name: 1}, k=self.k)
                if name == 'Up'
                else Interaction(
                    f'clearance_{name}',
                    roles={'target': 'patient'},
                    laws=lambda s: [RateLaw(vars(s.target)[name], -s.clearance_Up.k * vars(s.target)[name])],
                )
            )
            return [DosingInteraction(f'infusion_{name}', target='patient', state=name, dose=dose), clearance]

        interactions = [
            *population('Np', 'Ap', 'Up', (self.r1, self.b1, self.c1, self.a1, self.g1)),
            *population('Ap', 'Np', 'Up', (self.r2, self.b2, self.c2, self.a2, self.g2)),
            *population('Ns', 'As', 'Us', (self.r3, self.b3, self.c3, self.a3, self.g3)),
            *population('As', 'Ns', 'Us', (self.r4, self.b4, self.c4, self.a4, self.g4)),
            *drug('Up', self.up),
            *drug('Us', self.us),
        ]
        interactions += [
            ReactionInteraction(
                'emigration',
                target='patient',
                reactants={'Ap': 1},
                k=self.delta,
            ),
            Interaction(
                'arrival',
                roles={'target': 'patient'},
                params={'epsilon': self.epsilon, 'tau': self.tau},
                laws=lambda s: [
                    RateLaw(s.target.As, s.epsilon * s.emigration.k * s.target.Ap(t=s.t - s.tau)),
                ],
            ),
        ]
        return System(self.label, elements=[patient], interactions=interactions)
