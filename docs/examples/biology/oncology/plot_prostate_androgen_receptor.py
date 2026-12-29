"""
# Prostate cancer driven by activated androgen receptors

With high receptor activation the androgen-dependent cancer cells grow towards their capacity and the PSA in the
tissue and the serum rises with them.
"""

# %%
# The example builds `ProstateAndrogenReceptorSystem`: a 60 year old man with 1.5 billion normal epithelial cells and
# one billion cancer cells, at receptor activations of 40 nM, simulated for three years in hours. The observer saves
# every frame with the default blueprint, whose primary view is the time series of the cells and the PSA.

import math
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
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

PROSTATE_ANDROGEN_RECEPTOR_SOLVER = ScipyODESolver(method='LSODA')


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
    the constants.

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


class ProstateAndrogenReceptorSystem(BaseSystem):
    """The Jain system of prostate epithelium and cancer, with PSA.

    The cells are driven by activated androgen receptors.

    The growth and death rates of the normal, androgen-dependent, and androgen-independent cells follow the receptors
    activated by testosterone, `UT`, and dihydrotestosterone, `UD`, which are constants, so androgen ablation is a
    lower activation. The normal cells fill a capacity that grows with the age-dependent prostate volume, and the PSA
    the cells produce in the tissue leaks into the serum through the normal epithelium and, faster, through the tumour.
    Cells are in billions, receptors in nM, PSA in ng/mL, and time in hours, the age in years. The book leaves several
    values open, filled as follows. The half saturations `psi2`, `phi2`, and `psi4` of the cancer cells are those of the
    normal cells. The death rate is `psi3_i / (psi4 + UD + UT)`. One activation `UT`, `UD` holds for all cell types, and
    so does `sigma`. The independent cells gain the part `m1` of the divisions of the dependent cells. The negligible
    interaction `c1` is 0. The capacity of the normal cells is the prostate volume over the volume of a billion cells,
    and the PSA leak rate per million cells becomes `0.3125` per billion. The system has the cells `prostate.N`,
    `prostate.AD`, and `prostate.AI`, and the PSA `prostate.UIP` in the tissue and `prostate.UP` in the serum.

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
    """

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
    def _get_prostate_volume(s: SimpleNamespace) -> Expression:
        """Return the prostate volume in cm³ at the age of the patient.

        The volume is `v1 a^phi / (v2^phi + a^phi) + v3`, with the constants that the normal growth holds.
        """
        age = s.get_value('normal_growth.age') + s.get_value('time') / 8760
        phi = s.get_value('normal_growth.phi')
        size: Expression = s.get_value('normal_growth.v1') * age**phi / (
            s.get_value('normal_growth.v2') ** phi + age**phi
        ) + s.get_value('normal_growth.v3')
        return size

    @staticmethod
    def _get_receptor_growth(s: SimpleNamespace, psi1: Expression, phi1: Expression) -> Expression:
        """Return the growth rate that the activated receptors drive.

        The receptors are activated by DHT and testosterone, whose constants the normal growth holds.
        """
        UD, UT = s.get_value('normal_growth.UD'), s.get_value('normal_growth.UT')
        psi2, phi2 = s.get_value('normal_growth.psi2'), s.get_value('normal_growth.phi2')
        growth: Expression = psi1 * UD**2 / (psi2**2 + UD**2) + phi1 * UT**2 / (phi2**2 + UT**2)
        return growth

    @staticmethod
    def _get_receptor_death(s: SimpleNamespace, psi4: Expression, psi3: Expression) -> Expression:
        """Return the death rate that the activated receptors lower."""
        death: Expression = psi3 / (psi4 + s.get_value('normal_growth.UD') + s.get_value('normal_growth.UT'))
        return death

    def _get_dependent_division(self, s: SimpleNamespace) -> Expression:
        """Return the division of androgen-dependent cells.

        The normal and the cancer cells crowd the division, whose constants the dependent division holds.
        """
        crowding = (
            s.get_value('normal_growth.c1') * s.get_value('prostate.N')
            + s.get_value('prostate.AD')
            + s.get_value('prostate.AI')
        ) / s.get_value('dependent_division.b2')
        growth = self._get_receptor_growth(
            s,
            s.get_value('dependent_division.psi1_d'),
            s.get_value('dependent_division.phi1_d'),
        )
        rate: Expression = growth * s.get_value('prostate.AD') * (1 - crowding)
        return rate

    def _build_system(self) -> System:
        """Return the Jain system of prostate epithelium and cancer, with PSA.

        The normal growth holds the activations, the half saturations of the growth, the crowding `c1`, and the prostate
        volume, the normal death holds `psi4`, and the dependent division its own rates, which the other interactions
        read as `<label>.<name>`.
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
                constants={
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
                    DynamicLaw(
                        target=s.get_value('prostate.N'),
                        rate=self._get_receptor_growth(s, s.get_value('psi1_n'), s.get_value('phi1_n'))
                        * s.get_value('prostate.N')
                        * (
                            1
                            - (
                                s.get_value('prostate.N')
                                + s.get_value('c1') * (s.get_value('prostate.AD') + s.get_value('prostate.AI'))
                            )
                            / (self._get_prostate_volume(s) / s.get_value('Vc'))
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_death',
                target='prostate',
                reactants={'N': 1},
                constants={'psi4': self.psi4, 'psi3_n': self.psi3_n},
                propensity=lambda s: self._get_receptor_death(s, s.get_value('psi4'), s.get_value('psi3_n'))
                * s.get_value('prostate.N'),
            ),
            Interaction(
                'dependent_division',
                constants={'b2': self.b2, 'psi1_d': self.psi1_d, 'phi1_d': self.phi1_d},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('prostate.AD'), rate=self._get_dependent_division(s)),
                ],
            ),
            ReactionInteraction(
                'mutation',
                target='prostate',
                reactants={'AD': 1},
                products={'AI': 1},
                constants={'m1': self.m1},
                propensity=lambda s: s.get_value('m1') * self._get_dependent_division(s),
            ),
            ReactionInteraction(
                'dependent_death',
                target='prostate',
                reactants={'AD': 1},
                constants={'psi3_d': self.psi3_d},
                propensity=lambda s: self._get_receptor_death(
                    s,
                    s.get_value('normal_death.psi4'),
                    s.get_value('psi3_d'),
                )
                * s.get_value('prostate.AD'),
            ),
            Interaction(
                'independent_growth',
                constants={'psi1_i': self.psi1_i, 'phi1_i': self.phi1_i, 'b3': self.b3},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('prostate.AI'),
                        rate=self._get_receptor_growth(
                            s,
                            s.get_value('psi1_i'),
                            s.get_value('phi1_i'),
                        )
                        * s.get_value('prostate.AI')
                        * (
                            1
                            - (
                                s.get_value('normal_growth.c1') * s.get_value('prostate.N')
                                + s.get_value('prostate.AD')
                                + s.get_value('prostate.AI')
                            )
                            / s.get_value('b3')
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'independent_death',
                target='prostate',
                reactants={'AI': 1},
                constants={'psi3_i': self.psi3_i},
                propensity=lambda s: self._get_receptor_death(
                    s,
                    s.get_value('normal_death.psi4'),
                    s.get_value('psi3_i'),
                )
                * s.get_value('prostate.AI'),
            ),
            Interaction(
                'psa_production',
                constants={
                    'sigma': self.sigma,
                    'beta_n': self.beta_n,
                    'beta_d': self.beta_d,
                    'beta_i': self.beta_i,
                },
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('prostate.UIP'),
                        rate=(s.get_value('normal_growth.UT') + s.get_value('normal_growth.UD') + s.get_value('sigma'))
                        * (
                            s.get_value('beta_n') * s.get_value('prostate.N')
                            + s.get_value('beta_d') * s.get_value('prostate.AD')
                            + s.get_value('beta_i') * s.get_value('prostate.AI')
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_leak',
                target='prostate',
                reactants={'UIP': 1},
                products={'UP': 1},
                constants={'du1': self.du1},
                propensity=lambda s: s.get_value('du1')
                * s.get_value('prostate.UIP')
                * s.get_value('prostate.N')
                / (self._get_prostate_volume(s) / s.get_value('normal_growth.Vc')),
            ),
            ReactionInteraction(
                'cancer_leak',
                target='prostate',
                reactants={'UIP': 1},
                products={'UP': 1},
                constants={'gamma_p': self.gamma_p, 'KP': self.KP},
                propensity=lambda s: s.get_value('gamma_p')
                * s.get_value('prostate.UIP')
                * (s.get_value('prostate.AD') + s.get_value('prostate.AI')) ** 2
                / (s.get_value('KP') + s.get_value('prostate.AD') + s.get_value('prostate.AI')),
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
            components=[prostate, *interactions],
        )


SYSTEM = 'prostate_androgen_receptor'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = (
    ProstateAndrogenReceptorSystem(solver=ScipyODESolver(method='LSODA'))
    .prepare()
    .simulate(horizon=np.append(np.arange(157) * 168, 26280), observers=[observer])
)

# %%
# Androgen ablation
# -----------------
# Lowering both activations to 5 nM, as an androgen ablation does, makes the death rate of the dependent cells exceed
# their growth rate, so the cancer should shrink and the serum PSA fall instead of rising.

trajectory = simulation
ablated = (
    ProstateAndrogenReceptorSystem(UT=5.0, UD=5.0, solver=ScipyODESolver(method='LSODA'))
    .prepare()
    .simulate(horizon=np.append(np.arange(157) * 168, 26280))
)
ablation = ablated
years = trajectory.times / 8760
fig, (cells, psa) = plt.subplots(1, 2, figsize=(10, 4))
cells.plot(years, trajectory.get_values('prostate.AD'), label='dependent, normal activation')
cells.plot(years, ablation.get_values('prostate.AD'), label='dependent, ablation')
cells.plot(years, trajectory.get_values('prostate.N'), label='normal epithelium')
cells.set_xlabel('time (years)')
cells.set_ylabel('cells (billions)')
cells.set_title('Ablation shrinks the cancer')
cells.legend()
psa.plot(years, trajectory.get_values('prostate.UP'), label='normal activation')
psa.plot(years, ablation.get_values('prostate.UP'), label='ablation')
psa.set_xlabel('time (years)')
psa.set_ylabel('serum PSA (ng/mL)')
psa.set_title('Serum PSA follows the cancer')
psa.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The normal epithelium without cancer settles at `b1 (1 - d1 / r1)` of the prostate volume of its age.

PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-10, atol=1e-12)


def _run_seeded(system, until, dt, solver=PRECISE):
    """Return the trajectory of a system integrated tightly with a fixed seed."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=solver, random_state=0).prepare().simulate(horizon)


check_system(ProstateAndrogenReceptorSystem(solver=ScipyODESolver(method='LSODA')))
UT = UD = 40.0
run = _run_seeded(ProstateAndrogenReceptorSystem(AD=0.0, AI=0.0, age=100.0), until=1.5e5, dt=5000.0, solver=STIFF)
age = 100.0 + 1.5e5 / 8760
capacity = (18.397 * age**12 / (63.753**12 + age**12) + 28.4) / 5.56
growth = 1.202e-4 * UD**2 / (12.355**2 + UD**2) + 1.281e-4 * UT**2 / (49.587**2 + UT**2)
death = 0.008 / (62.162 + UD + UT)
assert abs(run.get_values('prostate.N')[-1] / (capacity * (1 - death / growth)) - 1) < 1e-3
