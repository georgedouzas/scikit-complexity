"""
# Anti-PD-1 checkpoint inhibition

At the low anti-PD-1 infusion of the book of Padmanabhan, Meskin, and Al Moustafa (2021), PD-1-PD-L1 binding keeps the T
cells low, and the tumour falls at first and then grows back toward its capacity.
"""

# %%
# The example builds `AntiPD1CheckpointSystem` with the book's continuous infusion of `10^-10` g/cm³ per day and runs
# for 150 days. The observer saves every frame with the default blueprint, whose primary view is the time series of the
# T cells, the tumour, and the drug.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hill, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

STIFF_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


class CheckpointTumourElement(Element):
    """Activated T cells, tumour cells, and an anti-PD-1 drug.

    The drug frees T cells from PD-1-PD-L1 inhibition.

    The T cells follow `dE/dt = (r1 ENC C1 / (C1_50 + C1) + r2 E C2 / (C2_50 + C2)) / (1 + UPP / psi_pp) - d1 E`, with
    the cytokines at their steady states `C1 = C1_ss` and `C2 = C2_ss`, the tumour
    `dA/dt = r3 A (1 - b A) - a_rho A E`, and the drug `dUAP/dt = u_ap - a_rl UFP1 UAP - du2 UAP`. Free PD-1 is
    `UFP1 = max(rho_r - du1 UAP, 0) E`, free PD-L1 `UFL1 = sigma_l (E + c_l A)`, and the complex
    `UPP = sigma UFP1 UFL1`.

    The element holds the states and has no laws of its own. The interactions of `AntiPD1CheckpointSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour site.

        E:
            The initial activated T cells.

        A:
            The initial tumour cells.

        UAP:
            The initial drug concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.006,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.3968,
        UAP: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.A = A
        self.UAP = UAP


class AntiPD1CheckpointSystem(BaseSystem):
    """Activated T cells, a tumour, and an anti-PD-1 drug.

    The drug frees the T cells from checkpoint inhibition.

    The PD-1-PD-L1 complex inhibits the activation and proliferation of T cells, and the drug lowers the free PD-1 on T
    cells. The cytokines are at their steady states, as in the book. The book gives neither the naive T cells `ENC` nor
    the association ratio `sigma`, which are set so that the T cells settle below the level that controls the tumour.
    The ranged constants take the low ends of the book's ranges, and the drug is the book's continuous infusion of
    `10^-10` per day. A larger infusion frees more T cells and lowers the tumour. The book's free PD-1 `(rho_r - du1
    UAP) E` turns negative once the drug exceeds `rho_r / du1`, and it is held at 0 there. With all PD-1 blocked nothing
    limits the T cells, which grow without bound and clear the tumour. Cells and the drug are in g/cm³ and time in days.
    The system has the T cells `site.E`, the tumour `site.A`, and the drug `site.UAP`.

    Args:
        E:
            The initial activated T cells.

        A:
            The initial tumour cells.

        u_ap:
            The infusion rate of the drug, 0 for no treatment.

        sigma:
            The ratio of association to dissociation of PD-1 and PD-L1.

        ENC:
            The naive T cells.

        r3:
            The growth rate of the tumour.

        b:
            The inverse carrying capacity of the tumour.

        c_l:
            The expression of PD-L1 on tumour cells relative to T cells.

        r1:
            The activation rate of naive T cells by IL-12.

        r2:
            The proliferation rate of T cells by IL-2.

        C1_50:
            The IL-12 at half activation.

        C2_50:
            The IL-2 at half proliferation.

        C1_ss:
            The steady IL-12 concentration.

        C2_ss:
            The steady IL-2 concentration.

        psi_pp:
            The PD-1-PD-L1 complex at half inhibition.

        d1:
            The death rate of T cells.

        a_rho:
            The kill rate of tumour cells by T cells.

        a_rl:
            The blocking rate of PD-1 by the drug.

        rho_r:
            The expression of PD-1 on T cells.

        du1:
            The depletion of PD-1 per unit of drug.

        du2:
            The degradation rate of the drug.

        sigma_l:
            The expression of PD-L1 on T cells.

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
        - Nikolopoulou et al. 2018
    """

    _topics = ('immunotherapy', 'ode', 'checkpoint inhibitor', 'PD-1', 'dosing')

    def __init__(
        self,
        *,
        E: float = 0.006,
        A: float = 0.3968,
        u_ap: float = 1e-10,
        sigma: float = 5.0,
        ENC: float = 0.0001,
        r3: float = 0.18,
        b: float = 1 / 0.8,
        c_l: float = 1.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 8.81,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        C1_50: Annotated[float, RealSet.open(0, oo)] = 1.5e-10,
        C2_50: Annotated[float, RealSet.open(0, oo)] = 2.37e-11,
        C1_ss: Annotated[float, RealSet.closed_open(0, oo)] = 1.5e-10,
        C2_ss: Annotated[float, RealSet.closed_open(0, oo)] = 2.37e-11,
        psi_pp: Annotated[float, RealSet.open(0, oo)] = 1.365e-18,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        a_rho: Annotated[float, RealSet.closed_open(0, oo)] = 57.5,
        a_rl: Annotated[float, RealSet.closed_open(0, oo)] = 4908500.0,
        rho_r: Annotated[float, RealSet.closed_open(0, oo)] = 3.19e-07,
        du1: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        du2: Annotated[float, RealSet.open(0, oo)] = 0.033,
        sigma_l: Annotated[float, RealSet.closed_open(0, oo)] = 3.56e-07,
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
        self.u_ap = u_ap
        self.sigma = sigma
        self.ENC = ENC
        self.r3 = r3
        self.b = b
        self.c_l = c_l
        self.r1 = r1
        self.r2 = r2
        self.C1_50 = C1_50
        self.C2_50 = C2_50
        self.C1_ss = C1_ss
        self.C2_ss = C2_ss
        self.psi_pp = psi_pp
        self.d1 = d1
        self.a_rho = a_rho
        self.a_rl = a_rl
        self.rho_r = rho_r
        self.du1 = du1
        self.du2 = du2
        self.sigma_l = sigma_l

    def _build_system(self) -> System:
        """Return the system of activated T cells.

        The activation holds the receptor density `rho_r` and its fall `du1` with the drug, which the binding reads as
        `activation.<name>`.
        """
        site = CheckpointTumourElement(
            'site',
            E=self.E,
            A=self.A,
        )

        def free_receptor(s: SimpleNamespace) -> Expression:
            """Return the free PD-1 on the T cells, with the receptor constants that the activation holds.

            The drug lowers it.
            """
            expression = s.get_value('activation.rho_r') - s.get_value('activation.du1') * s.get_value('site.UAP')
            receptor: Expression = where(expression > 0, expression, 0) * s.get_value('site.E')
            return receptor

        interactions = [
            Interaction(
                'activation',
                constants={
                    'r1': self.r1,
                    'ENC': self.ENC,
                    'C1_ss': self.C1_ss,
                    'C1_50': self.C1_50,
                    'r2': self.r2,
                    'C2_ss': self.C2_ss,
                    'C2_50': self.C2_50,
                    'sigma': self.sigma,
                    'sigma_l': self.sigma_l,
                    'c_l': self.c_l,
                    'psi_pp': self.psi_pp,
                    'rho_r': self.rho_r,
                    'du1': self.du1,
                },
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E'),
                        rate=(
                            s.get_value('r1') * s.get_value('ENC') * hill(s.get_value('C1_ss'), s.get_value('C1_50'))
                            + s.get_value('r2')
                            * s.get_value('site.E')
                            * hill(s.get_value('C2_ss'), s.get_value('C2_50'))
                        )
                        / (
                            1
                            + s.get_value('sigma')
                            * free_receptor(s)
                            * s.get_value('sigma_l')
                            * (s.get_value('site.E') + s.get_value('c_l') * s.get_value('site.A'))
                            / s.get_value('psi_pp')
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'effector_death',
                target='site',
                reactants={'E': 1},
                k=self.d1,
            ),
            Interaction(
                'tumour_growth',
                constants={'r3': self.r3, 'b': self.b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.A'),
                        rate=s.get_value('r3') * s.get_value('site.A') * (1 - s.get_value('b') * s.get_value('site.A')),
                    ),
                ],
            ),
            ReactionInteraction(
                'kill',
                target='site',
                reactants={'A': 1},
                modifiers={'E': 1},
                constants={'a_rho': self.a_rho},
                propensity=lambda s: s.get_value('a_rho') * s.get_value('site.A') * s.get_value('site.E'),
            ),
            DosingInteraction('infusion', target='site', state='UAP', dose=self.u_ap),
            ReactionInteraction(
                'binding',
                target='site',
                reactants={'UAP': 1},
                modifiers={'E': 1},
                constants={'a_rl': self.a_rl},
                propensity=lambda s: s.get_value('a_rl') * free_receptor(s) * s.get_value('site.UAP'),
            ),
            ReactionInteraction(
                'clearance',
                target='site',
                reactants={'UAP': 1},
                k=self.du2,
            ),
        ]
        return System(self.label, components=[site, *interactions], solver=STIFF_SOLVER)


SYSTEM = 'anti_pd1_checkpoint'

solver = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    AntiPD1CheckpointSystem()
    .set_params(solver=solver)
    .prepare()
    .simulate(horizon=np.arange(151.0), observers=[observer])
)

# %%
# Dose response
# -------------
# Without the drug the T cells decay to a low level and the tumour grows toward its capacity. A tenfold larger infusion
# should leave more T cells and a smaller tumour. At twenty times the book's infusion the drug blocks all PD-1, and the
# T cells should grow without bound and clear the tumour.

runs = {
    dose: AntiPD1CheckpointSystem(u_ap=dose).set_params(solver=solver).prepare().simulate(horizon=np.arange(151.0))
    for dose in (0.0, 1e-9, 2e-9)
}
runs[1e-10] = trajectory
fig, (tumour, t_cells) = plt.subplots(1, 2, figsize=(10, 4))
for dose, run in sorted(runs.items()):
    tumour.plot(run.times, run.get_values('site.A'), label=f'u = {dose:g}')
    t_cells.semilogy(run.times, run.get_values('site.E'), label=f'u = {dose:g}')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour (g/cm³)')
tumour.set_title('More drug, smaller tumour')
tumour.legend()
t_cells.set_xlabel('time (days)')
t_cells.set_ylabel('activated T cells (g/cm³)')
t_cells.set_title('More drug, more T cells')
t_cells.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# Larger anti-PD-1 infusions leave more T cells and a smaller tumour.


def _run(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF_SOLVER).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(AntiPD1CheckpointSystem(solver=solver))
runs = [_run(AntiPD1CheckpointSystem(u_ap=dose), until=150.0, dt=1.0) for dose in (0.0, 1e-10, 1e-9)]
t_cells = [run.get_values('site.E')[-1] for run in runs]
tumours = [run.get_values('site.A')[-1] for run in runs]
assert t_cells[0] < t_cells[1] < t_cells[2]
assert tumours[0] > tumours[1] > tumours[2]
