"""
# siRNA against TGF-beta

The tumour secretes TGF-beta, which blinds the immune system, and escapes to its carrying capacity of nearly two
billion cells within weeks.
"""

# %%
# The example builds `SirnaTGFBetaSystem` with the constants of the book of Padmanabhan, Meskin, and Al Moustafa
# (2021), a thousand effector and tumour cells, and no siRNA, and runs for 200 days. The observer saves every frame with
# the default blueprint, whose primary view is the time series of the cells, the cytokines, and the siRNA.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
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


class SirnaTgfBetaElement(Element):
    """Effector cells, tumour cells, IL-2, TGF-beta, and siRNA.

    The siRNA silences the production of TGF-beta.

    The system extends Kirschner and Panetta. TGF-beta lowers the recruitment and the IL-2 driven proliferation of
    effector cells and the production of IL-2, and raises the growth of the tumour. The siRNA, infused at the rate
    `u`, divides the production of TGF-beta by `1 + psi G^gamma3`.

    The element holds the states and has no laws of its own. The interactions of `SirnaTGFBetaSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour site.

        E:
            The initial number of effector cells.

        A:
            The initial number of tumour cells.

        C1:
            The initial concentration of IL-2.

        C2:
            The initial concentration of TGF-beta.

        G:
            The initial amount of siRNA.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        C1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        G: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.A = A
        self.C1 = C1
        self.C2 = C2
        self.G = G


class SirnaTGFBetaSystem(BaseSystem):
    """The Kirschner-Panetta system with TGF-beta and siRNA.

    TGF-beta lets the tumour evade the immune system.

    TGF-beta lowers the recruitment of effector cells by `1 + gamma1 C2` and the production of IL-2, and raises the
    growth of the tumour. Without TGF-beta, `rho4 = 0`, the effector cells hold the tumour near `1e4` cells. With the
    book's production of TGF-beta the tumour escapes to its carrying capacity, and a large enough infusion of siRNA
    clears it. Cells are counts, the cytokines are in pg/ml, and time is in days. The other constants are those of the
    book's table. Three decisions fill gaps in the book: the decay of IL-2 is `d2 C1`, where the book prints `d2 E`. The
    production of TGF-beta is `rho4 A^2 / (mu^2 + (1 + psi G^gamma3) A^2)`. The book gives no values for `psi`,
    `gamma3`, or `u`, so `psi = gamma3 = 1` and `G` is in units where the infusion `u` is the dose. The system has the
    effector cells `site.E`, the tumour cells `site.A`, IL-2 `site.C1`, TGF-beta `site.C2`, and the siRNA `site.G`.

    Args:
        E:
            The initial number of effector cells.

        A:
            The initial number of tumour cells.

        alpha:
            The antigenicity of the tumour, per day.

        rho4:
            The largest production rate of TGF-beta, in pg/ml per day.

        psi:
            The fraction of the siRNA bound to the mRNA.

        gamma3:
            The exponent of the suppression of the mRNA by the siRNA.

        u:
            The infusion rate of siRNA, per day.

        du:
            The decay rate of siRNA, per day.

        gamma1:
            The inhibition of the recruitment of effector cells by TGF-beta.

        d1:
            The death rate of effector cells.

        g1:
            The half-saturation constant of the proliferation of effector cells by IL-2.

        rho1:
            The proliferation rate of effector cells without TGF-beta.

        rmax:
            The largest inhibition of that proliferation by TGF-beta.

        g2:
            The half-saturation constant of that inhibition.

        r1:
            The growth rate of tumour cells.

        b:
            The reciprocal carrying capacity of tumour cells.

        a1:
            The kill rate of tumour cells by effector cells.

        g3:
            The half-saturation constant of the kill.

        rho2:
            The largest growth of tumour cells that TGF-beta adds.

        g4:
            The half-saturation constant of that growth.

        rho3:
            The production rate of IL-2.

        g5:
            The half-saturation constant of the production of IL-2.

        gamma2:
            The inhibition of the production of IL-2 by TGF-beta.

        d2:
            The decay rate of IL-2.

        mu:
            The number of tumour cells at which the production of TGF-beta rises.

        d3:
            The decay rate of TGF-beta.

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
        - Arciero, Jackson, and Kirschner 2004
    """

    _topics = ('gene therapy', 'immunotherapy', 'cytokines', 'ode')

    def __init__(
        self,
        *,
        E: float = 1000.0,
        A: float = 1000.0,
        alpha: float = 0.035,
        rho4: float = 300000000.0,
        psi: float = 1.0,
        gamma3: float = 1.0,
        u: float = 0.0,
        du: float = 0.66,
        gamma1: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.03,
        g1: Annotated[float, RealSet.open(0, oo)] = 20000000.0,
        rho1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1245,
        rmax: Annotated[float, RealSet.closed_open(0, oo)] = 0.1121,
        g2: Annotated[float, RealSet.open(0, oo)] = 2000000.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.18,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 1e-09,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        g3: Annotated[float, RealSet.open(0, oo)] = 100000.0,
        rho2: Annotated[float, RealSet.closed_open(0, oo)] = 0.27,
        g4: Annotated[float, RealSet.open(0, oo)] = 20000000.0,
        rho3: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        g5: Annotated[float, RealSet.open(0, oo)] = 1000.0,
        gamma2: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        mu: Annotated[float, RealSet.open(0, oo)] = 1000000.0,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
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
        self.alpha = alpha
        self.rho4 = rho4
        self.psi = psi
        self.gamma3 = gamma3
        self.u = u
        self.du = du
        self.gamma1 = gamma1
        self.d1 = d1
        self.g1 = g1
        self.rho1 = rho1
        self.rmax = rmax
        self.g2 = g2
        self.r1 = r1
        self.b = b
        self.a1 = a1
        self.g3 = g3
        self.rho2 = rho2
        self.g4 = g4
        self.rho3 = rho3
        self.g5 = g5
        self.gamma2 = gamma2
        self.d2 = d2
        self.mu = mu
        self.d3 = d3

    def _build_system(self) -> System:
        """Return the system of the Kirschner-Panetta system with TGF-beta."""
        site = SirnaTgfBetaElement(
            'site',
            E=self.E,
            A=self.A,
        )
        interactions = [
            Interaction(
                'stimulation',
                roles={'target': 'site'},
                constants={'alpha': self.alpha, 'gamma1': self.gamma1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E'),
                        rate=s.get_value('alpha')
                        * s.get_value('site.A')
                        / (1 + s.get_value('gamma1') * s.get_value('site.C2')),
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
                'effector_proliferation',
                roles={'target': 'site'},
                constants={'g1': self.g1, 'rho1': self.rho1, 'rmax': self.rmax, 'g2': self.g2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E'),
                        rate=s.get_value('site.E')
                        * s.get_value('site.C1')
                        / (s.get_value('g1') + s.get_value('site.C1'))
                        * (
                            s.get_value('rho1')
                            - s.get_value('rmax')
                            * s.get_value('site.C2')
                            / (s.get_value('g2') + s.get_value('site.C2'))
                        ),
                    ),
                ],
            ),
            Interaction(
                'tumour_growth',
                roles={'target': 'site'},
                constants={'r1': self.r1, 'b': self.b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.A'),
                        rate=s.get_value('r1') * s.get_value('site.A') * (1 - s.get_value('b') * s.get_value('site.A')),
                    ),
                ],
            ),
            MichaelisMentenInteraction(
                'kill',
                target='site',
                reactants={'A': 1},
                substrate='A',
                vmax=self.a1,
                km=self.g3,
                modifiers={'E': 1},
            ),
            MichaelisMentenInteraction(
                'stimulated_growth',
                target='site',
                products={'A': 1},
                substrate='C2',
                vmax=self.rho2,
                km=self.g4,
                modifiers={'A': 1},
            ),
            Interaction(
                'il2_production',
                roles={'target': 'site'},
                constants={'rho3': self.rho3, 'g5': self.g5, 'gamma2': self.gamma2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.C1'),
                        rate=s.get_value('rho3')
                        * s.get_value('site.E')
                        * s.get_value('site.A')
                        / (
                            (s.get_value('g5') + s.get_value('site.A'))
                            * (1 + s.get_value('gamma2') * s.get_value('site.C2'))
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'il2_loss',
                target='site',
                reactants={'C1': 1},
                k=self.d2,
            ),
            Interaction(
                'tgf_beta_production',
                roles={'target': 'site'},
                constants={'rho4': self.rho4, 'mu': self.mu, 'psi': self.psi, 'gamma3': self.gamma3},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.C2'),
                        rate=s.get_value('rho4')
                        * s.get_value('site.A') ** 2
                        / (
                            s.get_value('mu') ** 2
                            + (1 + s.get_value('psi') * s.get_value('site.G') ** s.get_value('gamma3'))
                            * s.get_value('site.A') ** 2
                        ),
                    ),
                ],
            ),
            ReactionInteraction(
                'tgf_beta_loss',
                target='site',
                reactants={'C2': 1},
                k=self.d3,
            ),
            DosingInteraction('sirna_dosing', target='site', state='G', dose=self.u),
            ReactionInteraction(
                'sirna_loss',
                target='site',
                reactants={'G': 1},
                k=self.du,
            ),
        ]
        return System(self.label, components=[site, *interactions])


SYSTEM = 'sirna_tgf_beta'

system = SirnaTGFBetaSystem().prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201.0))

# %%
# Immune escape and its reversal
# ------------------------------
# Without TGF-beta the effector cells hold the tumour near ten thousand cells. With TGF-beta it escapes, and siRNA
# infused at growing rates lowers the TGF-beta it makes. The tumour should fall as the dose grows, and the largest dose
# should clear it.

solver = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
arms = {
    'no TGF-beta': SirnaTGFBetaSystem(rho4=0.0).prepare().system_,
    'TGF-beta, no siRNA': system,
    'siRNA 1e6 per day': SirnaTGFBetaSystem(u=1e6).prepare().system_,
    'siRNA 1e8 per day': SirnaTGFBetaSystem(u=1e8).prepare().system_,
}
fig, (tumour, cytokine) = plt.subplots(1, 2, figsize=(10, 4))
for name, arm in arms.items():
    trajectory = arm.set_params(solver=solver).prepare().simulate(horizon=np.arange(201.0))
    tumour.semilogy(trajectory.times, trajectory.get_values('site.A').clip(1.0), label=name)
    cytokine.semilogy(trajectory.times, trajectory.get_values('site.C2').clip(1e-3), label=name)
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells')
tumour.set_title('TGF-beta lets the tumour escape')
tumour.legend()
cytokine.set_xlabel('time (days)')
cytokine.set_ylabel('TGF-beta (pg/ml)')
cytokine.set_title('siRNA lowers TGF-beta')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The immune system holds the tumour without TGF-beta, TGF-beta
# lets it escape, and siRNA clears it.

check_system(SirnaTGFBetaSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


STIFF = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


def _run_optional_solver(system, until, dt, solver=None):
    """Return the trajectory of a system with a fixed seed, with its tuned solver unless one is given."""
    system = system if solver is None else system.set_params(solver=solver)
    if 'random_state' in system.get_params(deep=False) and system.get_params(deep=False)['random_state'] is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_frames(until, dt))


without = _run_optional_solver(SirnaTGFBetaSystem(rho4=0.0), until=200.0, dt=1.0, solver=STIFF)
escaped = _run_optional_solver(SirnaTGFBetaSystem(), until=200.0, dt=1.0, solver=STIFF)
treated = _run_optional_solver(SirnaTGFBetaSystem(u=1e8), until=200.0, dt=1.0, solver=STIFF)
assert without.get_values('site.A').max() < 1e5
assert escaped.get_values('site.A')[-1] > 1e9
assert treated.get_values('site.A')[-1] < 1.0
