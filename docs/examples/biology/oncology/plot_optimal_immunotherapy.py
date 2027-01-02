"""
# Optimal immunotherapy

An oncologist combines adoptive cell therapy and IL-2 injections to minimise the tumour burden plus the cost of both
treatments. Both treatments are given at full strength while the tumour is large, the effector cells expand, and the
tumour is cleared, after which the treatments stop.
"""

# %%
# The example builds `OptimalImmunotherapySystem`, the Kirschner-Panetta system in units of `10^5` cells, with a tumour
# of low antigenicity that escapes the immune response when untreated. Its tuned Pontryagin solver solves the problem on
# 1001 nodes over 50 days, fine enough for the fast decay of IL-2. The default blueprint shows the cells, IL-2, and both
# treatments in one time series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import MichaelisMentenInteraction
from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.utils import final, integral
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, OptimalControlSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

MAX_DOSE = 1.0


OPTIMAL_IMMUNOTHERAPY_SOLVER = OptimalControlSolver(method='pontryagin', method_params={'nodes': 1001})


class OptimalImmunotherapyElement(Element):
    """Effector and tumour cells and IL-2 under adoptive therapy and IL-2 injection.

    The rates of both therapies are bounded.

    The Kirschner-Panetta system in scaled units, with the effector and tumour cells in units of `10^5` and IL-2 in
    units of `2 10^7`, follows `x' = alpha_a y - d1 x + a1 u1 + rho1 x z / (1 + z)` for the effector cells,
    `y' = r1 y (1 - b y) - c1 x y / (1 + y)` for the tumour, and `z' = a2 u2 + rho2 x y / (alpha3 + y) - du z` for
    IL-2. The adoptive therapy `u1` and the IL-2 injection `u2` are control inputs between 0 and 1, and the oncologist
    minimises `∫ (y + w1 u1^2 / 2 + w2 u2^2 / 2) dt + y(T)`.

    The element holds the states and the values `u1` and `u2` and has no laws of its own. The interactions of
    `OptimalImmunotherapySystem` hold the constants.

    Args:
        label:
            The label of the tumour site.

        x:
            The initial effector cells.

        y:
            The initial tumour cells.

        z:
            The initial IL-2 concentration.

        u1:
            The adoptive therapy rate, a control input.

        u2:
            The IL-2 injection rate, a control input.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        y: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        z: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        u1: Annotated[float, RealSet.closed(0.0, MAX_DOSE)] = 0.0,
        u2: Annotated[float, RealSet.closed(0.0, MAX_DOSE)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z
        self.u1 = u1
        self.u2 = u2


def _get_immune_ratio(s: SimpleNamespace) -> Expression:
    """Return the effector cells per tumour cell, `x / (y + 1)` in the scaled units."""
    site = s.site
    ratio: Expression = site.x / (site.y + 1)
    return ratio


class OptimalImmunotherapySystem(BaseSystem):
    """A tumour under the adoptive therapy and IL-2 injection that minimise it.

    The therapies minimise its burden and their cost.

    Run with an optimal control solver, the therapies are strongest while the tumour is large, the effector cells
    expand, and the tumour shrinks. The system has the effector cells `site.x`, the tumour `site.y`, IL-2 `site.z`, the
    therapies `site.u1` and `site.u2`, and the observable `immune_ratio`.

    Args:
        x:
            The initial effector cells, in units of `10^5`.

        y:
            The initial tumour cells, in units of `10^5`.

        alpha_a:
            The antigenicity of the tumour.

        w1:
            The weight of the squared adoptive therapy rate in the cost.

        w2:
            The weight of the squared IL-2 injection rate in the cost.

        d1:
            The death rate of effector cells.

        rho1:
            The proliferation rate of effector cells stimulated by IL-2.

        r1:
            The growth rate of the tumour.

        b:
            The inverse carrying capacity of the tumour.

        c1:
            The kill rate of tumour cells by effector cells.

        rho2:
            The IL-2 production rate by effector-tumour encounters.

        alpha3:
            The tumour at half the IL-2 production.

        du:
            The loss rate of IL-2.

        a1:
            The effector cells per unit of adoptive therapy.

        a2:
            The IL-2 per unit of IL-2 injection.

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
        - Kirschner and Panetta 1998
    """

    _topics = ('optimal control', 'immunotherapy', 'adoptive therapy', 'IL-2', 'pontryagin', 'ode')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 1.0,
        alpha_a: float = 0.005,
        w1: float = 1.0,
        w2: float = 1.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.03,
        rho1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1245,
        r1: Annotated[float, RealSet.open(0, oo)] = 0.18,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        rho2: Annotated[float, RealSet.closed_open(0, oo)] = 0.025,
        alpha3: Annotated[float, RealSet.open(0, oo)] = 0.01,
        du: Annotated[float, RealSet.open(0, oo)] = 10.0,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 3.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('immune_ratio', _get_immune_ratio),),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = OPTIMAL_IMMUNOTHERAPY_SOLVER,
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
        self.x = x
        self.y = y
        self.alpha_a = alpha_a
        self.w1 = w1
        self.w2 = w2
        self.d1 = d1
        self.rho1 = rho1
        self.r1 = r1
        self.b = b
        self.c1 = c1
        self.rho2 = rho2
        self.alpha3 = alpha3
        self.du = du
        self.a1 = a1
        self.a2 = a2

    @staticmethod
    def _get_immunotherapy_cost(s: SimpleNamespace) -> Expression:
        """Return the running cost of the immunotherapy.

        It sums the tumour and the squared doses of both therapies.
        """
        site = s.get_value('site')
        cost: Expression = site.y + s.get_value('w1') * site.u1**2 / 2 + s.get_value('w2') * site.u2**2 / 2
        return cost

    @staticmethod
    def _get_tumour_site(s: SimpleNamespace) -> Expression:
        """Return the tumour cells left at the end of the immunotherapy, `y(T)`."""
        tumour: Expression = s.get_value('site.y')
        return tumour

    def _build_system(self) -> System:
        """Return the system of a tumour under the adoptive therapy and IL-2 injection."""
        site = OptimalImmunotherapyElement('site', x=self.x, y=self.y)
        interactions = [
            Interaction(
                'stimulation',
                constants={'alpha_a': self.alpha_a},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.x'), rate=s.get_value('alpha_a') * s.get_value('site.y')),
                ],
            ),
            ReactionInteraction(
                'effector_death',
                target='site',
                reactants={'x': 1},
                k=self.d1,
            ),
            DosingInteraction(
                'adoptive_therapy',
                target='site',
                state='x',
                constants={'a1': self.a1},
                dose=lambda s: s.get_value('a1') * s.get_value('site.u1'),
            ),
            MichaelisMentenInteraction(
                'effector_proliferation',
                target='site',
                products={'x': 1},
                substrate='z',
                vmax=self.rho1,
                km=1.0,
                modifiers={'x': 1},
            ),
            Interaction(
                'tumour_growth',
                constants={'r1': self.r1, 'b': self.b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.y'),
                        rate=s.get_value('r1') * s.get_value('site.y') * (1 - s.get_value('b') * s.get_value('site.y')),
                    ),
                ],
            ),
            MichaelisMentenInteraction(
                'kill',
                target='site',
                reactants={'y': 1},
                substrate='y',
                vmax=self.c1,
                km=1.0,
                modifiers={'x': 1},
            ),
            DosingInteraction(
                'il2_injection',
                target='site',
                state='z',
                constants={'a2': self.a2},
                dose=lambda s: s.get_value('a2') * s.get_value('site.u2'),
            ),
            MichaelisMentenInteraction(
                'il2_production',
                target='site',
                products={'z': 1},
                substrate='y',
                vmax=self.rho2,
                km=self.alpha3,
                modifiers={'x': 1},
            ),
            ReactionInteraction(
                'il2_loss',
                target='site',
                reactants={'z': 1},
                k=self.du,
            ),
        ]
        cost = Interaction(
            'cost',
            constants={'w1': self.w1, 'w2': self.w2},
            laws=lambda s: [
                StaticLaw(
                    objective=integral(self._get_immunotherapy_cost(s)) + final(self._get_tumour_site(s)),
                    over=[s.get_value('site.u1'), s.get_value('site.u2')],
                ),
            ],
        )
        return System(
            self.label,
            components=[site, *interactions, cost],
        )


SYSTEM = 'optimal_immunotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = OptimalImmunotherapySystem().prepare().simulate(horizon=np.arange(101) * 0.5, observers=[observer])

# %%
# Treated against untreated
# -------------------------
# With prohibitive weights on both treatments, the optimal treatment is nearly none and the tumour grows at nearly its
# intrinsic rate 0.18 per day. With the optimal treatments the tumour should fall by orders of magnitude within weeks.

free = OptimalImmunotherapySystem(w1=1e6, w2=1e6).prepare().simulate(horizon=np.arange(101) * 0.5)
fig, (tumour, doses) = plt.subplots(1, 2, figsize=(10, 4))
tumour.semilogy(free.times, free.get_values('site.y'), label='untreated')
tumour.semilogy(trajectory.times, trajectory.get_values('site.y') + 1e-9, label='optimal treatment')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells y (10^5)')
tumour.set_title('The treatment clears the tumour')
tumour.legend()
doses.plot(trajectory.times, trajectory.get_values('site.u1'), label='adoptive therapy u1')
doses.plot(trajectory.times, trajectory.get_values('site.u2'), label='IL-2 injection u2')
doses.set_xlabel('time (days)')
doses.set_title('Treat hard while the tumour is large')
doses.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The optimal adoptive therapy and IL-2 start at the largest dose and clear the tumour, which grows without them.

check_system(OptimalImmunotherapySystem())
treated = OptimalImmunotherapySystem().prepare().simulate(horizon=np.arange(101) * 0.5)
assert treated.get_values('site.y')[-1] < 0.01
assert abs(treated.get_values('site.u1')[0] - 1.0) < 1e-6
untreated = OptimalImmunotherapySystem(w1=1e6, w2=1e6).prepare().simulate(horizon=20.0)
assert untreated.get_values('site.y')[-1] > 1.0
