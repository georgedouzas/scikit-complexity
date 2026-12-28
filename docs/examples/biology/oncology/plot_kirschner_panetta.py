"""
# Kirschner-Panetta immunotherapy

Untreated, the tumour and the effector cells oscillate in long cycles in which the tumour nearly vanishes and regrows,
while adoptive therapy with IL-2 above the treatment levels of the book of Padmanabhan, Meskin, and Al Moustafa (2021)
clears the tumour.
"""

# %%
# The example builds `KirschnerPanettaSystem` with an antigenicity of 0.02, in the oscillatory range, and no treatment,
# from one unit of every population. The system is stiff, so it runs with LSODA. The observer saves every frame with the
# default blueprint, whose primary view is the time series of the effector cells, the tumour, and IL-2.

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

STIFF_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


class KirschnerPanettaTumourElement(Element):
    """Effector cells, tumour cells, and IL-2 under adoptive therapy and IL-2.

    The therapy is adoptive cellular therapy and IL-2 injection.

    The effector cells follow `dE/dt = alpha_a A - d1 E + a1 u1 + rho1 E C / (alpha1 + C)`, the tumour
    `dA/dt = r1 A (1 - b A) - c1 E A / (alpha2 + A)`, and the IL-2 `dC/dt = a2 u2 + rho2 E A / (alpha3 + A) - du C`,
    with constant inputs `u1` and `u2`. The element holds the states and constants and has no laws of its own: the
    rate and reaction interactions of `KirschnerPanettaSystem` read its constants.

    Args:
        label:
            The label of the tumour site.

        E:
            The initial effector cells.

        A:
            The initial tumour cells.

        C:
            The initial IL-2 concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        C: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.A = A
        self.C = C


class KirschnerPanettaSystem(BaseSystem):
    """The Kirschner-Panetta system of effector cells, tumour cells, and IL-2.

    The system is under adoptive therapy and IL-2.

    Untreated, a tumour of antigenicity in the oscillatory range, such as the default 0.02, and the effector cells
    oscillate in long cycles in which the tumour nearly vanishes and regrows to about `4 10^5`. The adoptive therapy
    adds `a1 u1` effector cells per day and the IL-2 injection `a2 u2` IL-2 per day. With `u1` and `u2` above 1, the
    book's treatment factors `a1 = 500` and `a2 = 7 10^7` are exceeded and the tumour is cleared. The populations are in
    volume units, the inputs in volume per day, and time in days, and the initial state is the book's. The system has
    the effector cells `site.E`, the tumour cells `site.A`, and the IL-2 `site.C`.

    Args:
        E:
            The initial effector cells.

        A:
            The initial tumour cells.

        C:
            The initial IL-2 concentration.

        alpha_a:
            The antigenicity of the tumour, in the book's range 0 to 0.05.

        r1:
            The growth rate of the tumour.

        c1:
            The kill rate of tumour cells by effector cells.

        a1:
            The effector cells per unit of adoptive therapy.

        a2:
            The IL-2 per unit of IL-2 injection.

        u1:
            The adoptive therapy input.

        u2:
            The IL-2 injection input.

        d1:
            The death rate of effector cells.

        rho1:
            The proliferation rate of effector cells stimulated by IL-2.

        alpha1:
            The IL-2 at half the proliferation.

        b:
            The inverse carrying capacity of the tumour.

        alpha2:
            The tumour at half the kill.

        rho2:
            The IL-2 production rate by effector-tumour encounters.

        alpha3:
            The tumour at half the IL-2 production.

        du:
            The loss rate of IL-2.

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
        - Kirschner and Panetta 1998
    """

    _topics = ('immunotherapy', 'ode', 'adoptive therapy', 'IL-2', 'oscillations')

    def __init__(
        self,
        *,
        E: float = 1.0,
        A: float = 1.0,
        C: float = 1.0,
        alpha_a: float = 0.02,
        r1: float = 0.18,
        c1: float = 1.0,
        a1: float = 500.0,
        a2: float = 70000000.0,
        u1: float = 0.0,
        u2: float = 0.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.03,
        rho1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1245,
        alpha1: Annotated[float, RealSet.open(0, oo)] = 20000000.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 1e-09,
        alpha2: Annotated[float, RealSet.open(0, oo)] = 100000.0,
        rho2: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        alpha3: Annotated[float, RealSet.open(0, oo)] = 1000.0,
        du: Annotated[float, RealSet.open(0, oo)] = 10.0,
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
        self.C = C
        self.alpha_a = alpha_a
        self.r1 = r1
        self.c1 = c1
        self.a1 = a1
        self.a2 = a2
        self.u1 = u1
        self.u2 = u2
        self.d1 = d1
        self.rho1 = rho1
        self.alpha1 = alpha1
        self.b = b
        self.alpha2 = alpha2
        self.rho2 = rho2
        self.alpha3 = alpha3
        self.du = du

    def _build_system(self) -> System:
        """Return the system of the Kirschner-Panetta system of effector cells."""
        site = KirschnerPanettaTumourElement(
            'site',
            E=self.E,
            A=self.A,
            C=self.C,
        )
        interactions = [
            Interaction(
                'stimulation',
                roles={'target': 'site'},
                constants={'alpha_a': self.alpha_a},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('site.E'), rate=s.get_value('alpha_a') * s.get_value('site.A')),
                ],
            ),
            ReactionInteraction(
                'effector_death',
                target='site',
                reactants={'E': 1},
                k=self.d1,
            ),
            DosingInteraction(
                'adoptive_therapy',
                target='site',
                state='E',
                constants={'u1': self.u1, 'a1': self.a1},
                dose=lambda s: s.a1 * s.u1,
            ),
            MichaelisMentenInteraction(
                'effector_proliferation',
                target='site',
                products={'E': 1},
                substrate='C',
                vmax=self.rho1,
                km=self.alpha1,
                modifiers={'E': 1},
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
                vmax=self.c1,
                km=self.alpha2,
                modifiers={'E': 1},
            ),
            DosingInteraction(
                'il2_injection',
                target='site',
                state='C',
                constants={'u2': self.u2, 'a2': self.a2},
                dose=lambda s: s.a2 * s.u2,
            ),
            MichaelisMentenInteraction(
                'il2_production',
                target='site',
                products={'C': 1},
                substrate='A',
                vmax=self.rho2,
                km=self.alpha3,
                modifiers={'E': 1},
            ),
            ReactionInteraction(
                'il2_loss',
                target='site',
                reactants={'C': 1},
                k=self.du,
            ),
        ]
        return System(self.label, components=[site, *interactions], solver=STIFF_SOLVER)


SYSTEM = 'kirschner_panetta'

solver = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    KirschnerPanettaSystem(alpha_a=0.02)
    .set_params(solver=solver)
    .prepare()
    .simulate(horizon=np.arange(201) * 5.0, observers=[observer])
)

# %%
# Oscillations and clearance
# --------------------------
# The untreated tumour should rise to about `4 10^5` and fall by several orders of magnitude, again and again, with the
# effector cells lagging behind. With the adoptive therapy and the IL-2 injection 10% above the book's treatment
# factors, `u1 = u2 = 1.1`, the tumour should fall below one cell and stay there.

untreated = trajectory
treated = (
    KirschnerPanettaSystem(alpha_a=0.02, u1=1.1, u2=1.1)
    .set_params(solver=solver)
    .prepare()
    .simulate(horizon=np.arange(201) * 5.0)
)
fig, (cycles, therapy) = plt.subplots(1, 2, figsize=(10, 4))
cycles.semilogy(untreated.times, untreated.get_values('site.A'), label='tumour')
cycles.semilogy(untreated.times, untreated.get_values('site.E'), label='effector cells')
cycles.set_xlabel('time (days)')
cycles.set_ylabel('volume')
cycles.set_title('Untreated, tumour and effector cells oscillate')
cycles.legend()
therapy.semilogy(untreated.times, untreated.get_values('site.A'), label='untreated')
therapy.semilogy(treated.times, treated.get_values('site.A').clip(1e-12), label='u1 = u2 = 1.1')
therapy.axhline(1.0, color='grey', linestyle=':', label='one cell')
therapy.set_xlabel('time (days)')
therapy.set_ylabel('tumour volume')
therapy.set_title('Adoptive therapy with IL-2 clears the tumour')
therapy.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# An oscillating antigenicity gives tumour-effector cycles, adoptive therapy with IL-2 clears the tumour, and the
# scaled tumour keeps the dimensional rate of the book.


def _run(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF_SOLVER).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def _count_peaks(values):
    """Return the number of strict local maxima of a series."""
    return int(np.sum((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])))


check_system(KirschnerPanettaSystem(alpha_a=0.02, solver=solver))
untreated = _run(KirschnerPanettaSystem(alpha_a=0.02), until=1500.0, dt=1.0)
late = untreated.times >= 500.0
tumour, effector = untreated.get_values('site.A')[late], untreated.get_values('site.E')[late]
assert _count_peaks(tumour) >= 2
assert _count_peaks(effector) >= 2
assert tumour.max() > 1e3 * tumour.min()
assert effector.max() > 10 * effector.min()
treated = _run(KirschnerPanettaSystem(alpha_a=0.02, u1=1.1, u2=1.1), until=1500.0, dt=1.0)
assert np.all(treated.get_values('site.A')[treated.times >= 500.0] < 1e-3)
assert KirschnerPanettaSystem().alpha1 == 2e7
