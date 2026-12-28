"""
# Chemoimmunotherapy

The tumour cells regrow between three weekly doses of chemotherapy, IL-2, and tumour-infiltrating lymphocytes and are
gone after the third, while the NK cells expand and the circulating lymphocytes recover from the drug.
"""

# %%
# The example builds `ChemoimmunotherapySystem` with the mouse of de Pillis et al.: a million tumour cells, few NK and
# CD8 T cells, and circulating lymphocytes at their balance. All three drugs are given for one day every week from day
# 7. The observer saves every frame with the default blueprint, whose primary view is the time series of the cells and
# the drugs.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo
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

CHEMOIMMUNOTHERAPY_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-06, atol=1e-06)


class ChemoimmunotherapyTumourElement(Element):
    """Tumour with NK cells, CD8 T cells, and circulating lymphocytes under therapy.

    The therapy is chemotherapy, IL-2, and TIL injection.

    The tumour `A` grows logistically and NK cells `N` and CD8 T cells `E` kill it. CD8 T cells kill at the rate
    `D = a1 (E / A)^l / (g1 + (E / A)^l)`. The circulating lymphocytes `C` feed the NK cells. The chemotherapy `M`
    kills a fraction `1 - exp(-M)` of every population at its own rate, IL-2 `I` stimulates the CD8 T cells, and a TIL
    injection adds CD8 T cells. All three drugs follow the same schedule of doses at the rates `u_til`, `u_il2`, and
    `u_chemo`. Cells are counted, and time is in days.

    The element holds the states and has no laws of its own. The interactions of `ChemoimmunotherapySystem` hold the
    constants.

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


class ChemoimmunotherapySystem(BaseSystem):
    """A tumour with NK cells, CD8 T cells, and lymphocytes under therapy.

    The therapy is chemotherapy, IL-2, and TIL injection.

    The tumour, implanted in a mouse, grows toward a high equilibrium that the immune cells cannot hold back. The doses
    of chemotherapy shrink it, and the injected tumour-infiltrating lymphocytes clear what the drug leaves. The
    constants are the table of the book, except the decay rates of the drugs, which the book's table swaps. The
    chemotherapeutic drug decays at 0.9 per day and IL-2 at 10 per day, as in de Pillis et al. 2006. The schedule of
    three weekly one-day doses from day 7 is a choice, since the book gives none. Cells are counted, and time is in
    days. The system has the states `tumour.A`, `tumour.N`, `tumour.E`, `tumour.C`, `tumour.I`, and `tumour.M`.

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
    """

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

        The rate is `D = a1 (E^l) / (g1 A^l + E^l)`, with the constants that `kill` holds.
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
                constants={'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.A'),
                        rate=s.get_value('r1')
                        * s.get_value('tumour.A')
                        * (1 - s.get_value('b1') * s.get_value('tumour.A')),
                    ),
                ],
            ),
            ReactionInteraction(
                'nk_kill',
                target='tumour',
                reactants={'A': 1},
                modifiers={'N': 1},
                constants={'c1': self.c1},
                propensity=lambda s: s.c1 * s.target.N * s.target.A,
            ),
            ReactionInteraction(
                'effector_kill',
                target='tumour',
                reactants={'A': 1},
                constants={'l': self.l, 'a1': self.a1, 'g1': self.g1},
                propensity=lambda s: self._get_effector_kill(s, s.target) * s.target.A,
            ),
            ReactionInteraction(
                'chemo_tumour_kill',
                target='tumour',
                reactants={'A': 1},
                constants={'a2': self.a2},
                propensity=lambda s: s.a2 * (1 - exp(-s.target.M)) * s.target.A,
            ),
            Interaction(
                'nk_production',
                roles={'target': 'tumour'},
                constants={'m1': self.m1},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('tumour.N'), rate=s.get_value('m1') * s.get_value('tumour.C')),
                ],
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
                constants={'r2': self.r2, 'g2': self.g2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.N'),
                        rate=s.get_value('r2')
                        * s.get_value('tumour.A') ** 2
                        / (s.get_value('g2') + s.get_value('tumour.A') ** 2)
                        * s.get_value('tumour.N'),
                    ),
                ],
            ),
            ReactionInteraction(
                'nk_inactivation',
                target='tumour',
                reactants={'N': 1},
                modifiers={'A': 1},
                constants={'psi1': self.psi1},
                propensity=lambda s: s.psi1 * s.target.N * s.target.A,
            ),
            ReactionInteraction(
                'chemo_nk_kill',
                target='tumour',
                reactants={'N': 1},
                constants={'a3': self.a3},
                propensity=lambda s: s.a3 * (1 - exp(-s.target.M)) * s.target.N,
            ),
            Interaction(
                'effector_recruitment',
                roles={'target': 'tumour'},
                constants={'r3': self.r3, 'g3': self.g3},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.E'),
                        rate=s.get_value('r3')
                        * (
                            self._get_effector_kill(s.get_value('effector_kill'), s.get_value('tumour'))
                            * s.get_value('tumour.A')
                        )
                        ** 2
                        / (
                            s.get_value('g3')
                            + (
                                self._get_effector_kill(s.get_value('effector_kill'), s.get_value('tumour'))
                                * s.get_value('tumour.A')
                            )
                            ** 2
                        )
                        * s.get_value('tumour.E'),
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
                constants={'psi2': self.psi2},
                propensity=lambda s: s.psi2 * s.target.E * s.target.A,
            ),
            ReactionInteraction(
                'nk_regulation',
                target='tumour',
                reactants={'E': 1},
                constants={'psi3': self.psi3},
                propensity=lambda s: s.psi3 * s.target.N * s.target.E**2,
            ),
            ReactionInteraction(
                'chemo_effector_kill',
                target='tumour',
                reactants={'E': 1},
                constants={'a4': self.a4},
                propensity=lambda s: s.a4 * (1 - exp(-s.target.M)) * s.target.E,
            ),
            Interaction(
                'effector_activation',
                roles={'target': 'tumour'},
                constants={'r4': self.r4, 'r5': self.r5},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.E'),
                        rate=(s.get_value('r4') * s.get_value('tumour.N') + s.get_value('r5') * s.get_value('tumour.C'))
                        * s.get_value('tumour.A'),
                    ),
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
                constants={'s1': self.s1},
                laws=lambda s: [DynamicLaw(target=s.get_value('tumour.C'), rate=s.get_value('s1'))],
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
                constants={'a5': self.a5},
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
            components=[tumour, *interactions],
        )


SYSTEM = 'chemoimmunotherapy'
SOLVER = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-6)

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    ChemoimmunotherapySystem()
    .set_params(solver=SOLVER)
    .prepare()
    .simulate(horizon=np.arange(241) * 0.25, observers=[observer])
)

# %%
# Each therapy alone and both together
# ------------------------------------
# Untreated, the tumour settles near 3.4e7 cells. Chemotherapy alone and immunotherapy alone only delay it, and it
# returns to that level. The combination should drive the tumour below one cell.

arms = {
    'untreated': ChemoimmunotherapySystem(u_til=0.0, u_il2=0.0, u_chemo=0.0).prepare().system_,
    'chemotherapy alone': ChemoimmunotherapySystem(u_til=0.0, u_il2=0.0).prepare().system_,
    'immunotherapy alone': ChemoimmunotherapySystem(u_chemo=0.0).prepare().system_,
}
fig, (tumour, tcells) = plt.subplots(1, 2, figsize=(10, 4))
for name, arm in arms.items():
    trajectory = arm.set_params(solver=SOLVER).prepare().simulate(horizon=np.arange(241) * 0.25)
    tumour.semilogy(trajectory.times, trajectory.get_values('tumour.A').clip(1e-2), label=name)
    tcells.semilogy(trajectory.times, trajectory.get_values('tumour.E').clip(1e-2), label=name)
combined = trajectory
tumour.semilogy(combined.times, combined.get_values('tumour.A').clip(1e-2), label='combination', color='black')
tcells.semilogy(combined.times, combined.get_values('tumour.E').clip(1e-2), label='combination', color='black')
tumour.axhline(1.0, color='grey', linestyle=':', label='one cell')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells')
tumour.set_title('Only the combination clears the tumour')
tumour.legend()
tcells.set_xlabel('time (days)')
tcells.set_ylabel('CD8 T cells')
tcells.set_title('The injected T cells meet a smaller tumour')
tcells.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# Chemotherapy and immunotherapy each fail alone and clear the tumour together.

PRECISE = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-6)


def _run(system, until, dt, solver=None):
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    system = system if solver is None else system.set_params(solver=solver)
    return system.prepare().simulate(np.arange(round(until / dt) + 1) * dt)


check_system(ChemoimmunotherapySystem(solver=SOLVER))
for settings in ({'u_til': 0.0, 'u_il2': 0.0}, {'u_chemo': 0.0}):
    assert _run(ChemoimmunotherapySystem(**settings), until=60.0, dt=0.5, solver=STIFF).get_values('tumour.A')[-1] > 1e7
assert _run(ChemoimmunotherapySystem(), until=60.0, dt=0.5, solver=STIFF).get_values('tumour.A')[-1] < 1.0
