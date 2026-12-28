"""
# Dendritic-cell vaccination

Eight weekly vaccine injections drive the cytotoxic T cells up and the tumour far below the level where it settles
without vaccine, and the tumour regrows once the injections stop.
"""

# %%
# The example builds `DendriticCellVaccineSystem` with its default schedule, a one-hour injection of 0.5 dendritic cells
# per hour every week, 8 times, and runs for 120 days in hours. The observer saves every frame with the default
# blueprint, whose primary view is the time series of the T cells, the tumour, the dendritic cells, and IL-2.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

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


class VaccinatedTumourElement(Element):
    """Helper and cytotoxic T cells, tumour cells, dendritic cells, and IL-2.

    They are under dendritic-cell vaccination.

    The helper cells follow `dEH/dt = s1 + rho1 ED r1 EH (1 - b1 EH) - d1 EH`, the cytotoxic cells
    `dE/dt = s2 + rho2 C (A + ED) r2 E (1 - b2 E) - d2 E`, the tumour `dA/dt = r3 A (1 - b3 A) - c1 A E`, the
    dendritic cells `dED/dt = -c2 E ED + u(t)`, and the IL-2 `dC/dt = r4 EH ED - c3 E C - d3 C`. The vaccine `u` is
    `dose` for `width` time units every `period` from `start`, `doses` times.

    The element holds the states and has no laws of its own. The interactions of `DendriticCellVaccineSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour site.

        EH:
            The initial helper T cells.

        E:
            The initial cytotoxic T cells.

        A:
            The initial tumour cells.

        ED:
            The initial dendritic cells.

        C:
            The initial IL-2 concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        EH: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        ED: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.EH = EH
        self.E = E
        self.A = A
        self.ED = ED
        self.C = C


class DendriticCellVaccineSystem(BaseSystem):
    """Helper and cytotoxic T cells, a tumour, dendritic cells, and IL-2.

    They are under a dendritic-cell vaccine.

    Vaccinated dendritic cells drive the proliferation of helper cells, which secrete IL-2, and IL-2 with the antigen
    drives the proliferation of cytotoxic cells, which kill the tumour. The book gives no initial state or schedule. The
    T cells start at their resting level `s / d = 0.02`, the dendritic cells and IL-2 at 0, and the vaccine is a
    one-hour injection of `dose` per hour every week, 8 times. Without vaccine the tumour settles at `1 - c1 s2 / (d2
    r3) = 0.9`. The populations are in cells per mm³ scaled by the carrying capacity, IL-2 in pg/mm³, and time in hours.
    The system has the helper cells `site.EH`, the cytotoxic cells `site.E`, the tumour `site.A`, the dendritic cells
    `site.ED`, and the IL-2 `site.C`.

    Args:
        A:
            The initial tumour cells.

        rho2:
            The proliferation constant of cytotoxic T cells.

        r4:
            The IL-2 secretion rate.

        dose:
            The injection rate of dendritic cells during a dose, 0 for no vaccine.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose.

        start:
            The time of the first dose.

        doses:
            The number of doses.

        s1:
            The influx of helper T cells.

        s2:
            The influx of cytotoxic T cells.

        rho1:
            The proliferation constant of helper T cells.

        r1:
            The growth rate of helper T cells.

        r2:
            The growth rate of cytotoxic T cells.

        r3:
            The growth rate of the tumour.

        b1:
            The inverse capacity of helper T cells.

        b2:
            The inverse capacity of cytotoxic T cells.

        b3:
            The inverse capacity of the tumour.

        d1:
            The death rate of helper T cells.

        d2:
            The death rate of cytotoxic T cells.

        d3:
            The degradation rate of IL-2.

        c1:
            The kill rate of tumour cells by cytotoxic T cells.

        c2:
            The kill rate of dendritic cells by cytotoxic T cells.

        c3:
            The consumption rate of IL-2 by cytotoxic T cells.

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
        - Castiglione and Piccoli 2006
    """

    _topics = ('immunotherapy', 'ode', 'vaccine', 'dendritic cells', 'dosing')

    def __init__(
        self,
        *,
        A: float = 0.1,
        rho2: float = 10.0,
        r4: float = 0.01,
        dose: float = 0.5,
        period: float = 168.0,
        width: float = 1.0,
        start: float = 0.0,
        doses: int = 8,
        s1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        s2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        rho1: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        r3: Annotated[float, RealSet.open(0, oo)] = 0.02,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        b2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        b3: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        c3: Annotated[float, RealSet.closed_open(0, oo)] = 1e-07,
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
        self.A = A
        self.rho2 = rho2
        self.r4 = r4
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start
        self.doses = doses
        self.s1 = s1
        self.s2 = s2
        self.rho1 = rho1
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        self.b1 = b1
        self.b2 = b2
        self.b3 = b3
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3

    def _build_system(self) -> System:
        """Return the system of helper and cytotoxic T cells."""
        site = VaccinatedTumourElement(
            'site',
            A=self.A,
        )
        interactions = [
            DosingInteraction('helper_influx', target='site', state='EH', dose=self.s1),
            Interaction(
                'helper_proliferation',
                roles={'target': 'site'},
                constants={'rho1': self.rho1, 'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.EH'),
                        rate=s.get_value('rho1')
                        * s.get_value('site.ED')
                        * s.get_value('r1')
                        * s.get_value('site.EH')
                        * (1 - s.get_value('b1') * s.get_value('site.EH')),
                    ),
                ],
            ),
            ReactionInteraction(
                'helper_death',
                target='site',
                reactants={'EH': 1},
                k=self.d1,
            ),
            DosingInteraction('cytotoxic_influx', target='site', state='E', dose=self.s2),
            Interaction(
                'cytotoxic_proliferation',
                roles={'target': 'site'},
                constants={'rho2': self.rho2, 'r2': self.r2, 'b2': self.b2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.E'),
                        rate=s.get_value('rho2')
                        * s.get_value('site.C')
                        * (s.get_value('site.A') + s.get_value('site.ED'))
                        * s.get_value('r2')
                        * s.get_value('site.E')
                        * (1 - s.get_value('b2') * s.get_value('site.E')),
                    ),
                ],
            ),
            ReactionInteraction(
                'cytotoxic_death',
                target='site',
                reactants={'E': 1},
                k=self.d2,
            ),
            Interaction(
                'tumour_growth',
                roles={'target': 'site'},
                constants={'r3': self.r3, 'b3': self.b3},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.A'),
                        rate=s.get_value('r3')
                        * s.get_value('site.A')
                        * (1 - s.get_value('b3') * s.get_value('site.A')),
                    ),
                ],
            ),
            ReactionInteraction(
                'kill',
                target='site',
                reactants={'A': 1},
                modifiers={'E': 1},
                constants={'c1': self.c1},
                propensity=lambda s: s.c1 * s.target.A * s.target.E,
            ),
            DosingInteraction(
                'vaccine',
                target='site',
                state='ED',
                dose=self.dose,
                period=self.period,
                width=self.width,
                start=self.start,
                n_pulses=self.doses,
            ),
            ReactionInteraction(
                'dendritic_kill',
                target='site',
                reactants={'ED': 1},
                modifiers={'E': 1},
                constants={'c2': self.c2},
                propensity=lambda s: s.c2 * s.target.E * s.target.ED,
            ),
            Interaction(
                'il2_production',
                roles={'target': 'site'},
                constants={'r4': self.r4},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('site.C'),
                        rate=s.get_value('r4') * s.get_value('site.EH') * s.get_value('site.ED'),
                    ),
                ],
            ),
            ReactionInteraction(
                'il2_consumption',
                target='site',
                reactants={'C': 1},
                modifiers={'E': 1},
                constants={'c3': self.c3},
                propensity=lambda s: s.c3 * s.target.E * s.target.C,
            ),
            ReactionInteraction(
                'il2_loss',
                target='site',
                reactants={'C': 1},
                k=self.d3,
            ),
        ]
        return System(self.label, components=[site, *interactions], solver=STIFF_SOLVER)


SYSTEM = 'dendritic_cell_vaccine'

solver = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    DendriticCellVaccineSystem()
    .set_params(solver=solver)
    .prepare()
    .simulate(horizon=np.arange(241) * 12.0, observers=[observer])
)

# %%
# Vaccinated and unvaccinated tumours
# -----------------------------------
# Without vaccine the cytotoxic T cells stay at their resting level `s2 / d2 = 0.02`, and the tumour should settle at
# `1 - c1 s2 / (d2 r3) = 0.9`. With the vaccine it should fall below 0.05 during the injections.

vaccinated = trajectory
unvaccinated = (
    DendriticCellVaccineSystem(dose=0.0).set_params(solver=solver).prepare().simulate(horizon=np.arange(241) * 12.0)
)
days = vaccinated.times / 24
fig, (tumour, cells) = plt.subplots(1, 2, figsize=(10, 4))
tumour.plot(days, unvaccinated.get_values('site.A'), label='no vaccine')
tumour.plot(days, vaccinated.get_values('site.A'), label='8 weekly doses')
tumour.axhline(0.9, color='black', linestyle='--', label='equilibrium 0.9')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour (fraction of capacity)')
tumour.set_title('The vaccine shrinks the tumour while it lasts')
tumour.legend()
cells.plot(days, vaccinated.get_values('site.E'), label='cytotoxic T cells')
cells.plot(days, vaccinated.get_values('site.EH'), label='helper T cells')
cells.plot(days, vaccinated.get_values('site.ED'), label='dendritic cells')
cells.set_xlabel('time (days)')
cells.set_ylabel('cells (fraction of capacity)')
cells.set_title('Dendritic cells drive helper and cytotoxic T cells')
cells.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The untreated tumour settles at `1 - c1 s2 / (d2 r3)`, and the vaccine shrinks it far below.


def _run(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF_SOLVER).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(DendriticCellVaccineSystem(solver=solver))
untreated = _run(DendriticCellVaccineSystem(dose=0.0), until=2880.0, dt=24.0)
assert np.isclose(untreated.get_values('site.A')[-1], 1 - 0.1 * 0.02 / 0.02, rtol=1e-6)
vaccinated = _run(DendriticCellVaccineSystem(), until=1344.0, dt=24.0)
assert vaccinated.get_values('site.A').min() < 0.05
