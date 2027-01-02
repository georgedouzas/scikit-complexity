"""
# Chemoimmunotherapy of two tumour clones

Under chemotherapy alone, the sensitive clone dies out and the resistant clone, freed from competition, grows to a
tumour of more than 20 million cells.
"""

# %%
# The example builds `ClonalChemoimmunotherapySystem` with the non-small cell lung cancer clones of Piretto et al.: a
# sensitive clone of 90,000 cells and a resistant clone of 40,000 cells. The drug kills the sensitive clone ten times
# faster than the resistant one, and this run gives no vaccine. The observer saves every second frame with the default
# blueprint, whose primary view is the time series of the clones and the immune cells.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class ClonalTumourElement(Element):
    """Two competing tumour clones and an immune response under therapy.

    The therapy is chemotherapy and a dendritic-cell vaccine.

    Each clone grows logistically, competes with the other clone and with the immune cells `E`, and dies at the
    chemotherapy rate `u_chemo1` or `u_chemo2` and at the rate `b UIm E` of the vaccine-recruited immune cells. The
    immune cells grow logistically to `theta` and are recruited by both clones. Cells are counted, and time is in days.

    The element holds the states and has no laws of its own. The interactions of `ClonalChemoimmunotherapySystem` hold
    the constants.

    Args:
        label:
            The label of the tumour.

        A1:
            The initial number of cells of the first clone.

        A2:
            The initial number of cells of the second clone.

        E:
            The initial number of immune cells.
    """

    def __init__(
        self,
        label: str,
        *,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 90000.0,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 40000.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 500.0,
    ) -> None:
        super().__init__(label)
        self.A1 = A1
        self.A2 = A2
        self.E = E


class ClonalChemoimmunotherapySystem(BaseSystem):
    """Two competing tumour clones under a drug and a vaccine.

    One clone is sensitive and the other resistant to chemotherapy.

    The chemotherapy kills the sensitive first clone ten times faster than the resistant second clone. Alone, it removes
    the sensitive clone and frees the resistant clone from competition, so the tumour relapses resistant. With the
    dendritic-cell vaccine, the recruited immune cells clear both clones. The book does not system the drugs, so their
    effects are constant rates, and their values are a choice. The competition rates take a value in the book's range of
    0.01 to 1. Cells are counted, and time is in days. The system has the clones `tumour.A1` and `tumour.A2` and the
    immune cells `tumour.E`.

    Args:
        A1:
            The initial number of cells of the sensitive clone.

        A2:
            The initial number of cells of the resistant clone.

        E:
            The initial number of immune cells.

        c1:
            The competition of the second clone on the first.

        c3:
            The competition of the first clone on the second.

        u_chemo1:
            The chemotherapy kill rate of the first clone.

        u_chemo2:
            The chemotherapy kill rate of the second clone.

        u_vaccine:
            The level of the immunotherapeutic agent.

        r1:
            The growth rate of the first clone.

        r2:
            The growth rate of the second clone.

        b1:
            The reciprocal carrying capacity of the first clone.

        b2:
            The reciprocal carrying capacity of the second clone.

        c2:
            The competition of the immune cells on the first clone.

        c4:
            The competition of the immune cells on the second clone.

        r3:
            The growth rate of the immune cells.

        theta:
            The immune threshold.

        s1:
            The rate at which the first clone recruits immune cells.

        s2:
            The rate at which the second clone recruits immune cells.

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
        - Piretto, Delitala, and Ferraro 2018
    """

    _topics = ('chemotherapy', 'immunotherapy', 'combination therapy', 'heterogeneity', 'resistance', 'ode')

    def __init__(
        self,
        *,
        A1: float = 90000.0,
        A2: float = 40000.0,
        E: float = 500.0,
        c1: float = 0.1,
        c3: float = 0.1,
        u_chemo1: float = 0.2,
        u_chemo2: float = 0.02,
        u_vaccine: float = 20.0,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.15,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.11,
        b1: Annotated[float, RealSet.open(0, oo)] = 2e-08,
        b2: Annotated[float, RealSet.open(0, oo)] = 2e-08,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 5.5,
        c4: Annotated[float, RealSet.closed_open(0, oo)] = 5.5,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        theta: Annotated[float, RealSet.open(0, oo)] = 300000.0,
        s1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0018,
        s2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0018,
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
        self.A1 = A1
        self.A2 = A2
        self.E = E
        self.c1 = c1
        self.c3 = c3
        self.u_chemo1 = u_chemo1
        self.u_chemo2 = u_chemo2
        self.u_vaccine = u_vaccine
        self.r1 = r1
        self.r2 = r2
        self.b1 = b1
        self.b2 = b2
        self.c2 = c2
        self.c4 = c4
        self.r3 = r3
        self.theta = theta
        self.s1 = s1
        self.s2 = s2

    def _build_system(self) -> System:
        """Return the system of two competing tumour clones."""
        tumour = ClonalTumourElement(
            'tumour',
            A1=self.A1,
            A2=self.A2,
            E=self.E,
        )
        interactions = [
            Interaction(
                'first_growth',
                constants={'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.A1'),
                        rate=s.get_value('r1')
                        * s.get_value('tumour.A1')
                        * (1 - s.get_value('b1') * s.get_value('tumour.A1')),
                    ),
                ],
            ),
            ReactionInteraction(
                'first_competition',
                target='tumour',
                reactants={'A1': 1},
                modifiers={'A2': 1},
                constants={'c1': self.c1},
                propensity=lambda s: s.get_value('c1')
                * s.get_value('tumour.A2')
                * s.get_value('first_growth.b1')
                * s.get_value('tumour.A1'),
            ),
            ReactionInteraction(
                'first_immune_kill',
                target='tumour',
                reactants={'A1': 1},
                modifiers={'E': 1},
                constants={'c2': self.c2},
                propensity=lambda s: s.get_value('c2')
                * s.get_value('tumour.E')
                * s.get_value('first_growth.b1')
                * s.get_value('tumour.A1'),
            ),
            ReactionInteraction(
                'first_chemotherapy',
                target='tumour',
                reactants={'A1': 1},
                k=self.u_chemo1,
            ),
            ReactionInteraction(
                'first_vaccine_kill',
                target='tumour',
                reactants={'A1': 1},
                modifiers={'E': 1},
                constants={'u_vaccine': self.u_vaccine},
                propensity=lambda s: s.get_value('first_growth.b1')
                * s.get_value('u_vaccine')
                * s.get_value('tumour.A1')
                * s.get_value('tumour.E'),
            ),
            Interaction(
                'second_growth',
                constants={'r2': self.r2, 'b2': self.b2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.A2'),
                        rate=s.get_value('r2')
                        * s.get_value('tumour.A2')
                        * (1 - s.get_value('b2') * s.get_value('tumour.A2')),
                    ),
                ],
            ),
            ReactionInteraction(
                'second_competition',
                target='tumour',
                reactants={'A2': 1},
                modifiers={'A1': 1},
                constants={'c3': self.c3},
                propensity=lambda s: s.get_value('c3')
                * s.get_value('tumour.A1')
                * s.get_value('second_growth.b2')
                * s.get_value('tumour.A2'),
            ),
            ReactionInteraction(
                'second_immune_kill',
                target='tumour',
                reactants={'A2': 1},
                modifiers={'E': 1},
                constants={'c4': self.c4},
                propensity=lambda s: s.get_value('c4')
                * s.get_value('tumour.E')
                * s.get_value('second_growth.b2')
                * s.get_value('tumour.A2'),
            ),
            ReactionInteraction(
                'second_chemotherapy',
                target='tumour',
                reactants={'A2': 1},
                k=self.u_chemo2,
            ),
            ReactionInteraction(
                'second_vaccine_kill',
                target='tumour',
                reactants={'A2': 1},
                modifiers={'E': 1},
                propensity=lambda s: s.get_value('second_growth.b2')
                * s.get_value('first_vaccine_kill.u_vaccine')
                * s.get_value('tumour.A2')
                * s.get_value('tumour.E'),
            ),
            Interaction(
                'immune_growth',
                constants={'r3': self.r3, 'theta': self.theta},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.E'),
                        rate=s.get_value('r3')
                        * s.get_value('tumour.E')
                        * (1 - s.get_value('tumour.E') / s.get_value('theta')),
                    ),
                ],
            ),
            Interaction(
                'immune_stimulation',
                constants={'s1': self.s1, 's2': self.s2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.E'),
                        rate=(
                            s.get_value('s1') * s.get_value('tumour.A1') + s.get_value('s2') * s.get_value('tumour.A2')
                        )
                        * s.get_value('tumour.E')
                        / s.get_value('immune_growth.theta'),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'clonal_chemoimmunotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    ClonalChemoimmunotherapySystem(u_vaccine=0.0).prepare().simulate(horizon=np.arange(301), observers=[observer])
)

# %%
# Selection of the resistant clone
# --------------------------------
# Chemotherapy alone should remove the sensitive clone and free the resistant clone from competition, so the tumour
# relapses resistant and grows by two orders of magnitude. With the vaccine, both clones should fall below one cell.

alone = trajectory
combined = ClonalChemoimmunotherapySystem().prepare().simulate(horizon=np.arange(301))
fig, (chemo, both) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for axes, trajectory, title in (
    (chemo, alone, 'Chemotherapy alone selects the resistant clone'),
    (both, combined, 'The vaccine clears both clones'),
):
    axes.semilogy(trajectory.times, trajectory.get_values('tumour.A1').clip(1e-2), label='sensitive clone')
    axes.semilogy(trajectory.times, trajectory.get_values('tumour.A2').clip(1e-2), label='resistant clone')
    axes.set_xlabel('time (days)')
    axes.set_title(title)
    axes.legend()
chemo.set_ylabel('cells')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# Chemotherapy alone removes the sensitive clone and lets the resistant one take over, and the vaccine clears both.

PRECISE = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-6)


def _run(system, until, dt, solver=None):
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    system = system if solver is None else system.set_params(solver=solver)
    return system.prepare().simulate(np.arange(round(until / dt) + 1) * dt)


check_system(ClonalChemoimmunotherapySystem(u_vaccine=0.0))
chemotherapy = _run(ClonalChemoimmunotherapySystem(u_vaccine=0.0), until=300.0, dt=1.0)
assert chemotherapy.get_values('tumour.A1')[-1] < 1.0
assert chemotherapy.get_values('tumour.A2')[-1] > 100 * chemotherapy.get_values('tumour.A2')[0]
both = _run(ClonalChemoimmunotherapySystem(), until=300.0, dt=1.0)
assert both.get_values('tumour.A1')[-1] + both.get_values('tumour.A2')[-1] < 1.0
