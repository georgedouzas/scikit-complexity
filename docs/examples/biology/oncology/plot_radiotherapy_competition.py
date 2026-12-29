"""
# Normal and tumour competition under radiation

Periodic irradiation holds the tumour cells below their capacity, and the normal cells, which the untreated tumour
would push out, decline towards a level at which the two coexist.
"""

# %%
# The example builds `RadiotherapyCompetitionSystem`: normal cells at 0.5 and tumour cells at 0.8 of their capacities
# compete, and the tumour is irradiated five days a week at the per capita kill rate 0.2. Frames are a week apart, at
# the same phase of the schedule, and the observer saves every frame with the default blueprint, whose primary view is
# the time series of the two concentrations.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import pulse_train
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class RadiationCompetitionElement(Element):
    """Normal and tumour cells in Lotka-Volterra competition under irradiation.

    The irradiation is periodic.

    The normal cells follow `dN/dt = r1 N (1 - b1 N) - c1 N A - epsilon N` and the tumour cells
    `dA/dt = r2 A (1 - b2 A) - c2 N A - a2 D(t) A`, where the irradiation `D` is 1 for `width` time units every `period`
    and 0 otherwise, and `epsilon N` is the radiation that spills over to the normal tissue.

    The element holds the states and has no laws of its own. The interactions of `RadiotherapyCompetitionSystem` hold
    the constants.

    Args:
        label:
            The label of the tissue.

        N:
            The initial concentration of normal cells.

        A:
            The initial concentration of tumour cells.
    """

    def __init__(
        self,
        label: str,
        *,
        N: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
    ) -> None:
        super().__init__(label)
        self.N = N
        self.A = A


class RadiotherapyCompetitionSystem(BaseSystem):
    """Normal and tumour cells in Lotka-Volterra competition.

    The tumour is irradiated periodically.

    The tumour cells outcompete the normal cells without treatment. The irradiation kills tumour cells at the per capita
    rate `a2` for `width` days every `period` days, which takes the tumour below the level at which the normal cells can
    invade, so the two coexist, and the radiation that spills over removes normal cells at the rate `epsilon`. The book
    combines a periodic constant dose with the dose proportional to the tumour. A constant dose drives an eradicated
    tumour negative, so the periodic dose here is proportional to the tumour. The book gives no schedule, so the
    defaults irradiate five days a week. The concentrations are normalized by the carrying capacities, `b1 = b2 = 1`,
    and time is in days. The system has the normal cells `tissue.N` and the tumour cells `tissue.A`.

    Args:
        N:
            The initial concentration of normal cells.

        A:
            The initial concentration of tumour cells.

        r1:
            The growth rate of the normal cells.

        r2:
            The growth rate of the tumour cells.

        c1:
            The rate at which the tumour cells suppress the normal cells.

        c2:
            The rate at which the normal cells suppress the tumour cells.

        a2:
            The per capita kill rate of the radiation during an irradiation, between 0.01 and 0.2.

        epsilon:
            The per capita kill rate of the radiation that spills over to the normal cells.

        period:
            The time between the starts of irradiations.

        width:
            The duration of an irradiation.

        b1:
            The reciprocal carrying capacity of the normal cells.

        b2:
            The reciprocal carrying capacity of the tumour cells.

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
        - Belostotski and Freedman 2005
        - Liu and Yang 2014
    """

    _topics = ('radiotherapy', 'ode', 'competition', 'dosing')

    def __init__(
        self,
        *,
        N: float = 0.5,
        A: float = 0.8,
        r1: float = 0.008,
        r2: float = 0.4,
        c1: float = 0.01,
        c2: float = 0.15,
        a2: float = 0.2,
        epsilon: float = 0.001,
        period: float = 7.0,
        width: float = 5.0,
        b1: Annotated[float, RealSet.open(0, oo)] = 1.0,
        b2: Annotated[float, RealSet.open(0, oo)] = 1.0,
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
        self.N = N
        self.A = A
        self.r1 = r1
        self.r2 = r2
        self.c1 = c1
        self.c2 = c2
        self.a2 = a2
        self.epsilon = epsilon
        self.period = period
        self.width = width
        self.b1 = b1
        self.b2 = b2

    def _build_system(self) -> System:
        """Return the system of normal and tumour cells in Lotka-Volterra competition."""
        tissue = RadiationCompetitionElement(
            'tissue',
            N=self.N,
            A=self.A,
        )
        interactions = [
            Interaction(
                'normal_growth',
                constants={'r1': self.r1, 'b1': self.b1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.N'),
                        rate=s.get_value('r1')
                        * s.get_value('tissue.N')
                        * (1 - s.get_value('b1') * s.get_value('tissue.N')),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_competition',
                target='tissue',
                reactants={'N': 1},
                modifiers={'A': 1},
                constants={'c1': self.c1},
                propensity=lambda s: s.get_value('c1') * s.get_value('tissue.N') * s.get_value('tissue.A'),
            ),
            ReactionInteraction(
                'spillover',
                target='tissue',
                reactants={'N': 1},
                k=self.epsilon,
            ),
            Interaction(
                'tumour_growth',
                constants={'r2': self.r2, 'b2': self.b2},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.A'),
                        rate=s.get_value('r2')
                        * s.get_value('tissue.A')
                        * (1 - s.get_value('b2') * s.get_value('tissue.A')),
                    ),
                ],
            ),
            ReactionInteraction(
                'tumour_competition',
                target='tissue',
                reactants={'A': 1},
                modifiers={'N': 1},
                constants={'c2': self.c2},
                propensity=lambda s: s.get_value('c2') * s.get_value('tissue.N') * s.get_value('tissue.A'),
            ),
            ReactionInteraction(
                'irradiation',
                target='tissue',
                reactants={'A': 1},
                constants={'a2': self.a2},
                propensity=lambda s: s.get_value('a2')
                * pulse_train(s.get_value('time'), self.period, self.width)
                * s.get_value('tissue.A'),
            ),
        ]
        return System(self.label, components=[tissue, *interactions])


SYSTEM = 'radiotherapy_competition'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = RadiotherapyCompetitionSystem().prepare().simulate(horizon=np.arange(201) * 7.0, observers=[observer])

# %%
# Coexistence instead of exclusion
# --------------------------------
# Averaged over a week, the radiation lowers the growth rate of the tumour from `r2` to `r2 - a2 width / period`. The
# coexistence equilibrium of the averaged competition solves `r1 (1 - N) = c1 A + epsilon` and
# `r2 (1 - A) = c2 N + a2 width / period`. The treated normal cells should approach it, while without radiation they
# should decay towards 0 as the tumour fills its capacity.

r1, r2, c1, c2, a2, epsilon = 0.008, 0.4, 0.01, 0.15, 0.2, 0.001
kill = a2 * 5 / 7
normal = (r1 - epsilon - c1 * (1 - kill / r2)) / (r1 - c1 * c2 / r2)
untreated = RadiotherapyCompetitionSystem(a2=0.0, epsilon=0.0).prepare().simulate(horizon=np.arange(201) * 7.0)
treated = trajectory
fig, (cells, tumour) = plt.subplots(1, 2, figsize=(10, 4))
cells.plot(treated.times, treated.get_values('tissue.N'), label='irradiated')
cells.plot(untreated.times, untreated.get_values('tissue.N'), label='untreated')
cells.axhline(normal, color='black', linestyle='--', label='averaged coexistence')
cells.set_xlabel('time (days)')
cells.set_ylabel('normal cells N')
cells.set_title('Radiation lets the normal cells persist')
cells.legend()
tumour.plot(treated.times, treated.get_values('tissue.A'), label='irradiated')
tumour.plot(untreated.times, untreated.get_values('tissue.A'), label='untreated')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells A')
tumour.set_title('Radiation holds the tumour below its capacity')
tumour.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the tumour excludes the normal cells without radiation, and
# irradiation lets them coexist.

check_system(RadiotherapyCompetitionSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


untreated = RadiotherapyCompetitionSystem(a2=0.0, epsilon=0.0).prepare().simulate(horizon=_frames(3000, 20))
assert untreated.get_values('tissue.N')[-1] < 1e-3
assert abs(untreated.get_values('tissue.A')[-1] - 1.0) < 1e-3
treated = RadiotherapyCompetitionSystem().prepare().simulate(horizon=_frames(2000, 20))
assert treated.get_values('tissue.N')[-1] > 0.05
assert treated.get_values('tissue.A')[-1] < 0.8
