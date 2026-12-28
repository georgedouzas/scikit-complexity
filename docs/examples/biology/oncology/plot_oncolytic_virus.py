"""
# Oncolytic virus

The infected cells spread through the tumour, and the uninfected and infected cells settle on a coexistence point at
two thirds of the carrying capacity: the virus reduces the tumour but does not eradicate it.
"""

# %%
# The example builds `OncolyticVirusSystem`, from a tenth of the capacity of uninfected cells and a trace of infected
# cells, and runs for 60 growth times. The observer saves every second frame with the default blueprint, whose primary
# view is the time series of the two populations.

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
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class OncolyticVirusElement(Element):
    """Uninfected and infected tumour cells that share a carrying capacity.

    The infection is by mass action.

    In units of the carrying capacity and of the growth time of uninfected cells, the uninfected cells follow
    `dAU/dt = AU (1 - AU - AV) - alpha AU AV` and the infected cells `dAV/dt = r AV (1 - AU - AV) + alpha AU AV - d AV`.

    The element holds the states and has no laws of its own. The interactions of `OncolyticVirusSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        AU:
            The initial uninfected tumour cells.

        AV:
            The initial infected tumour cells.
    """

    def __init__(
        self,
        label: str,
        *,
        AU: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        AV: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
    ) -> None:
        super().__init__(label)
        self.AU = AU
        self.AV = AV


class OncolyticVirusSystem(BaseSystem):
    """Uninfected and infected tumour cells that share a carrying capacity.

    The infection is by mass action.

    The uninfected cells follow `dAU/dt = AU (1 - AU - AV) - alpha AU AV` and the infected cells `dAV/dt = r AV (1 - AU
    - AV) + alpha AU AV - d AV`, in units of the carrying capacity and of the growth time of uninfected cells. The
    defaults lie in the ranges of the book's table. For `alpha > d` and `1 + alpha > r` the cells settle on the
    coexistence point `AV = (1 - d / alpha) / (1 + alpha - r)`, `AU = d / alpha - r AV`, so the virus reduces the tumour
    without eradicating it. The system has the uninfected cells `tumour.AU` and the infected cells `tumour.AV`.

    Args:
        AU:
            The initial uninfected cells.

        AV:
            The initial infected cells.

        alpha:
            The infection rate.

        r:
            The growth rate of infected cells.

        d:
            The death rate of infected cells.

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
        - Novozhilov et al. 2006
    """

    _topics = ('virotherapy', 'ode', 'infection', 'competition')

    def __init__(
        self,
        *,
        AU: float = 0.1,
        AV: float = 0.0001,
        alpha: float = 1.0,
        r: float = 0.5,
        d: float = 0.5,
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
        self.AU = AU
        self.AV = AV
        self.alpha = alpha
        self.r = r
        self.d = d

    def _build_system(self) -> System:
        """Return the system of uninfected and infected tumour cells.

        The cells share a carrying capacity.
        """
        tumour = OncolyticVirusElement('tumour', AU=self.AU, AV=self.AV)
        interactions = [
            Interaction(
                'uninfected_growth',
                roles={'target': 'tumour'},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AU'),
                        rate=s.get_value('tumour.AU') * (1 - s.get_value('tumour.AU') - s.get_value('tumour.AV')),
                    ),
                ],
            ),
            Interaction(
                'infected_growth',
                roles={'target': 'tumour'},
                constants={'r': self.r},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.AV'),
                        rate=s.get_value('r')
                        * s.get_value('tumour.AV')
                        * (1 - s.get_value('tumour.AU') - s.get_value('tumour.AV')),
                    ),
                ],
            ),
            ReactionInteraction(
                'infection',
                target='tumour',
                reactants={'AU': 1},
                products={'AV': 1},
                modifiers={'AV': 1},
                constants={'alpha': self.alpha},
                propensity=lambda s: s.alpha * s.target.AU * s.target.AV,
            ),
            ReactionInteraction(
                'lysis',
                target='tumour',
                reactants={'AV': 1},
                k=self.d,
            ),
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'oncolytic_virus'


observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = OncolyticVirusSystem().prepare().simulate(horizon=np.arange(301) * 0.2, observers=[observer])

# %%
# Coexistence point
# -----------------
# For `alpha = 1`, `r = 0.5`, and `d = 0.5` the nullclines `1 - AU - AV = alpha AV` and
# `r (1 - AU - AV) + alpha AU = d` cross at `AV = (1 - d / alpha) / (1 + alpha - r) = 1/3` and
# `AU = d / alpha - r AV = 1/3`. The trajectory should end on that point.

alpha, r, d = 1.0, 0.5, 0.5
uninfected, infected = trajectory.get_values('tumour.AU'), trajectory.get_values('tumour.AV')
grid = np.linspace(0, 1, 50)
fig, (series, plane) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, uninfected, label='uninfected')
series.plot(trajectory.times, infected, label='infected')
series.plot(trajectory.times, uninfected + infected, '--', label='whole tumour')
series.set_xlabel('time')
series.set_ylabel('cells (fraction of capacity)')
series.set_title('The virus spreads and the tumour shrinks')
series.legend()
plane.plot(uninfected, infected, label='simulated')
plane.plot(grid, (1 - grid) / (1 + alpha), ':', label='uninfected nullcline')
plane.plot(grid, 1 - grid + (alpha * grid - d) / r, ':', label='infected nullcline')
plane.plot(1 / 3, 1 / 3, 'o', color='black', label='coexistence point')
plane.set_xlim(0, 1)
plane.set_ylim(0, 1)
plane.set_xlabel('uninfected cells')
plane.set_ylabel('infected cells')
plane.set_title('The trajectory ends on the coexistence point')
plane.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the virus reduces the tumour to the coexistence point of the
# infected and uninfected cells.

check_system(OncolyticVirusSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_optional_solver(system, until, dt, solver=None):
    """Return the trajectory of a system with a fixed seed, with its tuned solver unless one is given."""
    system = system if solver is None else system.set_params(solver=solver)
    if 'random_state' in system.get_params(deep=False) and system.get_params(deep=False)['random_state'] is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_frames(until, dt))


alpha, r, d = 1.2, 0.8, 0.6
run = _run_optional_solver(OncolyticVirusSystem(alpha=alpha, r=r, d=d), until=200.0, dt=1.0)
infected = (1 - d / alpha) / (1 + alpha - r)
uninfected = d / alpha - r * infected
assert abs(run.get_values('tumour.AV')[-1] / infected - 1) < 1e-4
assert abs(run.get_values('tumour.AU')[-1] / uninfected - 1) < 1e-4
