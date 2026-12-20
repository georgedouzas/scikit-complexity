"""
# Chemotherapy of a tumour under immune surveillance

A constant drug infusion drives the tumour cells to zero within two months, while the normal cells dip and then
recover close to their carrying capacity.
"""

# %%
# The example builds `DePillisRadunskayaSystem` with a constant infusion of one dose unit a day, from the initial
# conditions of de Pillis and Radunskaya: a tumour at a quarter of the capacity, few immune cells, and healthy normal
# cells. The observer saves every second frame with the default blueprint, whose primary view is the time series of the
# cells and the drug.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.oncology_therapy import TumourImmuneChemotherapyElement, TumourImmuneChemotherapyInteraction
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class DePillisRadunskayaSystem(BaseSystem):
    """The de Pillis-Radunskaya system of immune, tumour, and normal cells.

    The cells are under a constant drug infusion.

    The cells are normalised so that the carrying capacity of normal cells is 1, and time is in days. Untreated, a
    tumour that starts at 0.25 escapes the immune cells and settles at the high equilibrium where it outnumbers the
    normal cells. A constant infusion `u = 1` clears it, while the normal cells stay above 0.7. The parameters are those
    of Table 3.3 of Padmanabhan et al. The book's initial tumour of `1e-5` lies in the basin of the tumour-free
    equilibrium, which is stable since `r1 < c2 s / d1 + c3`, so the defaults are the initial conditions of de Pillis
    and Radunskaya 2003, `E = 0.15`, `A = 0.25`, `N = 1`. The book prints no infusion schedule, so the infusion is a
    constant rate `u` per day, untreated by default. The system has the cells `patient.E`, `patient.A`, `patient.N` and
    the drug `patient.U`.

    Args:
        E:
            The initial immune cells.

        A:
            The initial tumour cells.

        N:
            The initial normal cells.

        u:
            The constant infusion rate of the drug.

        s:
            The influx of immune cells.

        r1:
            The growth rate of the tumour.

        a2:
            The fraction of tumour cells the drug kills.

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
        - de Pillis and Radunskaya 2003
    """

    _topics = ('chemotherapy', 'ode', 'tumour-immune', 'competition')

    def __init__(
        self,
        *,
        E: float = 0.15,
        A: float = 0.25,
        N: float = 1.0,
        u: float = 0.0,
        s: float = 0.33,
        r1: float = 1.5,
        a2: float = 0.3,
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
        self.N = N
        self.u = u
        self.s = s
        self.r1 = r1
        self.a2 = a2

    def _build_system(self) -> System:
        """Return the system of the de Pillis-Radunskaya system of immune."""
        return System(
            self.label,
            elements=[
                TumourImmuneChemotherapyElement('patient', E=self.E, A=self.A, N=self.N, u=self.u),
            ],
            interactions=[
                TumourImmuneChemotherapyInteraction('dynamics', target='patient', s=self.s, r1=self.r1, a2=self.a2),
            ],
        )


SYSTEM = 'de_pillis_radunskaya'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = DePillisRadunskayaSystem(u=1.0).prepare().simulate(horizon=np.arange(301) * 0.5, observers=[observer])

# %%
# Untreated and treated tumours
# -----------------------------
# Untreated, the same tumour escapes the immune cells and settles at the high equilibrium, where it outnumbers the
# normal cells. With the infusion, the tumour should fall below 1% of its initial size and the normal cells should stay
# above 0.7 of their capacity.

untreated = DePillisRadunskayaSystem().prepare().simulate(horizon=np.arange(301) * 0.5)
treated = trajectory
fig, (tumour, normal) = plt.subplots(1, 2, figsize=(10, 4))
tumour.semilogy(untreated.times, untreated.get_values('patient.A'), label='untreated')
tumour.semilogy(treated.times, treated.get_values('patient.A'), label='infusion u = 1')
tumour.axhline(0.0025, color='grey', linestyle=':', label='1% of the initial tumour')
tumour.set_ylim(1e-8, 1)
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells (normalised)')
tumour.set_title('The infusion clears the tumour')
tumour.legend()
normal.plot(untreated.times, untreated.get_values('patient.N'), label='untreated')
normal.plot(treated.times, treated.get_values('patient.N'), label='infusion u = 1')
normal.axhline(0.7, color='grey', linestyle=':', label='lower bound 0.7')
normal.set_xlabel('time (days)')
normal.set_ylabel('normal cells (normalised)')
normal.set_title('The normal cells recover under treatment')
normal.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The untreated tumour settles at the high equilibrium of the cubic of the book, and a constant infusion clears it
# while sparing the normal cells.

PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)


def _run(system, until, dt):
    """Return the trajectory of a system integrated tightly, with frames every `dt` up to `until`."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=PRECISE).prepare().simulate(horizon)


def _high_equilibrium():
    """Return the immune, tumour, and normal cells at the high tumour equilibrium of de Pillis and Radunskaya."""
    s, rho, alpha, c1, c2, c3, c4, d1, r1, r2 = 0.33, 0.01, 0.3, 1.0, 0.5, 1.0, 1.0, 0.2, 1.5, 1.0
    A = np.linspace(0.3, 0.99, 100_000)
    N = 1 - c4 * A / r2
    E = s * (alpha + A) / ((c1 * A + d1) * (alpha + A) - rho * A)
    residual = r1 * (1 - A) - c2 * E - c3 * N
    i = np.argmin(np.abs(residual))
    return E[i], A[i], N[i]


check_system(DePillisRadunskayaSystem(u=1.0))
untreated = _run(DePillisRadunskayaSystem(), until=300.0, dt=1.0)
E, A, N = _high_equilibrium()
assert abs(untreated.get_values('patient.A')[-1] / A - 1) < 1e-3
assert abs(untreated.get_values('patient.N')[-1] / N - 1) < 1e-3
assert abs(untreated.get_values('patient.E')[-1] / E - 1) < 1e-3
treated = _run(DePillisRadunskayaSystem(u=1.0), until=150.0, dt=0.5)
assert treated.get_values('patient.A')[-1] < 0.01 * 0.25
assert treated.get_values('patient.N').min() > 0.7
